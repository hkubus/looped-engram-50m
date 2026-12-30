"""CPU unit tests for the KD correctness pack (swarm rank #6, posts #6/#11) and the
optimizer hygiene flags (rank #9, posts #30/#35/#41/#44):

  - tail-bucket-exact reverse-KL / JSD / ABKD (losses.py): exactly 0 when student ==
    teacher including tail mass, strictly > 0 when the tail mass differs, non-negative,
    and equal to the full-vocab reference when K == V (no tail).
  - logz temperature-mismatch handling (train_kd._resolve_logz_temperature) and the
    relative-logz / online-teacher-logz math at the training temperature.
  - skew_alpha numerical accuracy at {0.05, 0.1, 0.2, 0.35} against the DistiLLM
    (arXiv:2402.03898) paper formula.
  - extraction defaults (k=16, store-logz, force-include-gold) with CLI overrides intact.
  - min_lr_ratio=0.0 defaults (train.py, jax_pretrain/train_tpu.py) and schedules
    reaching exactly 0.0 at the final step.
  - FP32 EMA shadow (train.EmaShadow): update math, checkpoint save/resume roundtrip,
    zero-overhead bypass when ema_decay == 0.0, and an end-to-end train_kd CPU run.
"""

from __future__ import annotations

import ast
import math
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import logit_shards
import losses
import train
import train_kd
from losses import (
    _topk_bucketed_masses,
    abkd_topk_divergence,
    chunked_topk_kd_loss,
    jsd_topk_divergence,
    reverse_kl_topk_divergence,
)
from train import EmaShadow
from triton_kd import compute_topk_kd_stats

REPO_ROOT = Path(__file__).resolve().parent.parent


def _tiny_overrides(vocab_size: int) -> dict:
    return {
        "vocab_size": vocab_size,
        "dim": 24,
        "d_emb": 24,
        "d_ff": 48,
        "n_heads": 4,
        "n_kv_heads": 2,
        "n_prelude_layers": 1,
        "n_core_layers": 1,
        "n_coda_layers": 1,
        "default_num_loops": 2,
        "max_loops": 4,
        "max_seq_len": 64,
    }


class _ToyBackbone(nn.Module):
    def __init__(self, vocab_size: int, d_model: int) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
        return SimpleNamespace(last_hidden_state=self.emb(input_ids))


class _ToyTeacher(nn.Module):
    """Toy HF-style teacher with a resolvable backbone + lm_head (chunked path)."""

    def __init__(self, vocab_size: int = 64, d_model: int = 16) -> None:
        super().__init__()
        self.config = SimpleNamespace(vocab_size=vocab_size)
        self.model = _ToyBackbone(vocab_size, d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
        h = self.model(input_ids).last_hidden_state
        return SimpleNamespace(logits=self.lm_head(h))


# ---------------------------------------------------------------------------
# 1. tail-bucket-exact reverse-KL / JSD / ABKD
# ---------------------------------------------------------------------------


def _teacher_topk(teacher_logits: torch.Tensor, k: int):
    logp = F.log_softmax(teacher_logits, dim=-1)
    top_lp, top_idx = torch.topk(logp, k, dim=-1)
    return top_lp, top_idx


def test_tail_bucket_divergences_exact_zero_at_match_t1():
    torch.manual_seed(0)
    V, K, N = 64, 8, 16
    teacher_logits = torch.randn(N, V)
    top_lp, top_idx = _teacher_topk(teacher_logits, K)
    student = teacher_logits.clone()
    # T=1 full-vocab-logprob convention: bitwise-identical inputs must give exactly 0.
    assert bool((reverse_kl_topk_divergence(student, top_idx, top_lp) == 0.0).all())
    assert bool((jsd_topk_divergence(student, top_idx, top_lp) == 0.0).all())
    assert float(abkd_topk_divergence(student, top_idx, top_lp)) == 0.0


def test_tail_bucket_divergences_exact_zero_at_match_with_logz():
    torch.manual_seed(3)
    V, K, N, T = 64, 8, 8, 2.0
    teacher_logits = torch.randn(N, V)
    logZ = torch.logsumexp(teacher_logits / T, dim=-1)
    raw_top = torch.topk(teacher_logits, K, dim=-1)
    student = teacher_logits.clone()
    # raw-logit + logZ-at-T convention (online teacher path): also exactly 0.
    assert float(
        abkd_topk_divergence(student, raw_top.indices, raw_top.values, temperature=T, teacher_logZ=logZ)
    ) == 0.0
    assert bool(
        (reverse_kl_topk_divergence(student, raw_top.indices, raw_top.values, temperature=T, teacher_logZ=logZ) == 0.0).all()
    )
    assert bool(
        (jsd_topk_divergence(student, raw_top.indices, raw_top.values, temperature=T, teacher_logZ=logZ) == 0.0).all()
    )


def test_tail_bucket_divergences_strictly_positive_when_tail_mass_differs():
    torch.manual_seed(0)
    V, K, N = 64, 8, 16
    teacher_logits = torch.randn(N, V)
    top_lp, top_idx = _teacher_topk(teacher_logits, K)
    # Student matches teacher on top-K logits but shifts tail mass (non-top-K logits up).
    mask = torch.ones(N, V, dtype=torch.bool)
    mask.scatter_(1, top_idx, False)
    for boost in (2.0, 0.5):
        student = teacher_logits.clone()
        student[mask] += boost
        rkl = reverse_kl_topk_divergence(student, top_idx, top_lp)
        jsd = jsd_topk_divergence(student, top_idx, top_lp)
        abkd = float(abkd_topk_divergence(student, top_idx, top_lp))
        assert bool((rkl > 1e-3).all()), f"reverse KL not > 0 for boost={boost}: {rkl.min()}"
        assert bool((jsd > 1e-3).all()), f"JSD not > 0 for boost={boost}: {jsd.min()}"
        assert abkd > 1e-3, f"ABKD not > 0 for boost={boost}: {abkd}"


def test_tail_bucket_divergences_non_negative_random_students():
    V, K, N = 64, 8, 16
    torch.manual_seed(1)
    teacher_logits = torch.randn(N, V)
    top_lp, top_idx = _teacher_topk(teacher_logits, K)
    for seed in range(25):
        torch.manual_seed(100 + seed)
        student = torch.randn(N, V)
        assert float(reverse_kl_topk_divergence(student, top_idx, top_lp).min()) >= 0.0
        assert float(jsd_topk_divergence(student, top_idx, top_lp).min()) >= 0.0
        assert float(abkd_topk_divergence(student, top_idx, top_lp)) >= 0.0


def test_tail_bucket_divergences_match_full_vocab_reference_at_k_eq_v():
    """With K == V there is no tail: bucketed divergences must equal full-vocab ones."""
    torch.manual_seed(11)
    V, N = 32, 4
    teacher_logits = torch.randn(N, V)
    student_logits = torch.randn(N, V)
    top_lp, top_idx = _teacher_topk(teacher_logits, V)

    lp_t = F.log_softmax(teacher_logits.double(), dim=-1)
    lp_s = F.log_softmax(student_logits.double(), dim=-1)
    p = lp_t.exp()
    q = lp_s.exp()
    ref_rkl = (q * (lp_s - lp_t)).sum(-1)
    m = 0.5 * (p + q)
    ref_jsd = 0.5 * ((p * (lp_t - m.clamp(min=1e-300).log())).sum(-1) + (q * (lp_s - m.clamp(min=1e-300).log())).sum(-1))
    a, b = 0.7, 0.3
    ab = a + b
    term = p.pow(a) * q.pow(b) - (a / ab) * p.pow(ab) - (b / ab) * q.pow(ab)
    ref_abkd = (-term.sum(-1) / (a * b)).clamp(min=0.0).mean()

    got_rkl = reverse_kl_topk_divergence(student_logits, top_idx, top_lp)
    got_jsd = jsd_topk_divergence(student_logits, top_idx, top_lp)
    got_abkd = float(abkd_topk_divergence(student_logits, top_idx, top_lp, alpha_ab=a, beta_ab=b))
    assert torch.allclose(got_rkl.double(), ref_rkl, rtol=1e-4, atol=1e-6)
    assert torch.allclose(got_jsd.double(), ref_jsd, rtol=1e-4, atol=1e-6)
    assert abs(got_abkd - float(ref_abkd)) < 1e-5


def test_tail_bucket_divergences_gradients_finite():
    torch.manual_seed(5)
    V, K = 32, 8
    logits = torch.randn(4, V, requires_grad=True)
    top_lp, top_idx = _teacher_topk(logits.detach(), K)
    for fn in (reverse_kl_topk_divergence, jsd_topk_divergence):
        logits.grad = None
        fn(logits + 0.1, top_idx, top_lp).sum().backward()
        assert logits.grad is not None and bool(torch.isfinite(logits.grad).all())
    logits.grad = None
    abkd_topk_divergence(logits + 0.1, top_idx, top_lp).backward()
    assert logits.grad is not None and bool(torch.isfinite(logits.grad).all())


# ---------------------------------------------------------------------------
# 2. logz temperature mismatch handling + online teacher logz math
# ---------------------------------------------------------------------------


def test_logz_temperature_validation_raises_without_logz():
    torch.manual_seed(0)
    V, K, N = 32, 8, 4
    teacher_logits = torch.randn(N, V)
    top_lp, top_idx = _teacher_topk(teacher_logits, K)
    with pytest.raises(ValueError, match="teacher_logZ is required"):
        _topk_bucketed_masses(teacher_logits, top_idx, top_lp, temperature=2.0)
    with pytest.raises(ValueError, match="teacher_logZ is required"):
        abkd_topk_divergence(teacher_logits, top_idx, top_lp, temperature=2.0)
    with pytest.raises(ValueError, match="temperature must be > 0"):
        reverse_kl_topk_divergence(teacher_logits, top_idx, top_lp, temperature=0.0)


def test_relative_logz_trick_exact_at_stored_temperature_only():
    """lp_k/T - relLogZ_T == log p_T(k) exactly at T == logz_temperature; at any other
    training temperature the implied probabilities violate normalization (sum != 1),
    which is why train_kd clamps the temperature instead of using a mismatched logZ."""
    torch.manual_seed(7)
    V, K, N = 128, 16, 8
    T_store = 2.0
    z = torch.randn(N, V)
    lse_1 = torch.logsumexp(z, dim=-1)
    lp = z - lse_1.unsqueeze(-1)  # full-vocab T=1 log-probs (shard convention)
    top_lp, top_idx = torch.topk(lp, K, dim=-1)
    # relative logZ at T_store: logsumexp((z - lse_1) / T_store)
    rel_logz = torch.logsumexp((z - lse_1.unsqueeze(-1)) / T_store, dim=-1)

    # exact at T == T_store: reconstructed log p_T matches the fp64 full-vocab reference
    lp_t_ref = F.log_softmax(z.double() / T_store, dim=-1)
    recon = top_lp.double() / T_store - rel_logz.double().unsqueeze(-1)
    ref_gathered = lp_t_ref.gather(-1, top_idx)
    assert torch.allclose(recon, ref_gathered, rtol=1e-4, atol=1e-5)

    # at a different training temperature the implied full-vocab probs do not sum to 1
    T_train = 3.0
    implied_sum = (lp.double() / T_train - rel_logz.double().unsqueeze(-1)).exp().sum(-1)
    assert not torch.allclose(implied_sum, torch.ones_like(implied_sum), rtol=1e-3, atol=1e-3)


def test_resolve_logz_temperature_clamp_logic():
    # mismatch -> clamp T to the shard logz_temperature, keep using logZ, warn
    t, use_logz, msg = train_kd._resolve_logz_temperature(3.0, 2.0, True)
    assert t == 2.0 and use_logz is True and msg is not None and "clamping" in msg
    # unrecorded logz temperature -> disable logZ, clamp T -> 1.0, warn
    t, use_logz, msg = train_kd._resolve_logz_temperature(3.0, None, True)
    assert t == 1.0 and use_logz is False and msg is not None
    # matching temperature -> unchanged, no warning
    t, use_logz, msg = train_kd._resolve_logz_temperature(2.0, 2.0, True)
    assert t == 2.0 and use_logz is True and msg is None
    # T == 1.0 needs no logZ -> unchanged
    t, use_logz, msg = train_kd._resolve_logz_temperature(1.0, 2.0, True)
    assert t == 1.0 and msg is None
    # no logZ at all -> caller's separate clamp handles it; helper leaves T unchanged
    t, use_logz, msg = train_kd._resolve_logz_temperature(2.0, None, False)
    assert t == 2.0 and use_logz is False and msg is None


def test_online_teacher_logz_at_training_temperature():
    """extract_teacher_topk must return logsumexp(z / T) at the requested temperature so
    online KD at T != 1.0 keeps the exact tail bucket (post #6 gap b)."""
    torch.manual_seed(0)
    V, K, T = 64, 8, 2.0
    teacher = _ToyTeacher(V, 16).eval()
    ids = torch.randint(0, V, (2, 7))
    with torch.no_grad():
        logits = teacher(ids).logits  # (B, T_seq, V)

    idx1, vals1, lse1 = train_kd.extract_teacher_topk(
        teacher, ids, top_k=K, return_logsumexp=True, logsumexp_temperature=1.0
    )
    assert torch.allclose(lse1, torch.logsumexp(logits.float(), dim=-1), rtol=1e-5, atol=1e-5)

    idx2, vals2, lse2 = train_kd.extract_teacher_topk(
        teacher, ids, top_k=K, return_logsumexp=True, logsumexp_temperature=T
    )
    assert torch.allclose(lse2, torch.logsumexp(logits.float() / T, dim=-1), rtol=1e-5, atol=1e-5)
    # top-k indices/values are raw logits regardless of the logsumexp temperature
    assert torch.equal(idx1, idx2)
    assert torch.allclose(vals1, vals2)
    ref_vals, ref_idx = torch.topk(logits.float(), K, dim=-1)
    assert torch.equal(idx2, ref_idx)
    assert torch.allclose(vals2, ref_vals, rtol=1e-5, atol=1e-5)

    # end-to-end: chunked KD loss with the online logZ at T matches a full-vocab fp64
    # forward-KL-with-tail-bucket reference at the same temperature
    N, D = 6, 16
    hidden = torch.randn(N, D)
    weight = torch.randn(V, D)
    student_logits = hidden @ weight.T
    flat_z = logits.reshape(-1, V)[:N]
    flat_lse = lse2.reshape(-1)[:N]
    flat_idx = idx2.reshape(-1, K)[:N]
    flat_vals = vals2.reshape(-1, K)[:N]
    _, kl_mean, _ = chunked_topk_kd_loss(
        hidden,
        weight,
        flat_idx,
        flat_vals,
        temperature=T,
        alpha=1.0,
        tail_bucket=True,
        teacher_logZ=flat_lse,
        backend="chunked",
    )
    p = F.softmax(flat_z.double() / T, dim=-1)
    q = F.softmax(student_logits.double() / T, dim=-1)
    p_k = p.gather(-1, flat_idx)
    q_k = q.gather(-1, flat_idx)
    tau_t = (1.0 - p_k.sum(-1)).clamp(min=1e-300)
    q_s = (1.0 - q_k.sum(-1)).clamp(min=1e-300)
    fwd = (p_k * (p_k.clamp(min=1e-300).log() - q_k.clamp(min=1e-300).log())).sum(-1)
    fwd = fwd + tau_t * (tau_t.log() - q_s.log())
    ref_kl = float((fwd * (T * T)).mean())
    assert abs(float(kl_mean) - ref_kl) <= 1e-4 * max(1.0, abs(ref_kl))


# ---------------------------------------------------------------------------
# 3. skew_alpha (DistiLLM convention) numerical accuracy
# ---------------------------------------------------------------------------


def _manual_skew_kl_fp64(top_lp, top_idx, student_logits, lam, temperature=1.0):
    """Bucketed DistiLLM alpha-skew KL: D_KL(p_T || lam*p_T + (1-lam)*p_S) with the exact
    residual tail bucket, computed in fp64 from the same inputs."""
    lp_t = top_lp.double()
    p_k = lp_t.exp()
    tau_t = (1.0 - p_k.sum(-1)).clamp(min=0.0)
    s_logp = F.log_softmax(student_logits.double() / temperature, dim=-1)
    q_k = s_logp.gather(-1, top_idx).exp()
    q_s = (1.0 - q_k.sum(-1)).clamp(min=0.0)
    mix_k = lam * p_k + (1.0 - lam) * q_k
    mix_tail = lam * tau_t + (1.0 - lam) * q_s
    kl = (p_k * (lp_t - mix_k.clamp(min=1e-300).log())).sum(-1)
    kl = kl + tau_t * (tau_t.clamp(min=1e-300).log() - mix_tail.clamp(min=1e-300).log())
    return kl * (temperature * temperature)


@pytest.mark.parametrize("lam", [0.05, 0.1, 0.2, 0.35])
def test_skew_alpha_matches_distillm_paper_formula(lam):
    torch.manual_seed(42)
    V, K, N = 128, 16, 32
    teacher_logits = torch.randn(N, V)
    student_logits = torch.randn(N, V)
    top_lp, top_idx = _teacher_topk(teacher_logits, K)
    s_topk_logits = student_logits.gather(-1, top_idx)
    lse_t = torch.logsumexp(student_logits, dim=-1)

    kl_tok, _, _ = compute_topk_kd_stats(
        s_topk_logits=s_topk_logits,
        lse_t=lse_t,
        topk_logits=top_lp,
        temperature=1.0,
        tail_bucket=True,
        kl_mode="skew",
        skew_alpha=lam,
    )
    ref = _manual_skew_kl_fp64(top_lp, top_idx, student_logits, lam)
    assert torch.allclose(kl_tok.double(), ref, rtol=1e-4, atol=1e-6), (
        f"skew_alpha={lam}: max err {float((kl_tok.double() - ref).abs().max())}"
    )
    assert bool((kl_tok >= 0.0).all())

    # the chunked losses.py path agrees too (zero precision issues at small lambda)
    hidden = torch.randn(N, 16)
    weight = torch.randn(V, 16)
    s_logits2 = hidden @ weight.T
    top_lp2, top_idx2 = _teacher_topk(teacher_logits, K)
    _, kl_mean, _ = chunked_topk_kd_loss(
        hidden,
        weight,
        top_idx2,
        top_lp2,
        temperature=1.0,
        alpha=1.0,
        tail_bucket=True,
        kl_mode="skew",
        skew_alpha=lam,
        backend="chunked",
    )
    s_topk2 = s_logits2.gather(-1, top_idx2)
    lse2 = torch.logsumexp(s_logits2, dim=-1)
    kl_tok2, _, _ = compute_topk_kd_stats(
        s_topk_logits=s_topk2, lse_t=lse2, topk_logits=top_lp2,
        temperature=1.0, tail_bucket=True, kl_mode="skew", skew_alpha=lam,
    )
    assert abs(float(kl_mean) - float(kl_tok2.mean())) < 1e-5


def test_skew_alpha_zero_equals_forward_and_larger_lambda_weakens():
    torch.manual_seed(9)
    V, K, N = 128, 16, 32
    teacher_logits = torch.randn(N, V)
    student_logits = torch.randn(N, V)
    top_lp, top_idx = _teacher_topk(teacher_logits, K)
    s_topk = student_logits.gather(-1, top_idx)
    lse_t = torch.logsumexp(student_logits, dim=-1)

    def kl(lam):
        out, _, _ = compute_topk_kd_stats(
            s_topk_logits=s_topk, lse_t=lse_t, topk_logits=top_lp,
            temperature=1.0, tail_bucket=True, kl_mode="skew", skew_alpha=lam,
        )
        return out

    fwd, _, _ = compute_topk_kd_stats(
        s_topk_logits=s_topk, lse_t=lse_t, topk_logits=top_lp,
        temperature=1.0, tail_bucket=True, kl_mode="forward",
    )
    assert torch.allclose(kl(0.0), fwd, rtol=1e-5, atol=1e-6)
    # DistiLLM: gradient coefficient scales by (1 - lambda); larger lambda weakens KD
    assert float(kl(0.35).mean()) < float(kl(0.05).mean())
    assert float(kl(0.2).mean()) < float(kl(0.05).mean())


def test_skew_alpha_bounds_validated():
    torch.manual_seed(0)
    V, K, N = 32, 8, 4
    teacher_logits = torch.randn(N, V)
    top_lp, top_idx = _teacher_topk(teacher_logits, K)
    hidden = torch.randn(N, 8)
    weight = torch.randn(V, 8)
    with pytest.raises(ValueError, match="skew_alpha"):
        chunked_topk_kd_loss(hidden, weight, top_idx, top_lp, kl_mode="skew", skew_alpha=1.0, backend="chunked")
    with pytest.raises(ValueError, match="skew_alpha"):
        chunked_topk_kd_loss(hidden, weight, top_idx, top_lp, kl_mode="skew", skew_alpha=-0.1, backend="chunked")
    # reverse/jsd are first-class kl_modes; only unknown modes raise
    total, kl, ce = chunked_topk_kd_loss(hidden, weight, top_idx, top_lp, kl_mode="reverse", backend="chunked")
    assert torch.isfinite(total).all() and torch.isfinite(kl).all() and torch.isfinite(ce).all()
    with pytest.raises(ValueError, match="kl_mode"):
        chunked_topk_kd_loss(hidden, weight, top_idx, top_lp, kl_mode="bogus_mode", backend="chunked")


# ---------------------------------------------------------------------------
# 4. extraction defaults (k=16, store-logz, force-include-gold) + overrides
# ---------------------------------------------------------------------------


def test_extraction_defaults_and_cli_overrides():
    import extract_teacher_logits as etl

    assert logit_shards.DEFAULT_TOP_K == 16
    args = etl.parse_args(["--data-path", "d", "--out-dir", "o"])
    assert args.top_k == 16
    assert args.store_logz is True
    assert args.force_include_gold is True
    # explicit CLI overrides keep working (existing pipelines unaffected)
    args2 = etl.parse_args(
        ["--data-path", "d", "--out-dir", "o", "--top-k", "8", "--no-store-logz", "--no-force-include-gold"]
    )
    assert args2.top_k == 8
    assert args2.store_logz is False
    assert args2.force_include_gold is False
    args3 = etl.parse_args(["--data-path", "d", "--out-dir", "o", "--store-logz", "--force-include-gold"])
    assert args3.store_logz is True and args3.force_include_gold is True


def test_run_extract_g4_preset_flags_and_syntax():
    script = REPO_ROOT / "run_extract_g4.sh"
    text = script.read_text(encoding="utf-8")
    assert 'TOP_K="${TOP_K:-16}"' in text
    assert 'STORE_LOGZ="${STORE_LOGZ:-1}"' in text
    assert 'FORCE_INCLUDE_GOLD="${FORCE_INCLUDE_GOLD:-1}"' in text
    # explicit both-ways flags so the script is deterministic under any python default
    assert "COMMON_FLAGS+=(--no-store-logz)" in text
    assert "COMMON_FLAGS+=(--no-force-include-gold)" in text
    res = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    res_help = subprocess.run(["bash", str(script), "--help"], capture_output=True, text=True)
    assert res_help.returncode == 0


# ---------------------------------------------------------------------------
# 5. min_lr_ratio = 0.0 defaults + schedules reaching exactly 0.0
# ---------------------------------------------------------------------------


def test_min_lr_ratio_zero_defaults_and_overrides():
    assert train.parse_args([]).min_lr_ratio == 0.0
    assert train.parse_args(["--min-lr-ratio", "0.1"]).min_lr_ratio == 0.1
    # train_kd keeps its own (stage-2) default but accepts 0.0 cleanly
    assert train_kd.parse_args([]).min_lr_ratio == 0.05
    assert train_kd.parse_args(["--min-lr-ratio", "0.0"]).min_lr_ratio == 0.0
    # function-level defaults follow the CLI and reach exact 0.0 at the FINAL
    # step (gate P2-8: assert the final step, not warmup step=0)
    assert train.wsd_lr_multiplier(9, 10, 2, 3) == 0.0
    assert train.wsd_lr_multiplier(9, 10, 2, 3, 0.0) == 0.0
    assert train.cosine_lr_multiplier(9, 10, 2) == 0.0
    assert train.cosine_lr_multiplier(9, 10, 2, 0.0) == 0.0


def test_min_lr_ratio_zero_schedule_reaches_exactly_zero():
    total, warmup, decay = 100, 10, 20
    for schedule in ("cosine", "wsd"):
        last = train.get_lr_multiplier(schedule, total - 1, total, warmup, decay, 0.0)
        assert last == 0.0, f"{schedule} final multiplier {last} != 0.0"
        vals = [train.get_lr_multiplier(schedule, s, total, warmup, decay, 0.0) for s in range(total)]
        assert min(vals) == 0.0 and max(vals) <= 1.0 + 1e-9
        assert all(v >= 0.0 for v in vals)
    # train_kd validation accepts 0.0 and rejects out-of-range values early
    bad = train_kd.parse_args(["--min-lr-ratio", "-0.5", "--synthetic", "--device", "cpu"])
    with pytest.raises(ValueError, match="min_lr_ratio"):
        train_kd.train_kd(bad, student_overrides=_tiny_overrides(64))


def test_train_tpu_min_lr_ratio_default_and_schedule():
    # syntax + default via AST (no heavy import needed for the default check)
    src = (REPO_ROOT / "jax_pretrain" / "train_tpu.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    found = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "add_argument":
            if node.args and isinstance(node.args[0], ast.Constant) and node.args[0].value == "--min-lr-ratio":
                for kw in node.keywords:
                    if kw.arg == "default":
                        assert isinstance(kw.value, ast.Constant) and kw.value.value == 0.0
                        found = True
    assert found, "--min-lr-ratio add_argument with default 0.0 not found in train_tpu.py"

    jax = pytest.importorskip("jax")
    from jax_pretrain import train_tpu
    from jax_pretrain.optim import make_lr_schedule

    args = train_tpu.build_parser().parse_args([])
    assert args.min_lr_ratio == 0.0
    args_ov = train_tpu.build_parser().parse_args(["--min-lr-ratio", "0.1"])
    assert args_ov.min_lr_ratio == 0.1
    total, warmup, decay = 50, 5, 10
    for schedule in ("cosine", "wsd"):
        fn = make_lr_schedule(schedule, total, warmup, decay, 0.0, "linear")
        vals = [float(fn(s)) for s in range(total)]
        assert min(vals) == 0.0, f"jax {schedule} schedule never reaches 0.0: min={min(vals)}"
        assert float(fn(total - 1)) == 0.0


# ---------------------------------------------------------------------------
# 6. FP32 EMA shadow: update, checkpoint roundtrip, zero-overhead bypass, e2e
# ---------------------------------------------------------------------------


def test_ema_shadow_update_math_and_fp32_dtype():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 4)).to(torch.bfloat16)
    ema = EmaShadow(model, 0.9)
    assert all(v.dtype == torch.float32 for v in ema.shadow.values()), "shadow must be fp32"
    p0 = {n: p.detach().float().clone() for n, p in model.named_parameters()}
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.5)
    ema.update(model)
    for n, p in model.named_parameters():
        expected = 0.9 * p0[n] + 0.1 * p.detach().float()
        assert torch.allclose(ema.shadow[n], expected, atol=1e-6), n
    # second update compounds correctly
    ema.update(model)
    for n, p in model.named_parameters():
        expected2 = 0.9 * (0.9 * p0[n] + 0.1 * p.detach().float()) + 0.1 * p.detach().float()
        assert torch.allclose(ema.shadow[n], expected2, atol=1e-6), n
    with pytest.raises(ValueError, match="ema decay"):
        EmaShadow(model, 0.0)
    with pytest.raises(ValueError, match="ema decay"):
        EmaShadow(model, 1.0)


def test_ema_checkpoint_save_resume_roundtrip(tmp_path):
    from config import get_preset_config

    torch.manual_seed(0)
    cfg = get_preset_config("looped_50m", **_tiny_overrides(64))
    model = nn.Sequential(nn.Linear(8, 8))
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    ema = EmaShadow(model, 0.9)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1.0)
    ema.update(model)

    ckpt_path = tmp_path / "ckpt_ema.pt"
    train.save_checkpoint(
        ckpt_path, model, opt, cfg, 3, 100, 1.5, {"total": 100},
        extra_meta={"ema_state_dict": ema.state_dict(), "ema_decay": ema.decay},
    )
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert "ema_state_dict" in payload and payload["ema_decay"] == 0.9
    assert payload["step"] == 3

    # resume: fresh shadow restored from the checkpoint matches exactly; the CLI
    # decay wins (gate P2-6): same decay restores silently, a mismatched CLI
    # decay only warns and is kept
    model2 = nn.Sequential(nn.Linear(8, 8))
    ema2 = EmaShadow(model2, 0.9)
    ema2.load_state_dict(payload["ema_state_dict"], model2)
    assert ema2.decay == 0.9
    for n in ema.shadow:
        assert torch.equal(ema.shadow[n].cpu(), ema2.shadow[n]), n

    model3 = nn.Sequential(nn.Linear(8, 8))
    ema3 = EmaShadow(model3, 0.5)
    with pytest.warns(UserWarning, match="decay mismatch"):
        ema3.load_state_dict(payload["ema_state_dict"], model3)
    assert ema3.decay == 0.5, "CLI --ema-decay must not be silently overwritten"
    for n in ema.shadow:
        assert torch.equal(ema.shadow[n].cpu(), ema3.shadow[n]), n

    # backward compat: checkpoints saved without EMA carry no ema keys and still load
    plain_path = tmp_path / "ckpt_plain.pt"
    train.save_checkpoint(plain_path, model, opt, cfg, 3, 100, 1.5, {"total": 100})
    plain = torch.load(plain_path, map_location="cpu", weights_only=False)
    assert "ema_state_dict" not in plain and "ema_decay" not in plain
    assert plain["model_state_dict"] and plain["optimizer_state_dict"]


def test_ema_zero_overhead_bypass_defaults():
    # default is disabled in both trainers; the loop guards on `ema is not None`
    assert train.parse_args([]).ema_decay == 0.0
    assert train.parse_args([]).ema_eval is False
    assert train_kd.parse_args([]).ema_decay == 0.0
    assert train_kd.parse_args(["--ema-decay", "0.999"]).ema_decay == 0.999
    assert train_kd.parse_args(["--ema-decay", "0.999", "--ema-eval"]).ema_eval is True
    # constructor rejects the disabled value, so the loop must (and does) guard on > 0
    model = nn.Linear(4, 4)
    with pytest.raises(ValueError):
        EmaShadow(model, 0.0)
    # applied() swaps EMA weights in and restores raw weights exactly
    torch.manual_seed(0)
    ema = EmaShadow(model, 0.9)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(2.0)
    ema.update(model)
    raw = {n: p.detach().clone() for n, p in model.named_parameters()}
    with ema.applied(model):
        for n, p in model.named_parameters():
            assert torch.allclose(p.detach().float(), ema.shadow[n], atol=1e-6), n
    for n, p in model.named_parameters():
        assert torch.equal(p.detach(), raw[n]), n


def _kd_e2e_args(out_dir: Path, extra: list[str]) -> list[str]:
    return [
        "--variant", "looped_50m",
        "--synthetic",
        "--out-dir", str(out_dir),
        "--device", "cpu", "--dtype", "fp32", "--no-compile", "--no-fused-ops",
        "--ce-backend", "chunked",
        "--seq-len", "16", "--batch-size", "2", "--grad-accum", "1",
        "--max-steps", "2", "--top-k", "8",
        "--optimizer", "adamw", "--lr", "1e-3",
        "--log-every", "1", "--eval-every", "0", "--save-every", "0",
        "--val-batches", "1", "--prefetch-batches", "0",
        *extra,
    ]


def test_train_kd_ema_end_to_end_and_resume(tmp_path, capsys):
    V = 64
    torch.manual_seed(0)
    teacher = _ToyTeacher(V, 16).eval()

    # (a) default run: no EMA -> checkpoint carries no ema keys (zero-overhead bypass)
    out_plain = tmp_path / "kd_plain"
    args_plain = train_kd.parse_args(_kd_e2e_args(out_plain, []))
    res_plain = train_kd.train_kd(args_plain, teacher_model=teacher, student_overrides=_tiny_overrides(V))
    ckpt_plain = torch.load(res_plain["final_checkpoint"], map_location="cpu", weights_only=False)
    assert "ema_state_dict" not in ckpt_plain

    # (b) EMA run: checkpoint carries the fp32 shadow
    out_ema = tmp_path / "kd_ema"
    args_ema = train_kd.parse_args(_kd_e2e_args(out_ema, ["--ema-decay", "0.9"]))
    res_ema = train_kd.train_kd(args_ema, teacher_model=teacher, student_overrides=_tiny_overrides(V))
    ckpt_ema = torch.load(res_ema["final_checkpoint"], map_location="cpu", weights_only=False)
    assert "ema_state_dict" in ckpt_ema and ckpt_ema["ema_decay"] == 0.9
    shadow = ckpt_ema["ema_state_dict"]["shadow"]
    assert len(shadow) > 0
    assert all(v.dtype == torch.float32 for v in shadow.values())

    # (c) resume restores the shadow and keeps updating it
    capsys.readouterr()
    args_res = train_kd.parse_args(
        _kd_e2e_args(out_ema, ["--ema-decay", "0.9", "--max-steps", "3", "--resume", "auto"])
    )
    res_res = train_kd.train_kd(args_res, teacher_model=teacher, student_overrides=_tiny_overrides(V))
    out_text = capsys.readouterr().out
    assert "[ema] restored fp32 shadow" in out_text
    ckpt_res = torch.load(res_res["final_checkpoint"], map_location="cpu", weights_only=False)
    assert "ema_state_dict" in ckpt_res
    shadow2 = ckpt_res["ema_state_dict"]["shadow"]
    assert set(shadow2) == set(shadow)
    assert not all(torch.equal(shadow[k], shadow2[k]) for k in shadow), "EMA shadow did not update on resume"


# ---------------------------------------------------------------------------
# gate-eval-s3 NO-GO regression tests (P0 + P1 + P2)
# ---------------------------------------------------------------------------


def test_abkd_p0_zero_teacher_prob_keeps_penalty_and_gradient():
    """Gate P0: p == 0 with q > 0 must keep the b/(a+b) * q^(a+b) penalty and its
    student gradient (the old p^(a+b) * g(q/p) factorization zeroed it)."""
    student = torch.tensor([[0.0, 0.0]], requires_grad=True)  # softmax = [0.5, 0.5]
    top_idx = torch.tensor([[0, 1]])
    # exp(-120) underflows to exactly 0.0 in fp32 but stays a valid slot (>-1e3)
    top_lp = torch.tensor([[0.0, -120.0]])
    d = abkd_topk_divergence(student, top_idx, top_lp, alpha_ab=0.7, beta_ab=0.3)
    assert abs(float(d.detach()) - 0.894036) < 1e-5, f"got {float(d.detach())} (old buggy value: 0.179750)"
    d.backward()
    assert student.grad is not None
    assert bool(torch.isfinite(student.grad).all()), "gradient must be finite"
    assert bool((student.grad != 0.0).any()), "gradient w.r.t. student logits must be nonzero"


def test_abkd_p0_tiny_positive_p_below_eps():
    """Gate P0: 0 < p < eps must not be shrunk by an eps clamp on p."""
    student = torch.tensor([[0.0, 0.0]], requires_grad=True)
    top_idx = torch.tensor([[0, 1]])
    top_lp = torch.tensor([[0.0, -20.0]])  # p2 = e^-20 ~ 2e-9 < eps = 1e-7
    d = abkd_topk_divergence(student, top_idx, top_lp, alpha_ab=0.7, beta_ab=0.3)
    p = F.softmax(torch.tensor([[0.0, -20.0]]).double(), dim=-1)
    q = F.softmax(torch.tensor([[0.0, 0.0]]).double(), dim=-1)
    a, b = 0.7, 0.3
    ab = a + b
    term = p.pow(a) * q.pow(b) - (a / ab) * p.pow(ab) - (b / ab) * q.pow(ab)
    ref = float((-term.sum(-1) / (a * b)).clamp(min=0))
    assert abs(float(d.detach()) - ref) < 1e-6, f"got {float(d.detach())}, fp64 full-vocab ref {ref}"
    d.backward()
    assert bool(torch.isfinite(student.grad).all())


def test_abkd_alpha_beta_bounds_validated():
    torch.manual_seed(0)
    teacher_logits = torch.randn(2, 8)
    top_lp, top_idx = _teacher_topk(teacher_logits, 4)
    student = torch.randn(2, 8)
    with pytest.raises(ValueError, match="alpha_ab > 0"):
        abkd_topk_divergence(student, top_idx, top_lp, alpha_ab=0.0)
    with pytest.raises(ValueError, match="alpha_ab > 0"):
        abkd_topk_divergence(student, top_idx, top_lp, beta_ab=-0.1)


def test_bucketed_masses_logz_shape_validation_3d():
    """Gate P1-2: 3D (B, T, V) + (B, T) logZ must work, must not silently
    broadcast (2,1,32)+(2,1) to (2,2,32), and bad shapes must raise ValueError."""
    torch.manual_seed(0)
    B, T, V, K = 2, 4, 32, 8
    T_train = 2.0
    teacher_logits = torch.randn(B, T, V)
    logZ = torch.logsumexp(teacher_logits / T_train, dim=-1)  # (B, T)
    raw_top = torch.topk(teacher_logits, K, dim=-1)
    student = teacher_logits.clone()

    d3 = abkd_topk_divergence(
        student, raw_top.indices, raw_top.values, temperature=T_train, teacher_logZ=logZ
    )
    d2 = abkd_topk_divergence(
        student.reshape(B * T, V),
        raw_top.indices.reshape(B * T, K),
        raw_top.values.reshape(B * T, K),
        temperature=T_train,
        teacher_logZ=logZ.reshape(B * T),
    )
    assert abs(float(d3) - float(d2)) < 1e-12, "3D must match the flattened 2D computation"
    assert float(d3) == 0.0, "student == teacher must give exactly 0 in 3D too"
    r3 = reverse_kl_topk_divergence(
        student, raw_top.indices, raw_top.values, temperature=T_train, teacher_logZ=logZ
    )
    assert r3.shape == (B, T) and bool((r3 == 0.0).all())

    # (2, 1, 32) + (2, 1): the old reshape(-1, 1) silently broadcast to (2, 2, 32)
    s_small = torch.randn(2, 1, V)
    lz_small = torch.logsumexp(s_small / T_train, dim=-1)  # (2, 1)
    top_small = torch.topk(s_small, K, dim=-1)
    d_small = abkd_topk_divergence(
        s_small.clone(), top_small.indices, top_small.values,
        temperature=T_train, teacher_logZ=lz_small,
    )
    assert float(d_small) == 0.0

    with pytest.raises(ValueError, match="teacher_logZ shape"):
        abkd_topk_divergence(
            student, raw_top.indices, raw_top.values,
            temperature=T_train, teacher_logZ=logZ.reshape(-1),
        )
    with pytest.raises(ValueError, match="teacher_logZ shape"):
        abkd_topk_divergence(
            student, raw_top.indices, raw_top.values,
            temperature=T_train, teacher_logZ=logZ.unsqueeze(-1),
        )


def test_abkd_uniform_tail_parity_arbitrary_ab():
    """Gate P1-3: with a uniform tail, the bucketed ABKD (with the M^(1-(a+b))
    tail scale) must equal the exact full-vocab ABKD for arbitrary a+b."""
    torch.manual_seed(5)
    V, K, N = 32, 8, 4
    tl = torch.randn(N, V)
    top_vals, top_idx = torch.topk(tl, K, dim=-1)
    tail_mask = torch.ones(N, V, dtype=torch.bool)
    tail_mask.scatter_(1, top_idx, False)
    tl[tail_mask] = (top_vals[:, -1:] - 5.0).expand(N, V)[tail_mask]  # uniform teacher tail
    sl = torch.randn(N, V)
    sl[tail_mask] = -2.0  # uniform student tail over the teacher's tail set
    lp = F.log_softmax(tl, dim=-1)
    tlp, tidx = torch.topk(lp, K, dim=-1)
    assert torch.equal(tidx, top_idx)
    for a, b in ((1.0, 1.0), (0.7, 0.3), (0.5, 0.9), (2.0, 0.5)):
        ab = a + b
        lp_t = F.log_softmax(tl.double(), dim=-1)
        lp_s = F.log_softmax(sl.double(), dim=-1)
        p = lp_t.exp()
        q = lp_s.exp()
        term = p.pow(a) * q.pow(b) - (a / ab) * p.pow(ab) - (b / ab) * q.pow(ab)
        ref = float((-term.sum(-1) / (a * b)).clamp(min=0).mean())
        got = float(abkd_topk_divergence(sl, tidx, tlp, alpha_ab=a, beta_ab=b))
        assert abs(got - ref) < 1e-6, f"a={a} b={b}: got {got}, full-vocab ref {ref}"


def test_ema_update_after_quad_projection_source_order():
    """Gate P1-4: ema.update must run after project_quad_c_det_() in both trainers,
    and both must carry the GradScaler scale-decrease guard."""
    for fname, proj_call, ema_call in (
        ("train.py", "raw_train_model.project_quad_c_det_()", "ema.update(raw_train_model)"),
        ("train_kd.py", "raw_student.project_quad_c_det_()", "ema.update(raw_student)"),
    ):
        src = (REPO_ROOT / fname).read_text(encoding="utf-8")
        assert src.index(proj_call) < src.index(ema_call), (
            f"{fname}: ema.update must come after project_quad_c_det_()"
        )
        assert "scaler_scale_decreased" in src, f"{fname}: missing GradScaler skip guard"


def test_gradscaler_scale_decrease_detects_skipped_steps():
    """Gate P1-4: the ema guard relies on GradScaler semantics -- the scale
    decreases across scaler.update() exactly when the step was skipped."""
    torch.manual_seed(0)
    model = nn.Linear(4, 4)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    scaler = torch.amp.GradScaler("cpu", enabled=True)
    x = torch.randn(2, 4)
    loss = model(x).sum()
    scaler.scale(loss).backward()
    s0 = float(scaler.get_scale())
    scaler.step(opt)
    scaler.update()
    assert not (float(scaler.get_scale()) < s0), "finite step must not decrease the scale"
    model.zero_grad()
    loss = (model(x) * float("inf")).sum()
    scaler.scale(loss).backward()
    s2 = float(scaler.get_scale())
    scaler.step(opt)
    scaler.update()
    assert float(scaler.get_scale()) < s2, "inf grads must decrease the scale (skip signal)"


def test_jax_optim_min_lr_ratio_defaults_zero():
    """Gate P2-5: jax_pretrain/optim.py function defaults aligned to 0.0."""
    pytest.importorskip("jax")
    import inspect as _inspect

    from jax_pretrain import optim as joptim

    for fn in (
        joptim.wsd_lr_multiplier,
        joptim.cosine_lr_multiplier,
        joptim.get_lr_multiplier,
        joptim.make_lr_schedule,
    ):
        sig = _inspect.signature(fn)
        assert sig.parameters["min_lr_ratio"].default == 0.0, fn.__name__
    assert joptim.wsd_lr_multiplier(9, 10, 2, 3) == 0.0
    assert joptim.cosine_lr_multiplier(9, 10, 2) == 0.0
    assert joptim.get_lr_multiplier("cosine", 9, 10, 2, 3) == 0.0
    fn = joptim.make_lr_schedule("cosine", 10, 2, 3)
    vals = [float(fn(s)) for s in range(10)]
    assert min(vals) == 0.0


def test_train_tpu_min_lr_ratio_bounds_validation(tmp_path):
    """Gate P2-5: train_tpu.main must reject out-of-range --min-lr-ratio."""
    pytest.importorskip("jax")
    from jax_pretrain import train_tpu

    with pytest.raises(SystemExit, match="min-lr-ratio"):
        train_tpu.main(["--min-lr-ratio", "1.5"])
    with pytest.raises(SystemExit, match="min-lr-ratio"):
        train_tpu.main(["--min-lr-ratio", "-0.1"])
    # in-range values pass validation and fail later on the torch-import guard,
    # which proves the bounds check passed
    with pytest.raises(RuntimeError, match="torch"):
        train_tpu.main(["--min-lr-ratio", "0.0", "--out-dir", str(tmp_path / "tpu_bounds")])


def test_ema_eval_without_decay_warns(tmp_path):
    """Gate P2-6: --ema-eval with --ema-decay 0.0 must warn in both trainers."""
    args_kd = train_kd.parse_args([
        "--ema-eval", "--synthetic", "--device", "cpu",
        "--resume", str(tmp_path / "nonexistent.pt"), "--out-dir", str(tmp_path / "o1"),
    ])
    with pytest.warns(UserWarning, match="--ema-eval requires --ema-decay"):
        with pytest.raises(FileNotFoundError):
            train_kd.train_kd(args_kd, student_overrides=_tiny_overrides(64))
    args_tr = train.parse_args([
        "--ema-eval", "--synthetic", "--device", "cpu",
        "--resume", str(tmp_path / "nonexistent.pt"), "--out-dir", str(tmp_path / "o2"),
    ])
    with pytest.warns(UserWarning, match="--ema-eval requires --ema-decay"):
        with pytest.raises(FileNotFoundError):
            train.train(args_tr)


def test_resolve_logz_temperature_invalid_values():
    """Gate P2-7: non-finite / non-positive / non-numeric shard logz temperatures
    are treated as unrecorded (disable logz, clamp t->1.0, warn)."""
    for bad in (float("nan"), float("inf"), float("-inf"), 0.0, -2.0, "abc"):
        t, use_logz, msg = train_kd._resolve_logz_temperature(3.0, bad, True)
        assert t == 1.0 and use_logz is False, f"bad={bad!r}: got t={t}, use_logz={use_logz}"
        assert msg is not None and "invalid" in msg, f"bad={bad!r}: msg={msg!r}"
    # valid values still clamp/keep as before
    t, use_logz, msg = train_kd._resolve_logz_temperature(3.0, 2.0, True)
    assert t == 2.0 and use_logz is True and msg is not None
    t, use_logz, msg = train_kd._resolve_logz_temperature(2.0, 2.0, True)
    assert t == 2.0 and use_logz is True and msg is None
