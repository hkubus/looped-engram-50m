"""CPU regression & parity tests for core KD/GKD, KV-cache, left-padding, Engram, and launcher patches."""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from config import ModelConfig, looped_engram_50m_v15, looped_engram_50m_v4
from engram import EngramTableV4
from losses import (
    chunked_topk_kd_loss,
    chunked_topk_kd_loss_multi,
    jsd_topk_divergence,
    reverse_kl_topk_divergence,
)
from model import (
    ConformalG2StepConditioner,
    LoopedTransformer,
    PlainTransformer,
    build_model,
)
from train_kd import (
    _resolve_logz_temperature,
    extract_teacher_topk,
    generate_on_policy_gkd_batch,
    parse_args,
    train_kd,
)
from triton_kd import compute_topk_kd_stats


def _tiny_v4_cfg(**overrides) -> ModelConfig:
    base = dict(
        vocab_size=256,
        d_emb=16,
        dim=64,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        n_prelude_layers=1,
        n_core_layers=2,
        n_coda_layers=1,
        default_num_loops=4,
        max_loops=8,
        max_seq_len=128,
        engram_d_head=8,
        engram_2gram_primes=(31, 37),
        engram_3gram_primes=(41, 43),
        engram_dropout=0.0,
        engram_core_layer_idx=1,
        nope_layer_indices=(1,),
        eot_token_id=250,
        use_fused_ops=False,
    )
    base.update(overrides)
    return looped_engram_50m_v4(**base)


def _tiny_v15_cfg(**overrides) -> ModelConfig:
    base = dict(
        vocab_size=256,
        d_emb=16,
        dim=64,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        n_prelude_layers=1,
        n_core_layers=2,
        n_coda_layers=1,
        default_num_loops=3,
        max_loops=8,
        max_seq_len=128,
        engram_d_head=8,
        engram_2gram_primes=(31, 37),
        engram_3gram_primes=(41, 43),
        engram_dropout=0.0,
        engram_core_layer_idx=1,
        nope_layer_indices=(1,),
        eot_token_id=250,
        use_fused_ops=False,
    )
    base.update(overrides)
    return looped_engram_50m_v15(**base)


# ---------------------------------------------------------------------------
# 1. Reverse-KL & JSD exact value + analytic gradient parity (incl. Quad-RBF)
# ---------------------------------------------------------------------------


def _full_vocab_bucketed_loss(
    z_s: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_vals: torch.Tensor,
    *,
    temperature: float,
    tail_bucket: bool,
    teacher_logZ: torch.Tensor | None,
    kl_mode: str,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Differentiable full-vocab reference computing T^2 * D(p, q) per token in fp64."""
    z64 = z_s.double()
    inv_t = 1.0 / float(temperature)
    t2 = float(temperature) * float(temperature)
    s_scaled = z64 * inv_t
    lse_s = torch.logsumexp(s_scaled, dim=-1)
    s_topk_logp = s_scaled.gather(-1, topk_idx) - lse_s.unsqueeze(-1)
    q_k = s_topk_logp.exp()

    tl64 = topk_vals.double()
    use_tail = bool(tail_bucket) and (temperature == 1.0 or teacher_logZ is not None)
    if use_tail:
        if teacher_logZ is not None:
            t_logp_raw = tl64 * inv_t - teacher_logZ.double().unsqueeze(-1)
        else:
            t_logp_raw = tl64
        valid_k = (tl64 > -1e3) if teacher_logZ is None else (t_logp_raw > -1e3)
        p_raw = torch.where(valid_k, t_logp_raw.exp(), torch.zeros_like(t_logp_raw))
        m_t_raw = p_raw.sum(dim=-1)
        renorm = m_t_raw.clamp(min=1.0)
        p_k = p_raw / renorm.unsqueeze(-1)
        t_logp_eff = t_logp_raw - renorm.log().unsqueeze(-1)
        tau_t = (1.0 - m_t_raw.clamp(max=1.0)).clamp(min=0.0)
        m_s = (q_k * valid_k.double()).sum(dim=-1)
        q_s_raw = 1.0 - m_s
        q_s = q_s_raw.clamp(min=eps)
        tail_q = q_s_raw > eps

        if kl_mode == "reverse":
            log_eps = math.log(eps)
            t_logp_safe = t_logp_eff.clamp(min=log_eps)
            kl_topk = torch.where(
                valid_k & (q_k > 0.0), q_k * (s_topk_logp - t_logp_safe), torch.zeros_like(q_k)
            ).sum(dim=-1)
            kl_tail = torch.where(
                tail_q,
                q_s * (torch.log(q_s) - torch.log(tau_t.clamp(min=eps))),
                torch.zeros_like(q_s),
            )
            return (kl_topk + kl_tail) * t2
        else:
            m_k = (0.5 * (p_k + q_k)).clamp(min=1e-20)
            kl_p = torch.where(p_k > 0.0, p_k * (t_logp_eff - m_k.log()), torch.zeros_like(p_k)).sum(dim=-1)
            kl_q = torch.where(
                valid_k & (q_k > 0.0), q_k * (s_topk_logp - m_k.log()), torch.zeros_like(q_k)
            ).sum(dim=-1)
            m_tail = (0.5 * (tau_t + q_s)).clamp(min=0.5 * eps)
            kl_pt = torch.where(
                tau_t > 0.0,
                tau_t * (torch.log(tau_t.clamp(min=eps)) - m_tail.log()),
                torch.zeros_like(tau_t),
            )
            kl_qt = torch.where(tail_q, q_s * (q_s.log() - m_tail.log()), torch.zeros_like(q_s))
            return 0.5 * (kl_p + kl_q + kl_pt + kl_qt) * t2
    else:
        t_logp = F.log_softmax(tl64 * inv_t, dim=-1)
        p_k = t_logp.exp()
        s_logp = F.log_softmax(z64.gather(-1, topk_idx) * inv_t, dim=-1)
        q_r = s_logp.exp()
        if kl_mode == "reverse":
            log_eps = math.log(eps)
            return (q_r * (s_logp - t_logp.clamp(min=log_eps))).sum(dim=-1) * t2
        else:
            m_k = (0.5 * (p_k + q_r)).clamp(min=1e-20)
            kl_p = (p_k * (t_logp - m_k.log())).sum(dim=-1)
            kl_q = (q_r * (s_logp - m_k.log())).sum(dim=-1)
            return 0.5 * (kl_p + kl_q) * t2


@pytest.mark.parametrize("kl_mode", ["reverse", "jsd"])
@pytest.mark.parametrize(
    "temperature,tail_bucket,use_logz",
    [
        (1.0, True, False),
        (2.0, True, True),
        (1.0, False, False),
        (2.0, False, False),
    ],
)
def test_reverse_kl_and_jsd_exact_grad_parity_and_gradcheck(
    kl_mode: str, temperature: float, tail_bucket: bool, use_logz: bool
):
    torch.manual_seed(101)
    N, V, K = 6, 32, 6
    z_t = torch.randn(N, V, dtype=torch.float32)
    z_s = torch.randn(N, V, dtype=torch.float32)

    if use_logz:
        t_vals, t_idx = torch.topk(z_t, k=K, dim=-1)
        t_logz = torch.logsumexp(z_t / temperature, dim=-1)
    else:
        t_lp = F.log_softmax(z_t, dim=-1)
        t_vals, t_idx = torch.topk(t_lp, k=K, dim=-1)
        t_logz = None

    inv_t = 1.0 / temperature
    lse_s = torch.logsumexp(z_s * inv_t, dim=-1)
    s_topk = z_s.gather(-1, t_idx)

    kl_tok, a_kl, b_kl = compute_topk_kd_stats(
        s_topk_logits=s_topk,
        lse_t=lse_s,
        topk_logits=t_vals,
        temperature=temperature,
        tail_bucket=tail_bucket,
        teacher_logZ=t_logz,
        kl_mode=kl_mode,
    )

    # Shift-invariance identity: a_kl + sum_k b_kl[k] == 0 identically.
    assert torch.allclose(a_kl + b_kl.sum(dim=-1), torch.zeros_like(a_kl), atol=1e-5)

    # Compare against fp64 autograd reference on full logits.
    z_ref = z_s.double().requires_grad_(True)
    loss_ref = _full_vocab_bucketed_loss(
        z_ref,
        t_idx,
        t_vals,
        temperature=temperature,
        tail_bucket=tail_bucket,
        teacher_logZ=t_logz,
        kl_mode=kl_mode,
    )
    assert torch.allclose(kl_tok, loss_ref.float(), atol=1e-4, rtol=1e-4)

    # Finite-difference gradcheck in fp64 on the reference bucketed divergence.
    def _ref_fn(z_in: torch.Tensor) -> torch.Tensor:
        return _full_vocab_bucketed_loss(
            z_in,
            t_idx,
            t_vals,
            temperature=temperature,
            tail_bucket=tail_bucket,
            teacher_logZ=t_logz,
            kl_mode=kl_mode,
        ).sum()

    assert torch.autograd.gradcheck(_ref_fn, (z_s.double().requires_grad_(True),), eps=1e-6, atol=1e-4)

    # Reconstruct full-vocab analytic gradient from (a_kl, b_kl) and verify exact match with autograd.
    (grad_ref,) = torch.autograd.grad(loss_ref.sum(), (z_ref,))
    p_s = F.softmax(z_s * inv_t, dim=-1)
    grad_analytic = temperature * (a_kl.unsqueeze(-1) * p_s)
    grad_analytic.scatter_add_(dim=-1, index=t_idx, src=temperature * b_kl)
    assert torch.allclose(grad_analytic, grad_ref.float(), atol=1e-4, rtol=1e-4)

    # Also cross-check against losses.py standalone divergence helpers when tail_bucket is active.
    if tail_bucket:
        fn = reverse_kl_topk_divergence if kl_mode == "reverse" else jsd_topk_divergence
        div_ref = fn(z_s, t_idx, t_vals, temperature=temperature, teacher_logZ=t_logz) * (temperature ** 2)
        assert torch.allclose(kl_tok, div_ref, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("kl_mode", ["reverse", "jsd"])
@pytest.mark.parametrize("use_quad", [False, True])
def test_chunked_topk_kd_loss_reverse_and_jsd_with_quad_rbf(kl_mode: str, use_quad: bool):
    torch.manual_seed(202)
    B, T, D, V, K = 2, 5, 16, 48, 8
    x = torch.randn(B, T, D, requires_grad=True)
    w = torch.randn(V, D, requires_grad=True)
    bias = torch.randn(V, requires_grad=True)
    q = torch.randn(B, T, D, requires_grad=True) if use_quad else None
    c_det = torch.tensor(0.3, dtype=torch.float32, requires_grad=True) if use_quad else None

    z_t = torch.randn(B, T, V)
    temperature = 1.5
    t_vals, t_idx = torch.topk(z_t, k=K, dim=-1)
    t_logz = torch.logsumexp(z_t / temperature, dim=-1)
    targets = torch.randint(0, V, (B, T))
    targets[0, 0] = -100

    tot, kl, ce = chunked_topk_kd_loss(
        x,
        w,
        t_idx,
        t_vals,
        targets=targets,
        temperature=temperature,
        alpha=0.8,
        chunk_size=3,
        tail_bucket=True,
        teacher_logZ=t_logz,
        kl_mode=kl_mode,
        backend="chunked",
        bias=bias,
        quad_emb=q,
        c_det=c_det,
    )
    assert torch.isfinite(tot) and torch.isfinite(kl) and torch.isfinite(ce)
    params = [x, w, bias] + ([q, c_det] if use_quad else [])
    grads_chunked = torch.autograd.grad(tot, params)

    # Full-vocab autograd reference with identical Quad-RBF logits.
    x_r = x.detach().clone().requires_grad_(True)
    w_r = w.detach().clone().requires_grad_(True)
    b_r = bias.detach().clone().requires_grad_(True)
    q_r = q.detach().clone().requires_grad_(True) if use_quad else None
    c_r = c_det.detach().clone().requires_grad_(True) if use_quad else None

    logits = F.linear(x_r, w_r, b_r)
    if use_quad:
        w2 = w_r * w_r - (w_r * w_r).mean(dim=0, keepdim=True)
        logits = logits + c_r * F.linear(q_r, w2)
    valid = targets != -100
    kl_tok = _full_vocab_bucketed_loss(
        logits.reshape(-1, V),
        t_idx.reshape(-1, K),
        t_vals.reshape(-1, K),
        temperature=temperature,
        tail_bucket=True,
        teacher_logZ=t_logz.reshape(-1),
        kl_mode=kl_mode,
    ).float()
    kl_ref = (kl_tok * valid.reshape(-1).float()).sum() / valid.sum().float()
    ce_ref = F.cross_entropy(logits.reshape(-1, V), targets.reshape(-1), ignore_index=-100)
    tot_ref = 0.8 * kl_ref + 0.2 * ce_ref
    ref_params = [x_r, w_r, b_r] + ([q_r, c_r] if use_quad else [])
    grads_ref = torch.autograd.grad(tot_ref, ref_params)

    assert torch.allclose(kl, kl_ref, atol=1e-4, rtol=1e-4)
    assert torch.allclose(tot, tot_ref, atol=1e-4, rtol=1e-4)
    for g_c, g_r in zip(grads_chunked, grads_ref):
        assert torch.isfinite(g_c).all()
        assert torch.allclose(g_c, g_r, atol=1e-4, rtol=1e-4)

    # Multi-exit wrapper also accepts reverse and jsd.
    h_stack = torch.stack([x.detach(), x.detach() * 0.5])
    q_stack = torch.stack([q.detach(), q.detach() * 0.5]) if use_quad else None
    tot_m, kl_m, _ = chunked_topk_kd_loss_multi(
        h_stack,
        w.detach(),
        t_idx,
        t_vals,
        targets=targets,
        temperature=temperature,
        alpha=0.8,
        chunk_size=3,
        tail_bucket=True,
        teacher_logZ=t_logz,
        kl_mode=kl_mode,
        backend="chunked",
        bias=bias.detach(),
        quad_embs=q_stack,
        c_det=c_det.detach() if use_quad else None,
    )
    assert tot_m.shape == (2,) and torch.isfinite(tot_m).all()
    assert torch.allclose(kl_m[0], kl.detach(), atol=1e-4)


@pytest.mark.parametrize("kl_mode", ["reverse", "jsd"])
def test_reverse_kl_and_jsd_numerical_edge_cases(kl_mode: str):
    V, K = 16, 4
    t_idx = torch.tensor([[0, 1, 2, 3], [0, 1, 2, 3], [0, 1, 2, 3], [0, 1, 2, 3]], dtype=torch.long)
    # Row 0: student == teacher (exact 0 divergence)
    # Row 1: teacher puts 100% mass on top-K (tau_t == 0), student has tail mass
    # Row 2: student puts ~100% mass on top-K (q_s <= eps), teacher has tail mass
    # Row 3: invalid/padded top-K slots (-1e4) and extreme negative student logits
    z_s = torch.tensor(
        [
            [2.0, 1.0, 0.5, 0.0] + [-1.0] * (V - 4),
            [0.0, 0.0, 0.0, 0.0] + [1.0] * (V - 4),
            [25.0, 24.0, 23.0, 22.0] + [-20.0] * (V - 4),
            [-40.0, 5.0, -50.0, -60.0] + [0.0] * (V - 4),
        ],
        dtype=torch.float32,
    )
    lp0 = F.log_softmax(z_s[0], dim=-1)[:4]
    t_lp = torch.stack(
        [
            lp0,
            torch.log(torch.tensor([0.4, 0.3, 0.2, 0.1])),
            torch.log(torch.tensor([0.1, 0.1, 0.1, 0.1])),
            torch.tensor([math.log(0.5), math.log(0.3), -1e4, -1e4]),
        ]
    )
    lse_s = torch.logsumexp(z_s, dim=-1)
    s_topk = z_s.gather(-1, t_idx)

    kl_tok, a_kl, b_kl = compute_topk_kd_stats(
        s_topk_logits=s_topk,
        lse_t=lse_s,
        topk_logits=t_lp,
        temperature=1.0,
        tail_bucket=True,
        kl_mode=kl_mode,
    )
    assert torch.isfinite(kl_tok).all()
    assert torch.isfinite(a_kl).all()
    assert torch.isfinite(b_kl).all()
    assert abs(float(kl_tok[0].item())) < 1e-6
    assert float(kl_tok[1].item()) > 0.0
    assert float(kl_tok[2].item()) > 0.0

    # Invalid kl_mode still raises ValueError across entry points.
    with pytest.raises(ValueError, match="kl_mode"):
        compute_topk_kd_stats(s_topk, lse_s, t_lp, temperature=1.0, kl_mode="invalid_mode")
    with pytest.raises(ValueError, match="kl_mode"):
        chunked_topk_kd_loss(
            torch.randn(2, 8),
            torch.randn(V, 8),
            t_idx[:2],
            t_lp[:2],
            kl_mode="invalid_mode",
            backend="chunked",
        )


# ---------------------------------------------------------------------------
# 2. train_kd.py logz temperature clamp & online teacher logZ at T != 1.0
# ---------------------------------------------------------------------------


def test_logz_temperature_resolution_and_online_teacher_logz():
    # Offline logz-temperature mismatch clamps T to shard_logz_temp and preserves logZ.
    t_eff, use_logz, warn = _resolve_logz_temperature(
        temperature=2.0, shard_logz_temp=1.5, has_logz=True
    )
    assert t_eff == pytest.approx(1.5)
    assert use_logz is True
    assert warn is not None

    # Unrecorded logz_temperature clamps T -> 1.0 and disables logZ safely.
    t_eff2, use_logz2, warn2 = _resolve_logz_temperature(
        temperature=2.0, shard_logz_temp=None, has_logz=True
    )
    assert t_eff2 == pytest.approx(1.0)
    assert use_logz2 is False
    assert warn2 is not None

    # Online teacher path at T != 1.0 computes exact logZ at the training temperature.
    torch.manual_seed(7)
    cfg = _tiny_v4_cfg()
    teacher = LoopedTransformer(cfg).eval()
    x = torch.randint(0, cfg.vocab_size, (2, 6))
    T_train = 2.5
    tk_idx, tk_logits, t_logz = extract_teacher_topk(
        teacher, x, top_k=8, return_logsumexp=True, logsumexp_temperature=T_train
    )
    with torch.no_grad():
        full_logits = teacher(x, return_logits=True).logits.float()
    expected_logz = torch.logsumexp(full_logits / T_train, dim=-1)
    assert torch.allclose(t_logz, expected_logz, atol=1e-5)
    # Using the extracted teacher_logZ at T=2.5 matches exact bucketed reverse KL = 0 when student == teacher.
    s_topk = full_logits.gather(-1, tk_idx)
    kl_tok, _, _ = compute_topk_kd_stats(
        s_topk_logits=s_topk.reshape(-1, 8),
        lse_t=expected_logz.reshape(-1),
        topk_logits=tk_logits.reshape(-1, 8),
        temperature=T_train,
        tail_bucket=True,
        teacher_logZ=t_logz.reshape(-1),
        kl_mode="reverse",
    )
    assert float(kl_tok.abs().max().item()) < 1e-5


# ---------------------------------------------------------------------------
# 3. On-policy GKD end-to-end on CPU (mock student + teacher)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kl_mode", ["reverse", "jsd"])
def test_on_policy_gkd_end_to_end_cpu(tmp_path: Path, kl_mode: str):
    torch.manual_seed(33)
    cfg = _tiny_v4_cfg(default_num_loops=2, max_loops=4)
    student = LoopedTransformer(cfg)
    teacher = LoopedTransformer(_tiny_v4_cfg(default_num_loops=2, max_loops=4)).eval()

    ckpt_path = tmp_path / "student_init.pt"
    torch.save({"config": cfg.to_dict(), "model_state_dict": student.state_dict()}, ckpt_path)

    prompts_path = tmp_path / "gkd_prompts.jsonl"
    rows = [
        {"prompt_ids": [10, 11, 12], "completion_ids": [20, 21, 22]},
        {"prompt_ids": [13, 14, 15, 16, 17], "completion_ids": [23, 24]},
        {"prompt_ids": [18, 19, 20, 21], "completion_ids": [25, 26, 27]},
        {"prompt_ids": [22, 23], "completion_ids": [28, 29]},
    ]
    prompts_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    # Verify generate_on_policy_gkd_batch masks prompt/pad tokens and selects completions only.
    x_g, y_g, km_g = generate_on_policy_gkd_batch(
        student,
        [(r["prompt_ids"], r["completion_ids"]) for r in rows[:3]],
        seq_len=16,
        max_new_tokens=4,
        temperature=0.0,
        num_loops=2,
        device=torch.device("cpu"),
        pad_token_id=250,
        eos_token_ids={250},
        on_policy=True,
    )
    assert x_g.shape == y_g.shape == km_g.shape
    assert int(km_g.sum().item()) > 0
    assert (y_g[~km_g] == -100).all()
    assert (y_g[km_g] != -100).all()

    out_dir = tmp_path / f"gkd_{kl_mode}"
    args = parse_args(
        [
            "--student-ckpt",
            str(ckpt_path),
            "--out-dir",
            str(out_dir),
            "--device",
            "cpu",
            "--dtype",
            "fp32",
            "--no-compile",
            "--no-fused-ops",
            "--on-policy-gkd",
            "--gkd-prompts",
            str(prompts_path),
            "--gkd-max-new-tokens",
            "4",
            "--gkd-temperature",
            "0.7",
            "--kl-mode",
            kl_mode,
            "--temperature",
            "1.5",
            "--alpha",
            "1.0",
            "--top-k",
            "16",
            "--seq-len",
            "16",
            "--batch-size",
            "2",
            "--grad-accum",
            "1",
            "--max-steps",
            "2",
            "--lr",
            "1e-3",
            "--optimizer",
            "adamw",
            "--log-every",
            "1",
            "--eval-every",
            "0",
            "--save-every",
            "10",
            "--z-loss-weight",
            "0.0",
        ]
    )
    result = train_kd(args, teacher_model=teacher)
    assert result["steps"] == 2
    assert result["tokens_seen"] > 0
    assert len(result["loss_history"]) == 2
    assert all(math.isfinite(v) for v in result["loss_history"])

    final_sd = torch.load(result["final_checkpoint"], map_location="cpu")["model_state_dict"]
    init_sd = student.state_dict()
    max_delta = max(
        float((final_sd[k].float() - init_sd[k].float()).abs().max().item())
        for k in init_sd
        if final_sd[k].is_floating_point()
    )
    assert max_delta > 0.0, "On-policy GKD step must update student parameters"


# ---------------------------------------------------------------------------
# 4. Latent coda KV-cache trap regression test
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("variant", ["v4", "v15"])
def test_latent_coda_kv_cache_prefill_without_logits_parity(variant: str):
    torch.manual_seed(44)
    cfg = _tiny_v4_cfg() if variant == "v4" else _tiny_v15_cfg()
    model = LoopedTransformer(cfg).eval()
    # Open engram_pre_coda and coda weights prominently so skipping coda causes huge drift.
    if getattr(model, "engram_pre_coda", None) is not None:
        with torch.no_grad():
            model.engram_pre_coda.gate_proj.bias.fill_(2.0)

    full_ids = torch.randint(1, 240, (2, 9))
    prompt = full_ids[:, :6]
    cont = full_ids[:, 6:]
    R = cfg.default_num_loops

    with torch.no_grad():
        uncached = model(full_ids, num_loops=R, return_logits=True).logits

        # Prefill with return_logits=False, use_cache=True: coda MUST still populate its KV cache!
        pre_out = model(prompt, num_loops=R, return_logits=False, use_cache=True)
        cache = pre_out.past_key_values
        assert cache is not None
        assert ("coda", R - 1, 0) in cache.kv
        assert cache.kv[("coda", R - 1, 0)][0].shape[2] == prompt.shape[1]

        step_logits = []
        for t in range(cont.shape[1]):
            out_t = model(
                cont[:, t : t + 1],
                num_loops=R,
                return_logits=True,
                past_key_values=cache,
                use_cache=True,
            )
            step_logits.append(out_t.logits)
        cached_cont = torch.cat(step_logits, dim=1)

    diff = float((cached_cont - uncached[:, 6:, :]).abs().max().item())
    assert diff < 1e-4, f"Coda KV-cache parity failed for {variant}: maxdiff={diff}"

    # Also verify loopcd_mode="logits" prefill with return_logits=False populates early+final coda KV caches.
    with torch.no_grad():
        uncached_cd = model(
            full_ids, num_loops=R, return_logits=True, loopcd_mode="logits", loopcd_early_loop=1, loopcd_alpha=0.5
        ).logits
        pre_cd = model(
            prompt,
            num_loops=R,
            return_logits=False,
            use_cache=True,
            loopcd_mode="logits",
            loopcd_early_loop=1,
            loopcd_alpha=0.5,
        )
        cache_cd = pre_cd.past_key_values
        assert cache_cd is not None
        assert ("coda", 0, 0) in cache_cd.kv and ("coda", R - 1, 0) in cache_cd.kv
        cd_steps = []
        for t in range(cont.shape[1]):
            cd_steps.append(
                model(
                    cont[:, t : t + 1],
                    num_loops=R,
                    return_logits=True,
                    past_key_values=cache_cd,
                    use_cache=True,
                    loopcd_mode="logits",
                    loopcd_early_loop=1,
                    loopcd_alpha=0.5,
                ).logits
            )
        cached_cd = torch.cat(cd_steps, dim=1)
    diff_cd = float((cached_cd - uncached_cd[:, 6:, :]).abs().max().item())
    assert diff_cd < 1e-4, f"LoopCD coda KV-cache parity failed for {variant}: maxdiff={diff_cd}"


# ---------------------------------------------------------------------------
# 5. Left-padded batched decode exact parity vs unpadded batch=1
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("variant", ["v4", "v15", "plain"])
@pytest.mark.parametrize("pad_equals_eot", [True, False])
def test_left_padded_batched_prefill_and_decode_parity(variant: str, pad_equals_eot: bool):
    torch.manual_seed(55)
    if variant == "v4":
        cfg = _tiny_v4_cfg(default_num_loops=3)
        model = LoopedTransformer(cfg).eval()
    elif variant == "v15":
        cfg = _tiny_v15_cfg(default_num_loops=3)
        model = LoopedTransformer(cfg).eval()
    else:
        cfg = ModelConfig(
            variant="plain_50m",
            is_looped=False,
            n_layers=3,
            vocab_size=256,
            d_emb=16,
            dim=64,
            n_heads=4,
            n_kv_heads=2,
            d_ff=128,
            max_seq_len=128,
            use_fused_ops=False,
            use_gated_attn=True,
        )
        model = PlainTransformer(cfg).eval()

    # Make Canon-A/C and EngramGate dw_conv non-zero so conv padding leaks would fail loudly!
    with torch.no_grad():
        for m in model.modules():
            if hasattr(m, "dw_conv") and isinstance(m.dw_conv, torch.nn.Conv1d):
                m.dw_conv.weight.normal_(mean=0.0, std=0.2)
                if m.dw_conv.bias is not None:
                    m.dw_conv.bias.normal_(mean=0.0, std=0.05)

    pad_id = 250 if pad_equals_eot else 249
    # Three sequences of distinct prompt lengths [3, 5, 8], avoiding EOT (250) inside real prompts.
    prompts = [
        [11, 22, 33],
        [44, 55, 66, 77, 88],
        [91, 92, 93, 94, 95, 96, 97, 98],
    ]
    decode_toks = [
        [101, 102, 103, 104],
        [111, 112, 113, 114],
        [121, 122, 123, 124],
    ]
    B = len(prompts)
    max_p = max(len(p) for p in prompts)

    # (a) Reference: unpadded batch-size-1 prefill + 4 cached decode steps.
    ref_prefill_last = []
    ref_decode = [[] for _ in range(B)]
    with torch.no_grad():
        for b in range(B):
            p_t = torch.tensor([prompts[b]], dtype=torch.long)
            o_pre = model(p_t, return_logits=True, use_cache=True)
            ref_prefill_last.append(o_pre.logits[0, -1])
            c_b = o_pre.past_key_values
            for step_i in range(4):
                tok_t = torch.tensor([[decode_toks[b][step_i]]], dtype=torch.long)
                o_dec = model(tok_t, return_logits=True, past_key_values=c_b, use_cache=True)
                ref_decode[b].append(o_dec.logits[0, 0])

    # (b) Batched left-padded prefill + 4 cached decode steps (mix explicit mask and cache-retained mask).
    padded = torch.full((B, max_p), pad_id, dtype=torch.long)
    attn_mask = torch.zeros((B, max_p), dtype=torch.bool)
    for b, p in enumerate(prompts):
        lp = len(p)
        padded[b, max_p - lp :] = torch.tensor(p, dtype=torch.long)
        attn_mask[b, max_p - lp :] = True

    with torch.no_grad():
        out_pre = model(padded, return_logits=True, use_cache=True, attention_mask=attn_mask)
        assert torch.isfinite(out_pre.logits).all(), "Left-padded prefill produced NaN/Inf"
        cache = out_pre.past_key_values
        assert cache is not None

        for b in range(B):
            diff_pre = float((out_pre.logits[b, -1] - ref_prefill_last[b]).abs().max().item())
            assert diff_pre < 1e-4, f"{variant} prefill mismatch seq {b}: maxdiff={diff_pre}"

        # Snapshot/rollback sanity before decode step 0
        snap = cache.snapshot()
        cur_mask = attn_mask
        for step_i in range(4):
            tok_batch = torch.tensor([[decode_toks[b][step_i]] for b in range(B)], dtype=torch.long)
            cur_mask = torch.cat((cur_mask, torch.ones((B, 1), dtype=torch.bool)), dim=1)
            # Test explicit (B, T_total) mask on even steps and auto-extended cache mask on odd steps.
            pass_mask = cur_mask if (step_i % 2 == 0) else None
            out_dec = model(
                tok_batch,
                return_logits=True,
                past_key_values=cache,
                use_cache=True,
                attention_mask=pass_mask,
            )
            assert torch.isfinite(out_dec.logits).all()
            for b in range(B):
                diff_d = float((out_dec.logits[b, 0] - ref_decode[b][step_i]).abs().max().item())
                assert diff_d < 1e-4, (
                    f"{variant} decode step {step_i} seq {b} mismatch: maxdiff={diff_d}"
                )

        # Rollback and verify step 0 reproduces identically.
        cache.rollback(snap)
        tok0 = torch.tensor([[decode_toks[b][0]] for b in range(B)], dtype=torch.long)
        mask0 = torch.cat((attn_mask, torch.ones((B, 1), dtype=torch.bool)), dim=1)
        out_rb = model(
            tok0, return_logits=True, past_key_values=cache, use_cache=True, attention_mask=mask0
        )
        for b in range(B):
            assert float((out_rb.logits[b, 0] - ref_decode[b][0]).abs().max().item()) < 1e-4


# ---------------------------------------------------------------------------
# 6. Engram causal prefix-count Forking mask test
# ---------------------------------------------------------------------------


def test_engram_v4_forking_mask_is_strictly_causal():
    torch.manual_seed(66)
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
    tbl.set_freq_mask_active(True, tau=2)

    # Repeat bigram (5, 6) at positions (0,1), (3,4), (6,7).
    ids_a = torch.tensor([[5, 6, 7, 5, 6, 8, 5, 6]], dtype=torch.long)
    # Modify future token at t=4 (changing the repeat) -> MUST have 0.0 diff for all positions <= 3!
    ids_b = ids_a.clone()
    ids_b[0, 4] = 99

    out_a = tbl(ids_a)
    out_b = tbl(ids_b)
    diff_prefix = float((out_a[:, :4, :] - out_b[:, :4, :]).abs().max().item())
    assert diff_prefix == 0.0, f"Future token leaked into prefix: maxdiff={diff_prefix}"

    # Verify first occurrence at t=1 is kept (matches unmasked), while 2nd/3rd at t=4,7 are masked.
    tbl.set_freq_mask_active(False)
    out_unmasked = tbl(ids_a)
    assert torch.equal(out_a[:, :2, :], out_unmasked[:, :2, :])
    assert torch.equal(out_a[:, :, :8], out_unmasked[:, :, :8])  # unigram always intact
    assert float(out_a[0, 4, 8:].abs().sum().item()) < float(out_unmasked[0, 4, 8:].abs().sum().item())

    # Left-padded valid_mask must not shift prefix counts of real tokens.
    tbl.set_freq_mask_active(True, tau=2)
    ids_pad = torch.tensor([[5, 6, 5, 6, 5, 6, 7, 5, 6, 8, 5, 6]], dtype=torch.long)
    vm = torch.tensor([[False, False, False, False, True, True, True, True, True, True, True, True]])
    out_pad = tbl(ids_pad, valid_mask=vm)
    assert torch.equal(out_pad[:, 4:, :], out_a)


# ---------------------------------------------------------------------------
# 7. Backward-compatible config/checkpoint loading & run_g4.sh 100m v4 check
# ---------------------------------------------------------------------------


def test_backward_compat_v4_checkpoint_and_new_config_knobs():
    torch.manual_seed(77)
    cfg = _tiny_v4_cfg()
    model = build_model(cfg, load_canon_from_tokenizer=False).eval()
    sd = model.state_dict()
    # delta_erasure_logit remains registered so strict=True loads existing v4 checkpoints cleanly.
    assert any(k.endswith(".delta_erasure_logit") for k in sd)

    # Simulate loading a legacy v4 config dict that omits the new optional fields.
    legacy_dict = cfg.to_dict()
    legacy_dict.pop("engram_pre_coda_loop_decay", None)
    legacy_dict.pop("conformal_decay_floor", None)
    cfg_reloaded = ModelConfig.from_dict(legacy_dict)
    assert cfg_reloaded.engram_pre_coda_loop_decay is None
    assert cfg_reloaded.conformal_decay_floor == 0.0

    model_reloaded = build_model(cfg_reloaded, load_canon_from_tokenizer=False).eval()
    model_reloaded.load_state_dict(sd, strict=True)

    x = torch.randint(0, cfg.vocab_size, (2, 8))
    with torch.no_grad():
        assert torch.equal(model(x).logits, model_reloaded(x).logits)

    # New optional knobs behave as specified when explicitly enabled.
    cfg_tuned = _tiny_v4_cfg(engram_pre_coda_loop_decay=0.0, conformal_decay_floor=0.25)
    model_tuned = build_model(cfg_tuned, load_canon_from_tokenizer=False)
    assert model_tuned.engram_pre_coda.loop_depth_decay == 0.0
    assert model_tuned.engram_core_gate.loop_depth_decay == pytest.approx(0.35)
    assert isinstance(model_tuned.step_cond, ConformalG2StepConditioner)
    assert float(model_tuned.step_cond._decay(32).item()) == pytest.approx(0.25)

    # Default floor=0.0 preserves legacy asymptotic decay to 0.
    assert float(model.step_cond._decay(32).item()) < 1e-5


def test_run_g4_includes_looped_engram_100m_v4():
    script = Path(__file__).resolve().parent.parent / "run_g4.sh"
    assert script.is_file()
    syntax = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
    assert syntax.returncode == 0, syntax.stderr

    probe = (
        'VARIANT="looped_engram_100m_v4"; IS_100M_VARIANT=0; '
        'eval "$(sed -n \'/^case "\\$VARIANT" in/,/^esac$/p\' '
        + str(script)
        + ' | head -n 6)"; echo "$IS_100M_VARIANT"'
    )
    out = subprocess.run(["bash", "-c", probe], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "1"
