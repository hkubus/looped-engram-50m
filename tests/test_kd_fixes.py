"""Comprehensive unit tests for P0 KD, optimizer, and eval fixes (B1, B2, B3, B4, B9)."""

from __future__ import annotations

import ast
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import eval_mc
import losses
import optim
import train_kd
import triton_kd
from model import PreludeGate, build_model


_TINY_CFG = dict(
    vocab_size=128,
    dim=32,
    d_emb=16,
    n_heads=4,
    n_kv_heads=2,
    d_ff=64,
    max_seq_len=32,
    n_prelude_layers=1,
    n_core_layers=1,
    n_coda_layers=1,
    engram_core_layer_idx=0,
    default_num_loops=3,
    max_loops=6,
    engram_2gram_primes=(31, 37, 41, 43),
    engram_3gram_primes=(53, 59, 61, 67),
    engram_dropout=0.0,
)


# ---------------------------------------------------------------------------
# B1: Top-K exact residual tail bucket, skew-KL, and alpha annealing
# ---------------------------------------------------------------------------


def _dense_tail_bucket_ref(
    x: torch.Tensor,
    w: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_logits: torch.Tensor,
    targets: torch.Tensor | None,
    kl_mask: torch.Tensor | None,
    temperature: float,
    alpha: float,
    tail_bucket: bool,
    teacher_logZ: torch.Tensor | None,
    kl_mode: str,
    skew_alpha: float,
    ignore_index: int = -100,
    eps: float = 1e-7,
):
    logits = F.linear(x, w).float()  # (N, V)
    inv_t = 1.0 / temperature
    s_logp_all = F.log_softmax(logits * inv_t, dim=-1)
    s_topk_logp = s_logp_all.gather(-1, topk_idx)
    s_topk_p = s_topk_logp.exp()

    use_tail = tail_bucket and (temperature == 1.0 or teacher_logZ is not None)
    if use_tail:
        if teacher_logZ is not None:
            t_logp = topk_logits.float() * inv_t - teacher_logZ.float().unsqueeze(-1)
        else:
            t_logp = topk_logits.float()
        t_p = t_logp.exp()
        m_t = t_p.sum(dim=-1)
        tau_t = (1.0 - m_t).clamp(min=0.0)
        q_s = (1.0 - s_topk_p.sum(dim=-1)).clamp(min=eps)
    else:
        t_logp = F.log_softmax(topk_logits.float() * inv_t, dim=-1)
        t_p = t_logp.exp()
        tau_t = torch.zeros_like(t_p[:, 0])
        q_s = torch.ones_like(tau_t)

    if kl_mode == "forward":
        kl_topk = (t_p * (t_logp - s_topk_logp)).sum(dim=-1)
        kl_tail = (
            tau_t * (torch.log(tau_t.clamp(min=eps)) - torch.log(q_s))
            if use_tail
            else torch.zeros_like(tau_t)
        )
        kl_tok = (kl_topk + kl_tail) * (temperature ** 2)
    else:
        lam = skew_alpha
        mix_k = (lam * t_p + (1.0 - lam) * s_topk_p).clamp(min=eps)
        kl_topk = (t_p * (t_logp - torch.log(mix_k))).sum(dim=-1)
        if use_tail:
            mix_tail = (lam * tau_t + (1.0 - lam) * q_s).clamp(min=eps)
            kl_tail = tau_t * (torch.log(tau_t.clamp(min=eps)) - torch.log(mix_tail))
        else:
            kl_tail = torch.zeros_like(tau_t)
        kl_tok = (kl_topk + kl_tail) * (temperature ** 2)

    if targets is not None:
        ce_valid = targets != ignore_index
        kl_valid = (ce_valid & kl_mask) if kl_mask is not None else ce_valid
        kl_mean = (kl_tok * kl_valid.float()).sum() / kl_valid.float().sum().clamp(min=1.0)
        ce_mean = (
            F.cross_entropy(logits, targets, ignore_index=ignore_index, reduction="sum")
            / ce_valid.float().sum().clamp(min=1.0)
            if alpha < 1.0
            else torch.zeros((), dtype=torch.float32)
        )
    else:
        kl_valid = kl_mask if kl_mask is not None else torch.ones_like(kl_tok, dtype=torch.bool)
        kl_mean = (kl_tok * kl_valid.float()).sum() / kl_valid.float().sum().clamp(min=1.0)
        ce_mean = torch.zeros((), dtype=torch.float32)

    tot = alpha * kl_mean + (1.0 - alpha) * ce_mean
    return tot, kl_mean, ce_mean


@pytest.mark.parametrize("temperature", [1.0, 2.0])
@pytest.mark.parametrize("with_targets", [True, False])
@pytest.mark.parametrize("with_kl_mask", [True, False])
@pytest.mark.parametrize("tail_bucket", [True, False])
@pytest.mark.parametrize("kl_mode", ["forward", "skew"])
def test_b1_b2_kd_exact_fp32_forward_and_backward_parity(
    temperature: float,
    with_targets: bool,
    with_kl_mask: bool,
    tail_bucket: bool,
    kl_mode: str,
):
    """Exact fp32 forward + backward parity (dX, dW) across T, targets, kl_mask, tail_bucket, kl_mode."""
    torch.manual_seed(42)
    N, D, V, K = 14, 16, 64, 8
    x_base = torch.randn(N, D)
    w_base = torch.randn(V, D)
    teacher_raw = torch.randn(N, V) * 1.5

    if temperature == 1.0:
        t_full_lp = F.log_softmax(teacher_raw, dim=-1)
        t_vals, t_idx = torch.topk(t_full_lp, k=K, dim=-1)
        t_logz = None
    else:
        t_vals, t_idx = torch.topk(teacher_raw, k=K, dim=-1)
        t_logz = torch.logsumexp(teacher_raw / temperature, dim=-1) if tail_bucket else None

    targets = torch.randint(0, V, (N,)) if with_targets else None
    if targets is not None:
        targets[:2] = -100
    kl_mask = (torch.arange(N) % 2 == 0) if with_kl_mask else None

    x1 = x_base.clone().requires_grad_(True)
    w1 = w_base.clone().requires_grad_(True)
    tot1, kl1, ce1 = losses.chunked_topk_kd_loss(
        x1,
        w1,
        t_idx,
        t_vals,
        targets=targets,
        temperature=temperature,
        alpha=0.7,
        chunk_size=5,
        kl_mask=kl_mask,
        tail_bucket=tail_bucket,
        teacher_logZ=t_logz,
        kl_mode=kl_mode,
        skew_alpha=0.4,
    )
    tot1.backward()

    x2 = x_base.clone().requires_grad_(True)
    w2 = w_base.clone().requires_grad_(True)
    tot2, kl2, ce2 = _dense_tail_bucket_ref(
        x2,
        w2,
        t_idx,
        t_vals,
        targets=targets,
        kl_mask=kl_mask,
        temperature=temperature,
        alpha=0.7,
        tail_bucket=tail_bucket,
        teacher_logZ=t_logz,
        kl_mode=kl_mode,
        skew_alpha=0.4,
    )
    tot2.backward()

    torch.testing.assert_close(kl1, kl2, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(ce1, ce2, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(tot1, tot2, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(x1.grad, x2.grad, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(w1.grad, w2.grad, atol=1e-4, rtol=1e-4)

    # Also verify triton_topk_kd_loss entry point matches identically (uses Triton on CUDA, chunked on CPU)
    x3 = x_base.clone().requires_grad_(True)
    w3 = w_base.clone().requires_grad_(True)
    tot3, kl3, ce3 = triton_kd.triton_topk_kd_loss(
        x3,
        w3,
        t_idx,
        t_vals,
        targets=targets,
        temperature=temperature,
        alpha=0.7,
        chunk_size=5,
        kl_mask=kl_mask,
        tail_bucket=tail_bucket,
        teacher_logZ=t_logz,
        kl_mode=kl_mode,
        skew_alpha=0.4,
    )
    tot3.backward()
    torch.testing.assert_close(tot3, tot2, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(x3.grad, x2.grad, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(w3.grad, w2.grad, atol=1e-4, rtol=1e-4)


def test_b1_tail_bucket_zero_kl_and_zero_grad_at_exact_match():
    """When student matches teacher exactly, tail-bucket KL and its gradient are 0."""
    torch.manual_seed(7)
    N, D, V, K = 6, 16, 48, 8
    x = torch.randn(N, D, requires_grad=True)
    w = torch.randn(V, D, requires_grad=True)
    with torch.no_grad():
        logits = F.linear(x, w)
        t_lp = F.log_softmax(logits, dim=-1)
        t_vals, t_idx = torch.topk(t_lp, k=K, dim=-1)

    tot, kl, _ = losses.chunked_topk_kd_loss(
        x, w, t_idx, t_vals, targets=None, temperature=1.0, alpha=1.0, tail_bucket=True
    )
    tot.backward()
    assert abs(float(kl.item())) < 1e-6
    assert float(x.grad.abs().max().item()) < 1e-5
    assert float(w.grad.abs().max().item()) < 1e-5


def test_b1_tail_bucket_prevents_tail_mass_collapse_vs_renorm():
    """With tail_bucket=True, a uniform student matching teacher's tail mass has zero tail push."""
    N, D, V, K = 4, 8, 32, 4
    torch.manual_seed(13)
    # Teacher puts 50% mass on top-4 (0.125 each) and 50% in tail.
    t_idx = torch.arange(K).unsqueeze(0).expand(N, K).clone()
    t_lp = torch.full((N, K), float(torch.log(torch.tensor(0.125))))
    # Student puts 90% mass on top-4 (too little tail mass): tail bucket should push tail UP
    # (negative gradient on tail logits), whereas renorm pushes tail DOWN (positive gradient).
    logits = torch.zeros(N, V, requires_grad=True)
    with torch.no_grad():
        logits[:, :K] = 4.0  # puts ~94% mass in top-K, ~6% in tail (< 50%)

    # Check gradient via compute_topk_kd_stats
    lse = torch.logsumexp(logits.detach(), dim=-1)
    _, a_tail, _ = triton_kd.compute_topk_kd_stats(
        logits.detach()[:, :K], lse, t_lp, temperature=1.0, tail_bucket=True
    )
    _, a_renorm, _ = triton_kd.compute_topk_kd_stats(
        logits.detach()[:, :K], lse, t_lp, temperature=1.0, tail_bucket=False
    )
    # Tail gradient is a_kl * p_s[v]: negative for tail_bucket (push tail up), positive for renorm (push tail down)
    assert (a_tail < 0.0).all()
    assert (a_renorm > 0.0).all()


def test_b1_offline_default_temperature_and_alpha_annealing():
    """Offline --teacher-logits-dir defaults temperature to 1.0 while honoring explicit --temperature."""
    a_off = train_kd.parse_args(["--teacher-logits-dir", "/tmp/shards"])
    assert a_off.temperature == 1.0
    assert a_off.tail_bucket is True

    a_off_explicit = train_kd.parse_args(["--teacher-logits-dir", "/tmp/shards", "--temperature", "1.5"])
    assert a_off_explicit.temperature == 1.5

    a_on = train_kd.parse_args([])
    assert a_on.temperature == 2.0

    # Linear alpha annealing
    assert train_kd._compute_step_alpha(0.9, -1.0, step=5, total_steps=10) == pytest.approx(0.9)
    assert train_kd._compute_step_alpha(0.9, 0.5, step=1, total_steps=5) == pytest.approx(0.9)
    assert train_kd._compute_step_alpha(0.9, 0.5, step=3, total_steps=5) == pytest.approx(0.7)
    assert train_kd._compute_step_alpha(0.9, 0.5, step=5, total_steps=5) == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# B2: Triton KD kernel syntax, import, NO_FUSED_OPS guard, and CUDA parity
# ---------------------------------------------------------------------------


def test_b2_triton_kd_module_syntax_and_no_fused_ops(monkeypatch):
    src = Path(triton_kd.__file__).read_text(encoding="utf-8")
    ast.parse(src)
    monkeypatch.setenv("NO_FUSED_OPS", "1")
    assert triton_kd.has_triton_kd() is False


@pytest.mark.skipif(
    not (torch.cuda.is_available() and triton_kd.has_triton_kd()),
    reason="CUDA + Triton required for GPU kernel parity test",
)
@pytest.mark.parametrize("temperature", [1.0, 2.0])
@pytest.mark.parametrize("tail_bucket", [True, False])
def test_b2_triton_kd_cuda_parity_vs_chunked_ref(temperature: float, tail_bucket: bool):
    torch.manual_seed(99)
    device = torch.device("cuda")
    N, D, V, K = 64, 64, 512, 8
    x_base = torch.randn(N, D, device=device, dtype=torch.float32)
    w_base = torch.randn(V, D, device=device, dtype=torch.float32)
    teacher_raw = torch.randn(N, V, device=device)
    if temperature == 1.0:
        t_vals, t_idx = torch.topk(F.log_softmax(teacher_raw, dim=-1), k=K, dim=-1)
        t_logz = None
    else:
        t_vals, t_idx = torch.topk(teacher_raw, k=K, dim=-1)
        t_logz = torch.logsumexp(teacher_raw / temperature, dim=-1) if tail_bucket else None
    targets = torch.randint(0, V, (N,), device=device)
    targets[:5] = -100
    kl_mask = torch.arange(N, device=device) % 2 == 0

    x1 = x_base.clone().requires_grad_(True)
    w1 = w_base.clone().requires_grad_(True)
    tot1, kl1, ce1 = losses.chunked_topk_kd_loss(
        x1, w1, t_idx, t_vals, targets=targets, temperature=temperature, alpha=0.7,
        kl_mask=kl_mask, tail_bucket=tail_bucket, teacher_logZ=t_logz, backend="triton",
    )
    tot1.backward()

    x2 = x_base.clone().requires_grad_(True)
    w2 = w_base.clone().requires_grad_(True)
    tot2, kl2, ce2 = losses.chunked_topk_kd_loss(
        x2, w2, t_idx, t_vals, targets=targets, temperature=temperature, alpha=0.7,
        kl_mask=kl_mask, tail_bucket=tail_bucket, teacher_logZ=t_logz, backend="chunked",
    )
    tot2.backward()

    torch.testing.assert_close(tot1, tot2, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(kl1, kl2, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(ce1, ce2, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(x1.grad, x2.grad, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(w1.grad, w2.grad, atol=1e-3, rtol=1e-3)


# ---------------------------------------------------------------------------
# B3: Embedding weight_decay=0.0 & PreludeGate.gate_proj split in Muon
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("opt_name", ["adamw", "muon"])
def test_b3_embeddings_have_zero_weight_decay(opt_name: str):
    """B3: tok_emb (embedding table) has wd=0.0; emb_proj_* 2D projections get proper WD.

    Updated for #347 fix: emb_proj_in/emb_proj_out/emb_proj_out_quad are full-rank
    2D linear projections and must receive weight decay. They were accidentally
    matched by the "emb" substring in _is_no_decay_embedding_or_bias, causing
    4.4x unbounded std growth on emb_proj_in.weight during Stage 1.
    """
    model = build_model("looped_engram_50m", load_canon_from_tokenizer=False, **_TINY_CFG)
    opt = optim.build_optimizer(model, optimizer_name=opt_name, lr=1e-3, weight_decay=0.1)

    wd_by_id = {}
    muon_by_id = {}
    for g in opt.param_groups:
        for p in g["params"]:
            wd_by_id[id(p)] = float(g["weight_decay"])
            muon_by_id[id(p)] = bool(g.get("use_muon", False))

    # tok_emb stays in the no-decay group (it is the tied embedding table)
    assert wd_by_id[id(model.tok_emb.weight)] == 0.0
    assert muon_by_id[id(model.tok_emb.weight)] is False

    # emb_proj_* 2D projections now get proper weight decay (the #347 fix)
    assert wd_by_id[id(model.emb_proj_in.weight)] == 0.1
    assert muon_by_id[id(model.emb_proj_in.weight)] is False  # still AdamW, not Muon
    assert wd_by_id[id(model.emb_proj_out.weight)] == 0.1
    assert muon_by_id[id(model.emb_proj_out.weight)] is False


def test_b3_prelude_gate_proj_col_split_exact_parity():
    """Splitting PreludeGate.gate_proj (dim x 2*dim) along dim=1 matches two dim x dim Muon matrices."""
    torch.manual_seed(21)
    dim = 32
    gate = PreludeGate(dim)

    # Split model: two separate dim x dim linear layers initialized identically to gate.gate_proj halves
    w_h = nn.Parameter(gate.gate_proj.weight[:, :dim].detach().clone())
    w_p = nn.Parameter(gate.gate_proj.weight[:, dim:].detach().clone())

    opt_fused = optim.build_optimizer(gate, optimizer_name="muon", muon_lr=0.05, muon_weight_decay=0.02)
    muon_group = next(g for g in opt_fused.param_groups if g["name"] == "muon_2d")
    gp_idx = next(i for i, p in enumerate(muon_group["params"]) if p is gate.gate_proj.weight)
    assert muon_group["param_splits"][gp_idx] == (dim, dim)
    assert muon_group["param_split_dims"][gp_idx] == 1

    opt_ref = optim.MuonAdamW(
        [{"name": "muon_2d", "params": [w_h, w_p], "lr": 0.05, "weight_decay": 0.02, "use_muon": True}],
        muon_lr=0.05,
        batched_ns=True,
    )

    for _ in range(3):
        grad_full = torch.randn_like(gate.gate_proj.weight)
        gate.gate_proj.weight.grad = grad_full.clone()
        w_h.grad = grad_full[:, :dim].clone()
        w_p.grad = grad_full[:, dim:].clone()
        opt_fused.step()
        opt_ref.step()

    expected = torch.cat([w_h.detach(), w_p.detach()], dim=1)
    torch.testing.assert_close(gate.gate_proj.weight.detach(), expected, atol=1e-5, rtol=1e-5)


def test_b3_legacy_checkpoint_resume_migrates_emb_from_decay_to_no_decay():
    """Resuming a pre-B3 checkpoint (where tok_emb/emb_proj were in decay) preserves AdamW moments."""
    model = build_model("looped_engram_50m", load_canon_from_tokenizer=False, **_TINY_CFG)
    opt_new = optim.build_optimizer(model, optimizer_name="muon", lr=1e-3, weight_decay=0.1)

    # Synthesize a pre-B3 optimizer state_dict using legacy_emb_decay=True
    sd = model.state_dict()
    legacy_buckets = optim._partition_saved_param_names(sd, is_muon=True, legacy_emb_decay=True)
    legacy_groups = []
    legacy_state = {}
    tok_emb_exp_avg = None
    pid = 0
    for gname in ("muon_2d", "adamw_decay", "adamw_no_decay", "engram_tables"):
        entries = legacy_buckets.get(gname, [])
        if not entries:
            continue
        pids = []
        for pname, ptensor in entries:
            pids.append(pid)
            if gname == "muon_2d":
                legacy_state[pid] = {"momentum_buffer": torch.randn_like(ptensor)}
            else:
                ea = torch.randn_like(ptensor)
                if pname == "tok_emb.weight":
                    tok_emb_exp_avg = ea.clone()
                legacy_state[pid] = {
                    "step": torch.tensor(100.0),
                    "exp_avg": ea,
                    "exp_avg_sq": torch.rand_like(ptensor) + 1e-3,
                }
            pid += 1
        legacy_groups.append({"name": gname, "use_muon": gname == "muon_2d", "params": pids})

    status = optim.load_optimizer_state_compat(
        opt_new, {"param_groups": legacy_groups, "state": legacy_state}, model, saved_model_sd=sd
    )
    assert status.startswith("fused_migrated")
    assert tok_emb_exp_avg is not None
    torch.testing.assert_close(opt_new.state[model.tok_emb.weight]["exp_avg"], tok_emb_exp_avg)


# ---------------------------------------------------------------------------
# B4: --final-exit-only default, self-distillation stop-grad, margin-rank, engram-dropout
# ---------------------------------------------------------------------------


def test_b4_cli_defaults_and_flags():
    args_default = train_kd.parse_args([])
    assert args_default.final_exit_only is True
    assert args_default.self_distill_weight == 0.0
    assert args_default.margin_rank_weight == 0.0
    assert args_default.engram_dropout is None

    args_compat = train_kd.parse_args(["--final-exit-only"])
    assert args_compat.final_exit_only is True

    args_all = train_kd.parse_args(["--all-exits", "--engram-dropout", "0.05"])
    assert args_all.final_exit_only is False
    assert args_all.engram_dropout == pytest.approx(0.05)


def test_b4_self_distill_and_margin_rank_stop_grad_isolation():
    """Self-distillation sends 0 grad to exit R; margin-rank sends 0 grad to early exits r < R."""
    torch.manual_seed(33)
    B, T, D, V = 2, 6, 16, 48
    h_early = torch.randn(B, T, D, requires_grad=True)
    h_final = torch.randn(B, T, D, requires_grad=True)
    w = torch.randn(V, D, requires_grad=True)
    y = torch.randint(0, V, (B, T))

    # 1. Stop-grad self-distillation: exit R -> early exit
    self_idx, self_lp = train_kd._extract_student_topk_logprobs(h_final, w, top_k=8, chunk_size=4)
    _, sd_kl, _ = losses.chunked_topk_kd_loss(
        h_early, w, self_idx, self_lp, targets=y, temperature=1.0, alpha=1.0, tail_bucket=True
    )
    sd_kl.backward()
    assert h_early.grad is not None and h_early.grad.abs().sum().item() > 0.0
    assert h_final.grad is None  # strictly detached!

    # 2. Detached monotonic margin-rank: relu(m + ce_R - stop_grad(ce_r))
    h_early.grad = None
    w.grad = None
    ce_R = losses.chunked_linear_cross_entropy(h_final, w, y, chunk_size=4)
    with torch.no_grad():
        ce_r_det = losses.chunked_linear_cross_entropy(h_early.detach(), w.detach(), y, chunk_size=4)
    # Use a large margin so ReLU is strictly active
    mr_loss = F.relu(100.0 + ce_R - ce_r_det)
    mr_loss.backward()
    assert h_final.grad is not None and h_final.grad.abs().sum().item() > 0.0
    assert h_early.grad is None  # strictly detached (no gradient ascent on early exits)!


def test_b4_train_kd_smoke_with_self_distill_margin_rank_and_engram_dropout(tmp_path: Path):
    """End-to-end 2-step train_kd smoke with B1+B3+B4 flags enabled."""
    class _TinyTeacher(nn.Module):
        def __init__(self, vocab_size: int):
            super().__init__()
            self.emb = nn.Embedding(vocab_size, 16)
            self.head = nn.Linear(16, vocab_size)

        def forward(self, input_ids, use_cache=False):
            return SimpleNamespace(logits=self.head(self.emb(input_ids)))

    teacher = _TinyTeacher(_TINY_CFG["vocab_size"])
    args = train_kd.parse_args(
        [
            "--synthetic",
            "--out-dir",
            str(tmp_path / "kd_out"),
            "--seq-len",
            "16",
            "--batch-size",
            "2",
            "--grad-accum",
            "1",
            "--max-steps",
            "2",
            "--top-k",
            "8",
            "--temperature",
            "1.0",
            "--alpha",
            "0.8",
            "--alpha-end",
            "0.5",
            "--kl-mode",
            "skew",
            "--skew-alpha",
            "0.3",
            "--self-distill-weight",
            "0.1",
            "--margin-rank-weight",
            "0.1",
            "--engram-dropout",
            "0.05",
            "--device",
            "cpu",
            "--dtype",
            "fp32",
            "--no-compile",
            "--log-every",
            "1",
            "--eval-every",
            "0",
            "--save-every",
            "0",
        ]
    )
    res = train_kd.train_kd(args, teacher_model=teacher, student_overrides=_TINY_CFG)
    assert res["steps"] == 2
    assert len(res["loss_history"]) == 2
    assert all(torch.isfinite(torch.tensor(v)) for v in res["loss_history"])
    ckpt = torch.load(Path(res["final_checkpoint"]), map_location="cpu", weights_only=False)
    assert ckpt["config"]["engram_dropout"] == pytest.approx(0.05)


# ---------------------------------------------------------------------------
# B9: eval_mc delimiter-space denominator, --chatml, and --hf-model parity
# ---------------------------------------------------------------------------


def test_b9_eval_mc_strips_leading_delimiter_space():
    assert eval_mc._completion_char_len(" cat") == 3
    assert eval_mc._completion_char_len("cat") == 3
    assert eval_mc._completion_char_len(" ") == 1

    class _CharTok:
        def encode(self, text: str, add_special_tokens: bool = False):
            return [ord(c) % 64 for c in text]

    class _ConstLogitModel(nn.Module):
        def __init__(self, vocab_size: int = 64):
            super().__init__()
            self.vocab_size = vocab_size

        def forward(self, input_ids, use_cache=False):
            B, T = input_ids.shape
            # Uniform logits -> every token has logprob = -log(64)
            return SimpleNamespace(logits=torch.zeros(B, T, self.vocab_size))

    tok = _CharTok()
    model = _ConstLogitModel()
    sum_lp, norm_lp = eval_mc.score_completion(
        model, tok, "Q:", " ab", torch.device("cpu"), 64, None, nullcontext
    )
    # " ab" has 3 tokens -> sum_lp = -3 * log(64), stripped char len = len("ab") = 2 (NOT 3!)
    expected_sum = -3.0 * float(torch.log(torch.tensor(64.0)))
    assert sum_lp == pytest.approx(expected_sum, rel=1e-5)
    assert norm_lp == pytest.approx(expected_sum / 2.0, rel=1e-5)

    # ChatML mode and HF-style model without tok_emb / num_loops arg work cleanly in evaluate_task
    items = [eval_mc.MCItem(context="Question: 1+1?", choices=[" 2", " 33"], label=0)]
    res_raw = eval_mc.evaluate_task(
        model, tok, "arc_easy", items, torch.device("cpu"), 64, None, nullcontext, chatml=False
    )
    res_chatml = eval_mc.evaluate_task(
        model, tok, "arc_easy", items, torch.device("cpu"), 64, None, nullcontext, chatml=True
    )
    assert res_raw["n"] == 1 and res_chatml["n"] == 1

    args = eval_mc.parse_args(["--hf-model", "google/gemma-3-270m-it", "--chatml"])
    assert args.hf_model == "google/gemma-3-270m-it"
    assert args.chatml is True
