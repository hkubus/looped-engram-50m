"""CPU / AST tests for Track B CUDA pretraining optimizations + train_sft dynamic compile.

Covers:
  - B1: online fwd+dx CE is the default, env `TRITON_CE_ONLINE_FWD_DX=0` disables,
        E=1 routes through online when eligible, exact CPU fallback parity.
  - B2: run_g4.sh 100m_v4 on G4 (96 GiB) defaults to ckpt=powlu (env overrideable).
  - B3: triton_attn stride(-1) contiguous guards + Wave-2 CLI flags in train.py.
  - B4: DeltaLoop gate-bwd SM-aware grid cap.
  - B6: --kd-uniform-tail-bwd CLI plumbing into chunked_topk_kd_loss.
  - L4: train_sft --no-pack passes dynamic=True to torch.compile.
"""

from __future__ import annotations

import ast
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import fused_ops
import losses
import train
import train_kd
import train_sft
import triton_attn
import triton_ce

REPO_ROOT = Path(__file__).resolve().parent.parent


def _read(rel: str) -> str:
    return (REPO_ROOT / rel).read_text(encoding="utf-8")


def _fn_src(src: str, name: str) -> str:
    tree = ast.parse(src)
    lines = src.splitlines()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return textwrap.dedent("\n".join(lines[node.lineno - 1 : node.end_lineno]))
    raise AssertionError(f"function {name!r} not found")


def _exact_quad_ce(
    h: torch.Tensor,
    q: torch.Tensor,
    w: torch.Tensor,
    t: torch.Tensor,
    c_det: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    ignore_index: int = -100,
    z_loss_weight: float = 0.0,
) -> torch.Tensor:
    E, N, D = h.shape
    V = w.shape[0]
    w_f = w.float()
    w2 = w_f * w_f - (w_f * w_f).mean(dim=0, keepdim=True)
    valid = (t != ignore_index) & (t >= 0) & (t < V)
    denom = valid.sum().float().clamp(min=1.0)
    safe_t = torch.where(valid, t, torch.zeros_like(t))
    out = []
    for e in range(E):
        logits = h[e].float() @ w_f.t() + c_det.float() * (q[e].float() @ w2.t())
        if bias is not None:
            logits = logits + bias.float().unsqueeze(0)
        lse = torch.logsumexp(logits, dim=-1)
        tlogit = logits.gather(-1, safe_t.unsqueeze(1)).squeeze(1)
        tok = torch.where(
            valid, lse - tlogit + float(z_loss_weight) * (lse * lse), torch.zeros_like(lse)
        )
        out.append(tok.sum() / denom)
    return torch.stack(out)


# ===========================================================================
# B1 - online fwd+dx CE default + E=1 route
# ===========================================================================


def test_b1_resolve_online_default_and_env_override(monkeypatch):
    monkeypatch.delenv("TRITON_CE_ONLINE_FWD_DX", raising=False)
    assert triton_ce._resolve_online_fwd_dx(None) is True
    assert triton_ce._resolve_online_fwd_dx(True) is True
    assert triton_ce._resolve_online_fwd_dx(False) is False
    monkeypatch.setenv("TRITON_CE_ONLINE_FWD_DX", "0")
    assert triton_ce._resolve_online_fwd_dx(None) is False
    assert triton_ce._resolve_online_fwd_dx(True) is False
    monkeypatch.setenv("TRITON_CE_ONLINE_FWD_DX", "1")
    assert triton_ce._resolve_online_fwd_dx(None) is True
    assert triton_ce._resolve_online_fwd_dx(False) is True


def test_b1_multi_default_dispatches_online_and_env0_disables(monkeypatch):
    torch.manual_seed(11)
    E, N, V, D = 2, 13, 41, 16
    h = torch.randn(E, N, D) * 0.3
    q = torch.randn(E, N, D) * 0.2
    w = torch.randn(V, D) * 0.2
    t = torch.randint(0, V, (N,))
    c = torch.tensor(0.05)

    calls: list[str] = []
    orig_online = triton_ce._triton_multi_quad_rbf_ce_online_fwd_op
    orig_fwd = triton_ce._triton_multi_quad_rbf_ce_fwd_op

    def spy_online(*args, **kwargs):
        calls.append("online")
        return orig_online(*args, **kwargs)

    def spy_fwd(*args, **kwargs):
        calls.append("fwd")
        return orig_fwd(*args, **kwargs)

    monkeypatch.setattr(triton_ce, "_triton_multi_quad_rbf_ce_online_fwd_op", spy_online)
    monkeypatch.setattr(triton_ce, "_triton_multi_quad_rbf_ce_fwd_op", spy_fwd)
    monkeypatch.delenv("TRITON_CE_ONLINE_FWD_DX", raising=False)
    triton_ce.triton_quad_rbf_multi_cross_entropy(h, q, w, t, c_det=c)
    assert calls == ["online"]

    calls.clear()
    monkeypatch.setenv("TRITON_CE_ONLINE_FWD_DX", "0")
    triton_ce.triton_quad_rbf_multi_cross_entropy(h, q, w, t, c_det=c)
    assert calls == ["fwd"], "TRITON_CE_ONLINE_FWD_DX=0 must disable online CE"


@pytest.mark.parametrize("E", [1, 3])
@pytest.mark.parametrize("use_bias", [False, True])
def test_b1_online_default_autograd_parity_non_divisible(E, use_bias, monkeypatch):
    monkeypatch.delenv("TRITON_CE_ONLINE_FWD_DX", raising=False)
    torch.manual_seed(101 + E * 7 + int(use_bias))
    N, V, D = 25, 113, 24  # non-divisible N, V, D
    h0 = torch.randn(E, N, D, dtype=torch.float32) * 0.4
    q0 = torch.randn(E, N, D, dtype=torch.float32) * 0.3
    w0 = torch.randn(V, D, dtype=torch.float32) * 0.25
    c0 = torch.tensor(0.07, dtype=torch.float32)
    b0 = torch.randn(V, dtype=torch.float32) * 0.1 if use_bias else None
    t = torch.randint(0, V, (N,))
    t[0] = -100
    t[-1] = -100
    z_w = 0.02
    exit_w = torch.linspace(0.2, 0.8, E)

    h_r, q_r, w_r, c_r = [x.clone().requires_grad_(True) for x in (h0, q0, w0, c0)]
    b_r = b0.clone().requires_grad_(True) if b0 is not None else None
    loss_r = _exact_quad_ce(h_r, q_r, w_r, t, c_r, bias=b_r, z_loss_weight=z_w)
    (loss_r * exit_w).sum().backward()

    h_o, q_o, w_o, c_o = [x.clone().requires_grad_(True) for x in (h0, q0, w0, c0)]
    b_o = b0.clone().requires_grad_(True) if b0 is not None else None
    loss_o = triton_ce.triton_quad_rbf_multi_cross_entropy(
        h_o, q_o, w_o, t, c_det=c_o, bias=b_o, z_loss_weight=z_w
    )
    (loss_o * exit_w).sum().backward()

    torch.testing.assert_close(loss_o, loss_r, rtol=1e-4, atol=1e-5)
    for name, got, ref in (
        ("dH", h_o.grad, h_r.grad),
        ("dQ", q_o.grad, q_r.grad),
        ("dW", w_o.grad, w_r.grad),
        ("dC", c_o.grad, c_r.grad),
    ):
        rel = float((got - ref).norm() / ref.norm().clamp(min=1e-12))
        assert rel < 1e-3, f"{name} rel diff {rel:.3e} >= 1e-3"
    if b_o is not None and b_r is not None:
        rel_b = float((b_o.grad - b_r.grad).norm() / b_r.grad.norm().clamp(min=1e-12))
        assert rel_b < 1e-3, f"dB rel diff {rel_b:.3e} >= 1e-3"


def test_b1_e1_routes_online_when_eligible_and_cpu_stays_exact(monkeypatch):
    torch.manual_seed(7)
    N, V, D = 17, 53, 20
    h = torch.randn(N, D) * 0.3
    q = torch.randn(N, D) * 0.2
    w = torch.randn(V, D) * 0.2
    t = torch.randint(0, V, (N,))
    c = torch.tensor(0.05)
    b = torch.randn(V) * 0.1

    # CPU eligibility guard is False -> single-exit exact path, no multi call.
    seen: list[tuple] = []
    orig_multi = triton_ce.triton_quad_rbf_multi_cross_entropy

    def spy_multi(*args, **kwargs):
        seen.append((args, kwargs))
        return orig_multi(*args, **kwargs)

    monkeypatch.setattr(triton_ce, "triton_quad_rbf_multi_cross_entropy", spy_multi)
    monkeypatch.delenv("TRITON_CE_ONLINE_FWD_DX", raising=False)
    monkeypatch.setattr(triton_ce, "has_triton_ce", lambda: False)
    out_cpu = triton_ce.triton_quad_rbf_cross_entropy(h, q, w, t, c_det=c, bias=b)
    assert seen == []
    ref = triton_ce.triton_quad_rbf_multi_cross_entropy(
        h.unsqueeze(0), q.unsqueeze(0), w, t, c_det=c, bias=b, online_fwd_dx=True
    )[0]
    torch.testing.assert_close(out_cpu, ref, rtol=1e-5, atol=1e-5)

    # Simulated eligible CUDA: E=1 route must call multi with online_fwd_dx=True.
    seen.clear()
    monkeypatch.setattr(triton_ce, "_online_fwd_dx_cuda_eligible", lambda *a, **k: True)
    monkeypatch.setattr(
        triton_ce,
        "triton_quad_rbf_multi_cross_entropy",
        lambda *a, **k: (seen.append((a, k)) or torch.zeros(1)),
    )
    out_route = triton_ce.triton_quad_rbf_cross_entropy(
        h, q, w, t, c_det=c, bias=b, z_loss_weight=0.01, ignore_index=-100, fp8_ce=False
    )
    assert float(out_route) == 0.0
    assert len(seen) == 1
    args, kwargs = seen[0]
    assert args[0].shape == (1, N, D)
    assert args[1].shape == (1, N, D)
    assert kwargs["online_fwd_dx"] is True
    assert kwargs["fp8_ce"] is False
    assert kwargs["z_loss_weight"] == 0.01

    # Env override disables the E=1 route even when otherwise eligible.
    seen.clear()
    monkeypatch.setenv("TRITON_CE_ONLINE_FWD_DX", "0")
    monkeypatch.setattr(
        triton_ce,
        "_triton_quad_rbf_ce_fwd_op",
        lambda *a, **k: (torch.zeros(()), None, None, None),
    )
    triton_ce.triton_quad_rbf_cross_entropy(h, q, w, t, c_det=c, bias=b)
    assert seen == []


def test_b1_e1_online_parity_compiled_and_eager(monkeypatch):
    monkeypatch.delenv("TRITON_CE_ONLINE_FWD_DX", raising=False)
    torch.manual_seed(13)
    E, N, V, D = 1, 19, 67, 20
    h0 = torch.randn(E, N, D) * 0.3
    q0 = torch.randn(E, N, D) * 0.3
    w = torch.randn(V, D) * 0.2
    b = torch.randn(V) * 0.1
    t = torch.randint(0, V, (N,))
    t[3] = -100
    c = torch.tensor(0.06)

    def fn(hh, qq, cc):
        out = triton_ce.triton_quad_rbf_multi_cross_entropy(
            hh, qq, w, t, c_det=cc, bias=b, z_loss_weight=0.02
        )
        return out.sum()

    cf = torch.compile(fn, backend="aot_eager")
    h_c, q_c, c_c = h0.clone().requires_grad_(True), q0.clone().requires_grad_(True), c.clone().requires_grad_(True)
    out_c = cf(h_c, q_c, c_c)
    out_c.backward()
    h_e, q_e, c_e = h0.clone().requires_grad_(True), q0.clone().requires_grad_(True), c.clone().requires_grad_(True)
    out_e = fn(h_e, q_e, c_e)
    out_e.backward()

    torch.testing.assert_close(out_c, out_e, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(h_c.grad, h_e.grad, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(q_c.grad, q_e.grad, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(c_c.grad, c_e.grad, rtol=1e-5, atol=1e-6)

    # Also compare to an exact independent reference.
    h_r, q_r, c_r = h0.clone().requires_grad_(True), q0.clone().requires_grad_(True), c.clone().requires_grad_(True)
    w_r = w.clone().requires_grad_(True)
    ref = _exact_quad_ce(h_r, q_r, w_r, t, c_r, bias=b, z_loss_weight=0.02).sum()
    ref.backward()
    rel = float((h_e.grad - h_r.grad).norm() / h_r.grad.norm())
    assert rel < 1e-3


# ===========================================================================
# B2 - run_g4.sh 100m_v4 G4 ckpt=powlu
# ===========================================================================


def _extract_100m_preset_block() -> str:
    src = _read("run_g4.sh")
    lines = src.splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.startswith('if [[ "$IS_100M_VARIANT" -eq 1 ]]; then'))
    end = next(i for i in range(start + 1, len(lines)) if lines[i].startswith('elif [[ "$IS_RTX5090" -eq 1 ]]; then'))
    return "\n".join(lines[start + 1 : end])


def test_b2_run_g4_100m_v4_g4_defaults_powlu_and_overrides():
    block = _extract_100m_preset_block()
    src = _read("run_g4.sh")
    assert "looped_engram_100m_v4" in block
    assert 'PRETRAIN_CKPT_MODE="${PRETRAIN_CKPT_MODE:-${CKPT_MODE:-powlu}}"' in block
    # env override still wins on the same line via PRETRAIN_CKPT_MODE/CKPT_MODE
    assert "PRETRAIN_CKPT_MODE:-" in src

    import subprocess

    proc = subprocess.run(["bash", "-n", str(REPO_ROOT / "run_g4.sh")], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr

    def run_preset(variant: str, is_g4: int, extra_env: str = "") -> str:
        prelude = (
            f"VARIANT={variant}; IS_100M_VARIANT=1; IS_G4_96GB={is_g4}; IS_RTX5090=0; "
            "PRETRAIN_BS=''; PRETRAIN_GA=''; PRETRAIN_CKPT_MODE=''; CKPT_MODE=''; "
            f"ENGRAM_SPARSE_ADAMW=''; {extra_env}\n"
        )
        script = prelude + block + '\necho "$PRETRAIN_CKPT_MODE"\n'
        out = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=True)
        return out.stdout.strip()

    assert run_preset("looped_engram_100m_v4", 1) == "powlu"
    assert run_preset("looped_engram_100m_v4", 1, "PRETRAIN_CKPT_MODE=none") == "none"
    assert run_preset("looped_engram_100m_v4", 1, "CKPT_MODE=mlp") == "mlp"
    assert run_preset("looped_engram_100m_v4", 0) == "mlp"
    assert run_preset("looped_engram_100m_v2b", 1) == "mlp"


# ===========================================================================
# B3 - triton_attn stride guards + Wave-2 opt-in flags
# ===========================================================================


def test_b3_triton_attn_guards_noncontiguous_bhtd_copies():
    attn_src = _read("triton_attn.py")
    for fname in ("_triton_gqa_gated_attn_fwd_op", "_triton_gqa_gated_attn_bwd_op"):
        body = _fn_src(attn_src, fname)
        for v in ("q", "k", "v"):
            assert f"if {v}.stride(-1) != 1:" in body, f"{fname}: missing stride(-1) guard for {v}"
        assert "q_c = q.contiguous()" not in body
        assert "k_c = k.contiguous()" not in body
        assert "v_c = v.contiguous()" not in body
    # lse guard lives in backward too
    assert "if lse.stride(-1) != 1:" in _fn_src(attn_src, "_triton_gqa_gated_attn_bwd_op")
    # Kernels address outer dims via explicit strides and only assume last-dim unit stride.
    qk_strides = ("stride_qb", "stride_qh", "stride_qt", "stride_kb", "stride_kh", "stride_kt")
    for kname in (
        "_gqa_gated_attn_fwd_kernel",
        "_gqa_gated_attn_bwd_dkdv_kernel",
        "_gqa_gated_attn_bwd_dq_kernel",
    ):
        ksrc = _fn_src(attn_src, kname)
        for stride_name in qk_strides:
            assert stride_name in ksrc, f"{kname} missing {stride_name}"
        assert "d_offs[None, :]" in ksrc
    pre_src = _fn_src(attn_src, "_gqa_gated_attn_bwd_preprocess_kernel")
    for stride_name in ("stride_dyb", "stride_dyh", "stride_dyt", "stride_yb", "stride_yh", "stride_yt"):
        assert stride_name in pre_src, f"preprocess kernel missing {stride_name}"
    assert "d_offs[None, :]" in pre_src


def test_b3_wave2_flags_exposed_with_safe_defaults():
    import config as config_mod

    cfg = config_mod.looped_engram_100m_v4()
    assert cfg.use_triton_attn is False
    assert cfg.use_triton_powlu_gemm is False
    assert cfg.use_fused_conformal_g2 is False

    a0 = train.parse_args([])
    assert a0.use_triton_attn is False
    assert a0.use_triton_powlu_gemm is False
    assert a0.use_fused_conformal_g2 is False
    assert a0.sdpa_backend == "auto"

    a1 = train.parse_args(
        [
            "--use-triton-attn",
            "--use-triton-powlu-gemm",
            "--use-fused-conformal-g2",
            "--sdpa-backend",
            "triton",
        ]
    )
    assert a1.use_triton_attn is True
    assert a1.use_triton_powlu_gemm is True
    assert a1.use_fused_conformal_g2 is True
    assert a1.sdpa_backend == "triton"

    src = _read("train.py")
    assert '"triton"' in src
    assert '"use_triton_attn": use_triton_attn' in src
    assert '"use_triton_powlu_gemm": use_triton_powlu_gemm' in src
    assert '"use_fused_conformal_g2": use_fused_conformal_g2' in src


# ===========================================================================
# B4 - DeltaLoop gate-bwd SM-aware grid cap
# ===========================================================================


def test_b4_deltaloop_gate_bwd_grid_scales_with_sm_count(monkeypatch):
    src = _read("fused_ops.py")
    assert "min(num_n_blocks, 64)" not in src
    op_body = _fn_src(src, "_deltaloop_channel_gate_bwd_op")
    assert "_deltaloop_gate_bwd_prog_count(" in op_body

    dev = torch.device("cuda", 0)
    for sm, nblocks, expect in (
        (132, 1000, 264),  # G4-like
        (188, 1000, 376),  # H100-like
        (76, 1000, 152),   # L4-like
        (132, 50, 50),     # capped by num_n_blocks
        (1, 1000, 128),    # floor of 128 CTAs
    ):
        monkeypatch.setattr(
            fused_ops.torch.cuda,
            "get_device_properties",
            lambda _dev, _sm=sm: SimpleNamespace(multi_processor_count=_sm),
        )
        assert fused_ops._deltaloop_gate_bwd_prog_count(nblocks, dev) == expect

    def _raise(_dev):
        raise RuntimeError("no device")

    monkeypatch.setattr(fused_ops.torch.cuda, "get_device_properties", _raise)
    assert fused_ops._deltaloop_gate_bwd_prog_count(1000, dev) == 128
    assert fused_ops._deltaloop_gate_bwd_prog_count(37, dev) == 37


# ===========================================================================
# B6 - KD uniform_tail_bwd CLI plumbing
# ===========================================================================


def test_b6_kd_uniform_tail_bwd_cli_default_and_opt_in():
    a0 = train_kd.parse_args([])
    assert a0.kd_uniform_tail_bwd is False
    a1 = train_kd.parse_args(["--kd-uniform-tail-bwd"])
    assert a1.kd_uniform_tail_bwd is True
    a2 = train_kd.parse_args(["--no-kd-uniform-tail-bwd"])
    assert a2.kd_uniform_tail_bwd is False

    src = _read("train_kd.py")
    tree = ast.parse(src)
    call_count = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
            if name in ("chunked_topk_kd_loss", "chunked_topk_kd_loss_multi"):
                call_count += 1
                kw = {k.arg for k in node.keywords}
                assert "uniform_tail_bwd" in kw, f"{name} call missing uniform_tail_bwd"
    assert call_count >= 3

    import inspect

    sig = inspect.signature(losses.chunked_topk_kd_loss)
    assert sig.parameters["uniform_tail_bwd"].default is False
    sig_multi = inspect.signature(losses.chunked_topk_kd_loss_multi)
    assert sig_multi.parameters["uniform_tail_bwd"].default is False


def test_b6_chunked_topk_kd_loss_multi_uniform_tail_parity():
    torch.manual_seed(21)
    E, N, V, D, K = 2, 17, 53, 16, 8
    x = torch.randn(E, N, D) * 0.3
    w = torch.randn(V, D) * 0.2
    logits_t = torch.randn(N, V)
    t_top = torch.topk(logits_t, K, dim=-1).indices
    t_logits = logits_t.gather(-1, t_top)
    t_logz = torch.logsumexp(logits_t, dim=-1)
    targets = torch.randint(0, V, (N,))
    targets[0] = -100
    q = torch.randn(E, N, D) * 0.2
    c = torch.tensor(0.05)

    tot_m, kl_m, ce_m = losses.chunked_topk_kd_loss_multi(
        x,
        w,
        t_top,
        t_logits,
        targets=targets,
        temperature=1.0,
        alpha=0.7,
        backend="chunked",
        tail_bucket=True,
        teacher_logZ=t_logz,
        quad_embs=q,
        c_det=c,
        uniform_tail_bwd=True,
    )
    singles = [
        losses.chunked_topk_kd_loss(
            x[e],
            w,
            t_top,
            t_logits,
            targets=targets,
            temperature=1.0,
            alpha=0.7,
            backend="chunked",
            tail_bucket=True,
            teacher_logZ=t_logz,
            quad_emb=q[e],
            c_det=c,
            uniform_tail_bwd=True,
        )
        for e in range(E)
    ]
    for got, idx in ((tot_m, 0), (kl_m, 1), (ce_m, 2)):
        ref = torch.stack([s[idx] for s in singles])
        torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-5)


# ===========================================================================
# L4 - train_sft --no-pack dynamic torch.compile
# ===========================================================================


def test_l4_train_sft_no_pack_passes_dynamic_true_to_compile(monkeypatch):
    captured: list[dict] = []

    def fake_compile(model, **kwargs):
        captured.append(kwargs)
        return ("compiled", model)

    monkeypatch.setattr(train_sft.torch, "compile", fake_compile)
    model = object()

    res = train_sft._compile_sft_model(
        model, SimpleNamespace(pack=False, compile_mode="default")
    )
    assert res[0] == "compiled"
    assert captured[-1]["mode"] == "default"
    assert captured[-1]["dynamic"] is True

    # max-autotune-no-cudagraphs does not use cudagraphs and also accepts dynamic=True.
    train_sft._compile_sft_model(
        model, SimpleNamespace(pack=False, compile_mode="max-autotune-no-cudagraphs")
    )
    assert captured[-1]["dynamic"] is True

    # CUDAGraph-backed modes warn and downgrade to non-cudagraph dynamic=True.
    with pytest.warns(UserWarning, match="dynamic"):
        train_sft._compile_sft_model(
            model, SimpleNamespace(pack=False, compile_mode="reduce-overhead")
        )
    assert captured[-1]["mode"] == "default"
    assert captured[-1]["dynamic"] is True

    # --pack keeps static shape compilation (seq_len is fixed).
    train_sft._compile_sft_model(model, SimpleNamespace(pack=True, compile_mode="default"))
    assert captured[-1]["dynamic"] is None

    src = _read("train_sft.py")
    assert "model = _compile_sft_model(model, args)" in src
    body = _fn_src(src, "_resolve_sft_compile_config")
    assert "dynamic = True" in body
    assert "not pack" in body
