"""Branch 3 (feat/kopt-train-optim-io) regression, parity, and mutant tests.

Covers every fix landed in this branch:
  optim.py      -- batched SAMuon-lite / MuonGS (no more silent batched_ns disable),
                   compiled PE6 entry point, NS5 stack-buffer reuse, zero-pad small
                   matrices into buckets, HPGM 64x64 Gram shortcut, qkv_proj +
                   legacy qkv_gate_proj slicing, found_inf exact no-op.
  train.py      -- CG runner dtype key + R-switch clear(), log readout after
                   _optimizer_step(), t_log reset after eval/ckpt, event-scoped async
                   ckpt snapshot, ckpt=powlu selective remat, device-side NaN-clean
                   consolidation.
  train_grpo.py -- found_inf wiring without per-step .item() syncs.
  train_kd.py   -- Quad-RBF self-distill / margin-rank pass-through (P0), min_exit_r
                   signature-guarded pass, device-side token counters (no per-step
                   .item()), compact_stride2 ingest expansion, fp8 auto recipe +
                   load-order + fp8_ce meta.
  train_sft.py  -- fp8 auto recipe + load-order + fp8_ce meta.
  logit_shards.py -- zstd content checksums, legacy/name-mismatch resume warnings.
  extract_teacher_logits.py -- skip zero logZ at T=1.0.
  bench_g4_turbo.py -- loop/powlu recompute FLOPs, ValueError on unknown DS/ckpt,
                   fixed row labels + new B=32/maxauto/cudnn rows.
  bench_extract.py -- serialize+compress inside the timer, real-path warmup.
  run_g4.sh     -- PRETRAIN_CKPT_MODE fix, G4 B=32/GA=2/sparse-adamw/maxauto preset,
                   pinned torchao, fp8 recipe pass-through.

CPU-only: CUDA-only paths are guarded with skipif and/or verified via source checks.
"""

from __future__ import annotations

import ast
import inspect
import math
import subprocess
import sys
import warnings
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import logit_shards as ls  # noqa: E402
from config import ModelConfig, get_preset_config  # noqa: E402
from losses import (  # noqa: E402
    chunked_linear_cross_entropy,
    chunked_quad_rbf_cross_entropy,
    quad_rbf_weight_h2,
)
from model import build_model  # noqa: E402
from optim import (  # noqa: E402
    MuonAdamW,
    build_optimizer,
    hybrid_polar_gradm_step_param,
    muon_gs_project,
    muon_gs_project_batched,
    samuon_lite_boost,
    samuon_lite_boost_batched,
    zeropower_via_newtonschulz5,
    zeropower_via_newtonschulz5_batched,
    zeropower_via_polar_express6,
    zeropower_via_polar_express6_gram,
)
from train import (  # noqa: E402
    StaticStepCUDAGraphRunner,
    _enable_powlu_selective_remat,
    _snapshot_payload_to_cpu,
)
from train_kd import _expand_compact_stride2, _extract_student_topk_logprobs  # noqa: E402


def _src(name: str) -> str:
    return (REPO / name).read_text(encoding="utf-8")


def _tiny_cfg(**over):
    base = dict(
        variant="looped_engram_50m",
        vocab_size=256,
        d_emb=16,
        dim=64,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        max_seq_len=64,
        is_looped=True,
        n_layers=3,
        n_prelude_layers=1,
        n_core_layers=2,
        n_coda_layers=1,
        default_num_loops=4,
        max_loops=8,
        use_engram=True,
        engram_version=4,
        engram_d_head=8,
        engram_2gram_primes=(31, 37),
        engram_3gram_primes=(41, 43),
        engram_dropout=0.0,
        engram_conv_kernel=4,
        engram_in_core=True,
        engram_core_layer_idx=1,
        use_quad_rbf_head=True,
        use_gated_attn=True,
        use_value_residual=True,
        eot_token_id=3,
        use_fused_ops=False,
        ce_chunk_size=32,
    )
    base.update(over)
    return ModelConfig(**base)


# ---------------------------------------------------------------------------
# optim.py: batched NS stays batched under SAMuon / MuonGS / PE6
# ---------------------------------------------------------------------------


def _muon_step_once(shapes, *, batched, seed=1234, gs=False, pe6=False, gamma=1.0):
    torch.manual_seed(seed)
    params = [nn.Parameter(torch.randn(*s) * 0.02) for s in shapes]
    torch.manual_seed(seed + 1)
    for p in params:
        p.grad = torch.randn_like(p) * 0.01
    groups = [
        dict(
            params=params,
            use_muon=True,
            lr=1e-3,
            momentum=0.95,
            nesterov=True,
            ns_steps=5,
            weight_decay=0.01,
            use_muon_gs=gs,
            use_pe6=pe6,
            samuon_gamma=gamma,
        )
    ]
    opt = MuonAdamW(
        groups, lr=1e-3, muon_lr=1e-3, batched_ns=batched, slice_fused_projections=False
    )
    before = [p.detach().clone() for p in params]
    opt.step()
    return [p.detach().clone() for p in params], before, opt


_SHAPES = [(64, 48), (48, 64), (32, 32), (16, 16), (9, 24), (9, 24), (24, 9)]


def _max_diff(a, b):
    return max((x - y).abs().max().item() for x, y in zip(a, b))


def test_batched_ns_matches_per_matrix_plain():
    a, _, _ = _muon_step_once(_SHAPES, batched=True)
    b, _, _ = _muon_step_once(_SHAPES, batched=False)
    assert _max_diff(a, b) < 1e-6


def test_batched_samuon_no_longer_disables_batching():
    """batched_ns must stay ON with samuon_gamma > 1 and match per-matrix < 1e-6."""
    a, _, opt_a = _muon_step_once(_SHAPES, batched=True, gamma=2.5)
    b, _, _ = _muon_step_once(_SHAPES, batched=False, gamma=2.5)
    assert _max_diff(a, b) < 1e-6
    # The batched path must actually have been used (stack buffers populated).
    assert len(opt_a._ns_stack_bufs) > 0
    # Mutant separation: gamma=1 (boost disabled) must differ substantially.
    c, _, _ = _muon_step_once(_SHAPES, batched=True, gamma=1.0)
    assert _max_diff(a, c) > 1e-3


def test_batched_muon_gs_no_longer_disables_batching():
    a, _, opt_a = _muon_step_once(_SHAPES, batched=True, gs=True)
    b, _, _ = _muon_step_once(_SHAPES, batched=False, gs=True)
    assert _max_diff(a, b) < 1e-6
    assert len(opt_a._ns_stack_bufs) > 0
    # GS invariant on the batched helper: <O_gs, W>_F == 0 per matrix.
    torch.manual_seed(7)
    O = torch.randn(4, 16, 24)
    W = torch.randn(4, 16, 24)
    Og = muon_gs_project_batched(O, W)
    dots = (Og.float() * W.float()).flatten(1).sum(dim=1)
    assert dots.abs().max().item() < 1e-4
    # Batched helper matches the 2D reference per matrix.
    for i in range(4):
        ref = muon_gs_project(O[i], W[i])
        assert (Og[i] - ref).abs().max().item() < 1e-5


def test_batched_samuon_helper_matches_2d_reference():
    torch.manual_seed(11)
    O = torch.randn(5, 12, 20)
    U = torch.randn(5, 12, 20)
    out = samuon_lite_boost_batched(O, U, gamma=2.5)
    for i in range(5):
        ref = samuon_lite_boost(O[i], U[i], gamma=2.5)
        assert (out[i] - ref).abs().max().item() < 1e-5


def test_batched_samuon_gs_pe6_combined():
    a, _, _ = _muon_step_once(_SHAPES, batched=True, gamma=2.5, gs=True, pe6=True)
    b, _, _ = _muon_step_once(_SHAPES, batched=False, gamma=2.5, gs=True, pe6=True)
    assert _max_diff(a, b) < 1e-6


def test_pe6_routes_through_compiled_entrypoint():
    """--muon-pe6 must go through self._pe6_batched_fn (the torch.compile slot)."""
    torch.manual_seed(3)
    params = [nn.Parameter(torch.randn(32, 32) * 0.02) for _ in range(4)]
    for p in params:
        p.grad = torch.randn_like(p) * 0.01
    opt = MuonAdamW(
        [dict(params=params, use_muon=True, lr=1e-3, momentum=0.95, nesterov=True,
              ns_steps=5, weight_decay=0.0, use_pe6=True)],
        lr=1e-3, muon_lr=1e-3, batched_ns=True, slice_fused_projections=False,
    )
    assert hasattr(opt, "_pe6_batched_fn")
    calls = []
    orig = opt._pe6_batched_fn

    def spy(stacked, *a, **k):
        calls.append(tuple(stacked.shape))
        return orig(stacked, *a, **k)

    opt._pe6_batched_fn = spy
    opt.step()
    assert calls, "PE6 batched path did not route through _pe6_batched_fn"


def test_ns_stack_buffer_reuse_across_steps():
    torch.manual_seed(5)
    params = [nn.Parameter(torch.randn(32, 32) * 0.02) for _ in range(4)]
    opt = MuonAdamW(
        [dict(params=params, use_muon=True, lr=1e-3, momentum=0.95, nesterov=True,
              ns_steps=5, weight_decay=0.0)],
        lr=1e-3, muon_lr=1e-3, batched_ns=True, slice_fused_projections=False,
    )
    for p in params:
        p.grad = torch.randn_like(p) * 0.01
    opt.step()
    ids_first = {k: id(v) for k, v in opt._ns_stack_bufs.items()}
    assert ids_first, "no stack buffers allocated"
    for p in params:
        p.grad = torch.randn_like(p) * 0.01
    opt.step()
    ids_second = {k: id(v) for k, v in opt._ns_stack_bufs.items()}
    assert ids_first == ids_second, "stack buffers were reallocated between steps"


def test_zero_pad_small_matrix_into_bucket():
    """(9, N) attention-gate-style matrices join a larger bucket via zero-padding."""
    # (24, 192) matrices form a (m=24, n=192) bucket; the (9, 192) matrices have the
    # same large dim and must zero-pad UP into that bucket (smallest fitting m >= 9).
    shapes = [(24, 192), (24, 192), (9, 192), (9, 192)]
    a, _, opt_a = _muon_step_once(shapes, batched=True)
    b, _, _ = _muon_step_once(shapes, batched=False)
    assert _max_diff(a, b) < 1e-6
    keys = list(opt_a._ns_stack_bufs.keys())
    # buf key = (n_items, m_bucket, n_large, dtype, device)
    assert any(k[0] == 4 and k[1] == 24 and k[2] == 192 for k in keys), f"bucket keys: {keys}"
    # With no fitting bucket, a small matrix pads to the next 16-multiple on its own.
    shapes2 = [(9, 24), (9, 24)]
    _, _, opt_b = _muon_step_once(shapes2, batched=True)
    keys2 = list(opt_b._ns_stack_bufs.keys())
    assert any(k[1] == 16 and k[2] == 24 for k in keys2), f"bucket keys: {keys2}"
    # Zero-pad rows are an exact fixed point of the iteration.
    torch.manual_seed(9)
    X = torch.randn(9, 24)
    padded = torch.zeros(16, 24)
    padded[:9] = X
    out_p = zeropower_via_newtonschulz5_batched(padded.unsqueeze(0)).squeeze(0)
    assert out_p[9:].abs().max().item() == 0.0
    ref = zeropower_via_newtonschulz5(X)
    assert (out_p[:9] - ref).abs().max().item() < 1e-5


def test_hpgm_gram_shortcut_parity_and_mutant():
    """Gram-polynomial PE6 matches the direct iteration < 1e-5 on tall matrices."""
    for shape in [(4096, 64), (512, 64), (248, 64), (129, 64)]:
        torch.manual_seed(0)
        G = torch.randn(*shape) * 0.05
        diff = (zeropower_via_polar_express6_gram(G) - zeropower_via_polar_express6(G)).abs().max().item()
        assert diff < 1e-5, f"{shape}: gram shortcut diff {diff}"
    # Near-square / wide matrices fall back to the direct iteration exactly.
    for shape in [(65, 64), (64, 64), (32, 64)]:
        torch.manual_seed(0)
        G = torch.randn(*shape) * 0.05
        diff = (zeropower_via_polar_express6_gram(G) - zeropower_via_polar_express6(G)).abs().max().item()
        assert diff == 0.0, f"{shape}: expected exact fallback, got {diff}"
    # Mutant: a 1% scale error on the accumulated Q must be caught by the gate.
    torch.manual_seed(0)
    G = torch.randn(4096, 64) * 0.05
    good = zeropower_via_polar_express6_gram(G)
    bad = good * 1.01
    ref = zeropower_via_polar_express6(G)
    assert (bad - ref).abs().max().item() > 100 * (good - ref).abs().max().item()


def test_hybrid_polar_gradm_uses_gram_shortcut():
    """HPGM step on a tall param matches a direct-PE6 reference update < 1e-5."""
    torch.manual_seed(21)
    p = nn.Parameter(torch.randn(512, 64) * 0.02)
    p.grad = torch.randn_like(p) * 0.01

    # Reference: replicate hybrid_polar_gradm_step_param with the DIRECT PE6 call.
    state_ref = {}
    p_ref = p.detach().clone().requires_grad_(True)
    p_ref.grad = p.grad.clone()
    import optim as optim_mod

    orig_gram = optim_mod.zeropower_via_polar_express6_gram
    try:
        optim_mod.zeropower_via_polar_express6_gram = (
            lambda G, init_div=1.02: zeropower_via_polar_express6(G, init_div=init_div)
        )
        hybrid_polar_gradm_step_param(p_ref, state_ref, lr=1e-3, momentum=0.95, center=True)
    finally:
        optim_mod.zeropower_via_polar_express6_gram = orig_gram

    state_new = {}
    p_new = p.detach().clone().requires_grad_(True)
    p_new.grad = p.grad.clone()
    hybrid_polar_gradm_step_param(p_new, state_new, lr=1e-3, momentum=0.95, center=True)

    diff = (p_new.detach() - p_ref.detach()).abs().max().item()
    assert diff < 1e-5, f"HPGM gram shortcut vs direct reference diff {diff}"


def test_qkv_proj_and_legacy_qkv_gate_proj_slices():
    """build_optimizer slices both the Branch-2 qkv_proj (3-way) and legacy
    qkv_gate_proj (4-way) fused projections."""

    class LegacyAttn(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_dim, self.kv_dim, self.n_heads = 32, 8, 4
            self.qkv_gate_proj = nn.Linear(64, 32 + 8 + 8 + 4, bias=False)

    class NewAttn(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_dim, self.kv_dim, self.n_heads = 32, 8, 4
            self.qkv_proj = nn.Linear(64, 32 + 8 + 8, bias=False)
            self.attn_gate_proj = nn.Linear(64, 4, bias=False)

    class Toy(nn.Module):
        def __init__(self, attn_cls):
            super().__init__()
            self.attn = attn_cls()

    for attn_cls, expected in (
        (LegacyAttn, (32, 8, 8, 4)),
        (NewAttn, (32, 8, 8)),
    ):
        torch.manual_seed(0)
        model = Toy(attn_cls)
        opt = build_optimizer(model, optimizer_name="muon", lr=1e-3, muon_lr=1e-3)
        muon_groups = [g for g in opt.param_groups if g.get("use_muon")]
        assert muon_groups, "no muon group built"
        g = muon_groups[0]
        splits = g.get("param_splits", {})
        assert len(splits) == 1, f"{attn_cls.__name__}: splits {splits}"
        assert tuple(next(iter(splits.values()))) == expected
        # The fused weight must be in the muon group and step cleanly.
        for p in model.parameters():
            p.grad = torch.randn_like(p) * 0.01
        opt.step()


def test_found_inf_exact_noop_with_nan_grads():
    """MuonAdamW.step(found_inf=1) is a bit-exact no-op even with NaN grads."""
    torch.manual_seed(31)
    params = [nn.Parameter(torch.randn(32, 32) * 0.02) for _ in range(3)]
    opt = MuonAdamW(
        [dict(params=params, use_muon=True, lr=1e-3, momentum=0.95, nesterov=True,
              ns_steps=5, weight_decay=0.1)],
        lr=1e-3, muon_lr=1e-3, batched_ns=True, slice_fused_projections=False,
    )
    for p in params:
        p.grad = torch.randn_like(p)
    opt.step()  # populate momentum
    before = [p.detach().clone() for p in params]
    mom_before = [opt.state[p]["momentum_buffer"].clone() for p in params]
    for p in params:
        p.grad = torch.full_like(p, float("nan"))
    found_inf = torch.ones((), dtype=torch.float32)
    opt.step(found_inf=found_inf)
    for p, b, m in zip(params, before, mom_before):
        assert torch.equal(p.detach(), b), "param moved on a found_inf skip"
        assert torch.equal(opt.state[p]["momentum_buffer"], m), "momentum moved on skip"
    # found_inf=0 steps normally.
    for p in params:
        p.grad = torch.randn_like(p) * 0.01
    opt.step(found_inf=torch.zeros((), dtype=torch.float32))
    assert any(not torch.equal(p.detach(), b) for p, b in zip(params, before))


# ---------------------------------------------------------------------------
# train.py: CG runner key/clear, snapshot event, powlu remat, loop hygiene
# ---------------------------------------------------------------------------


def test_cg_runner_clear_releases_everything():
    runner = StaticStepCUDAGraphRunner(
        model=nn.Linear(4, 4),
        is_looped=False,
        deep_supervision="full",
        device=torch.device("cpu"),
        autocast_ctx=nullcontext,
    )
    runner._graphs["k"] = (None, torch.zeros(()), torch.zeros(()))
    runner._static_io[((2, 3), torch.float32)] = (torch.zeros(2, 3), torch.zeros(2, 3))
    runner._warmup_counts[("k",)] = 1
    runner._grads_initialized = True
    runner.clear()
    assert not runner._graphs and not runner._static_io and not runner._warmup_counts
    assert runner._grads_initialized is False and runner._pool is None


def test_cg_runner_key_includes_dtype_source():
    src = _src("train.py")
    tree = ast.parse(src)
    found = False
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "run_micro_step":
            seg = ast.get_source_segment(src, node) or ""
            assert "x.dtype" in seg, "run_micro_step key must include x.dtype"
            found = True
    assert found, "run_micro_step not found in train.py"


def test_cg_runner_clear_on_r_switch_source():
    src = _src("train.py")
    idx = src.find("step_num_loops != prev_step_num_loops")
    assert idx != -1
    window = src[idx : idx + 700]
    assert "cg_runner.clear()" in window, "R switch must clear captured graphs"


def test_snapshot_payload_uses_event_not_device_synchronize():
    src = _src("train.py")
    tree = ast.parse(src)
    seg = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_snapshot_payload_to_cpu":
            seg = ast.get_source_segment(src, node)
    assert seg is not None
    # No Call to torch.cuda.synchronize anywhere in the function (AST-level, so
    # comments cannot false-positive).
    fn_node = next(
        n for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "_snapshot_payload_to_cpu"
    )
    for call in (n for n in ast.walk(fn_node) if isinstance(n, ast.Call)):
        func = call.func
        # Flag only torch.cuda.synchronize(...) calls; evt.synchronize() is fine.
        if (
            isinstance(func, ast.Attribute)
            and func.attr == "synchronize"
            and isinstance(func.value, ast.Attribute)
            and func.value.attr == "cuda"
        ):
            raise AssertionError("snapshot must not call torch.cuda.synchronize")
    assert "torch.cuda.Event" in seg, "snapshot must synchronize via a CUDA event"
    # Behavioral: CPU payloads deep-copy independently of the source tensors.
    payload = {"w": torch.randn(4, 4), "nested": {"b": torch.randn(3)}}
    snap = _snapshot_payload_to_cpu(payload)
    payload["w"].zero_()
    payload["nested"]["b"].zero_()
    assert snap["w"].abs().sum().item() > 0
    assert snap["nested"]["b"].abs().sum().item() > 0


def test_powlu_selective_remat_parity_and_restore():
    torch.manual_seed(0)
    cfg = _tiny_cfg(use_powlu=True)
    model = build_model(cfg)
    model.train()
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    y = torch.randint(0, cfg.vocab_size, (2, 16))

    def fwd_bwd(m):
        m.zero_grad(set_to_none=True)
        out = m(x, targets=y, num_loops=2, deep_supervision="final_only")
        out.loss.backward()
        return out.loss.detach().clone(), [
            p.grad.detach().clone() for p in m.parameters() if p.grad is not None
        ]

    loss_ref, grads_ref = fwd_bwd(model)
    restore = _enable_powlu_selective_remat(model)
    try:
        loss_new, grads_new = fwd_bwd(model)
    finally:
        restore()
    assert torch.allclose(loss_new, loss_ref, atol=1e-5)
    assert len(grads_new) == len(grads_ref)
    for g_new, g_ref in zip(grads_new, grads_ref):
        assert torch.allclose(g_new, g_ref, atol=1e-4, rtol=1e-4)
    # restore() undoes the module-level patch.
    import model as model_mod

    assert not getattr(model_mod.powlu_m3_gated, "__name__", "").endswith("wrapper")


def test_powlu_argparse_choice():
    from train import parse_args as train_parse_args

    args = train_parse_args(
        ["--grad-checkpoint-mode", "powlu", "--max-tokens", "1000", "--synthetic"]
    )
    assert args.grad_checkpoint_mode == "powlu"


def test_log_readout_after_optimizer_step_source():
    src = _src("train.py")
    idx = src.find("log_readout_pending = is_log_step")
    assert idx != -1, "log_readout_pending restructure missing"
    window = src[idx : idx + 3000]
    step_pos = window.find("_optimizer_step()")
    tolist_pos = window.find(".tolist()")
    assert step_pos != -1 and tolist_pos != -1
    assert step_pos < tolist_pos, "log-step readout must come AFTER _optimizer_step()"


def test_t_log_reset_after_eval_ckpt_source():
    src = _src("train.py")
    assert "eval_ran_this_step" in src
    idx = src.find("eval_ran_this_step or should_save_step or best_improved")
    assert idx != -1, "throughput-window reset after eval/ckpt missing"
    window = src[idx : idx + 200]
    assert "t_log = time.perf_counter()" in window


def test_device_side_nan_clean_consolidation_source():
    src = _src("train.py")
    assert "device_side_skip = _step_takes_found_inf and not scaler.is_enabled()" in src
    # The per-grad masked_fill_ loops must be guarded by the flag.
    assert src.count("if not device_side_skip:") >= 3


# ---------------------------------------------------------------------------
# train_grpo.py: found_inf wiring without per-step .item() syncs
# ---------------------------------------------------------------------------


def test_grpo_found_inf_wiring_source():
    src = _src("train_grpo.py")
    assert '_step_takes_found_inf = "found_inf" in inspect.signature(optimizer.step).parameters' in src
    assert "optimizer.step(found_inf=step_nonfinite)" in src
    # The host .item() reads must be gated to legacy (non-found_inf) optimizers only.
    gated = "if not _step_takes_found_inf and not bool(torch.isfinite(total_norm).item()):"
    assert src.count(gated) == 2, "both grad-clip branches must gate the .item() read"
    # The old ungated form must be gone.
    assert "if not scaler.is_enabled() and not bool(torch.isfinite(total_norm).item()):" not in src
    assert "if not bool(torch.isfinite(total_norm).item()):" not in src


# ---------------------------------------------------------------------------
# train_kd.py: Quad-RBF self-distill / margin-rank (P0), min_exit_r, syncs, fp8
# ---------------------------------------------------------------------------


def test_extract_student_topk_logprobs_quad_parity():
    """_extract_student_topk_logprobs with quad inputs must match manual quad logits."""
    torch.manual_seed(0)
    N, D, V, K = 37, 16, 128, 8
    h = torch.randn(N, D)
    q = torch.randn(N, D)
    W = torch.randn(V, D) * 0.02
    b = torch.randn(V) * 0.01
    c_det = torch.tensor(0.3)

    idx, lp = _extract_student_topk_logprobs(h, W, K, chunk_size=8, vocab_bias=b,
                                             quad_emb=q, c_det=c_det)
    # Manual full-vocab reference with the Signed Hermite-2 quad term.
    w2 = quad_rbf_weight_h2(W, torch.float32)
    logits = h @ W.t() + b + c_det * (q @ w2.t())
    lse = torch.logsumexp(logits, dim=-1, keepdim=True)
    vals, ids = torch.topk(logits, K, dim=-1)
    assert torch.equal(idx, ids), "top-K indices differ from manual quad logits"
    assert torch.allclose(lp, (vals - lse), atol=1e-4)

    # Without quad inputs the function must reproduce the plain linear logits.
    idx2, lp2 = _extract_student_topk_logprobs(h, W, K, chunk_size=8, vocab_bias=b)
    logits2 = h @ W.t() + b
    vals2, ids2 = torch.topk(logits2, K, dim=-1)
    assert torch.equal(idx2, ids2)

    # Mutant separation: omitting the quad term (the P0 bug) changes the top-K.
    idx_bug, _ = _extract_student_topk_logprobs(h, W, K, chunk_size=8, vocab_bias=b)
    assert not torch.equal(idx_bug, idx), "mutant (quad omitted) not detected"


def test_margin_rank_quad_variant_source_and_semantics():
    src = _src("train_kd.py")
    idx = src.find("use_quad_mr")
    assert idx != -1, "margin-rank quad gate missing"
    window = src[idx : idx + 2500]
    assert "chunked_quad_rbf_cross_entropy" in window
    assert "use_quad_rbf_head" in window
    # Semantics: the quad CE variant equals the linear CE when c_det == 0 and
    # differs when c_det != 0 (proving the P0 omission mattered).
    torch.manual_seed(1)
    h = torch.randn(2, 8, 16)
    q = torch.randn(2, 8, 16)
    W = torch.randn(128, 16) * 0.05
    y = torch.randint(0, 128, (2, 8))
    ce_lin = chunked_linear_cross_entropy(h, W, y, chunk_size=8, backend="chunked")
    ce_quad0 = chunked_quad_rbf_cross_entropy(h, q, W, y, chunk_size=8, backend="chunked",
                                              c_det=torch.tensor(0.0))
    ce_quad = chunked_quad_rbf_cross_entropy(h, q, W, y, chunk_size=8, backend="chunked",
                                             c_det=torch.tensor(1.0))
    assert torch.allclose(ce_lin, ce_quad0, atol=1e-5)
    assert abs(float(ce_quad) - float(ce_lin)) > 1e-4


def test_self_distill_quad_passthrough_source():
    src = _src("train_kd.py")
    idx = src.find("P0 fix (Quad-RBF head): the self-distill teacher top-K")
    assert idx != -1, "self-distill quad pass-through missing"
    window = src[idx : idx + 1800]
    assert "quad_emb=(q_exits[-1] if q_exits is not None else None)" in window
    assert "c_det=student_quad_c" in window
    assert "quad_emb=(q_exits[e_idx] if q_exits is not None else None)" in window


def test_min_exit_r_signature_guard_source():
    src = _src("train_kd.py")
    assert '_student_supports_min_exit_r = _supports_kwarg(raw_student.forward, "min_exit_r")' in src
    idx = src.find("min_exit_kw: dict[str, Any] = {}")
    assert idx != -1
    window = src[idx : idx + 900]
    assert "self_distill_weight == 0.0" in window
    assert "margin_rank_weight == 0.0" in window
    assert "_kd_r_min_sup > 0" in window
    # Weight remap for a shortened exit list must exist.
    assert "all_weights = raw_student._get_exit_weights(exit_r_offset + len(h_exits))" in src


def test_min_exit_r_weight_remap_math():
    """Slicing the full exit-weight vector at r_min_sup keeps normalization."""
    cfg = _tiny_cfg(r_min_sup=1, default_num_loops=4)
    model = build_model(cfg)
    full = model._get_exit_weights(4)
    assert full[0] == 0.0  # r=0 < r_min_sup=1 zeroed
    shortened = full[1:]
    assert abs(sum(shortened) - 1.0) < 1e-9
    assert len(shortened) == 3


def test_kd_token_counters_device_side_source():
    src = _src("train_kd.py")
    # The per-step host reads are gone...
    assert "step_real_inc = (" not in src
    assert "step_tokens += int(kl_mask.sum().item())" not in src
    assert "step_tok_inc" not in src
    # ...replaced by device accumulators flushed only at log/eval/save steps.
    assert "tokens_seen_t" in src and "tokens_since_log_t" in src
    assert "if is_log_step or eval_step_now or save_step_now:" in src


def test_kd_found_inf_branch_single_cleaning_point_source():
    src = _src("train_kd.py")
    idx = src.find("elif _step_takes_found_inf:")
    assert idx != -1
    window = src[idx : idx + 700]
    assert "masked_fill_" not in window, "redundant per-grad cleaning must be removed"
    assert "optimizer.step(found_inf=step_nonfinite)" in window


def test_compact_stride2_expand_matches_noncompact_read(tmp_path: Path):
    """_expand_compact_stride2 must reproduce a non-compact stride-2 batch exactly."""
    rng = np.random.default_rng(0)
    N, T, K, V = 6, 16, 4, 256
    lsteps = ls.logit_positions_per_seq(T, 2)
    tokens = rng.integers(0, V, size=(N, T + 1), dtype=np.int32)
    ids = rng.integers(0, V, size=(N, lsteps, K), dtype=np.int32)
    lp = (-rng.uniform(0.1, 5.0, size=(N, lsteps, K))).astype(np.float16)
    logz = rng.uniform(1.0, 10.0, size=(N, lsteps)).astype(np.float16)

    p_compact = tmp_path / "compact.logits.zst"
    p_plain = tmp_path / "plain.logits.zst"
    for path, compact in ((p_compact, True), (p_plain, False)):
        ls.write_logit_shard(
            path, teacher="t", vocab_size=V, stride=2, tokens=tokens,
            topk_ids=ids, topk_logprobs=lp, topk_logz=logz, compact_stride2=compact,
        )

    common = dict(batch_size=4, seq_len=T, shuffle_shards=False, prefetch_batches=0)
    ds_compact = ls.OfflineLogitShardDataset(p_compact, compact_stride2=True, return_logz=True, **common)
    ds_plain = ls.OfflineLogitShardDataset(p_plain, compact_stride2=False, return_logz=True, **common)
    try:
        xc, yc, ids_c, lp_c, mask_c, lz_c = ds_compact.next_batch()
        xp, yp, ids_p, lp_p, mask_p, lz_p = ds_plain.next_batch()
    finally:
        ds_compact.close()
        ds_plain.close()
    # Compact stream returns halved logit tensors; plain returns full-T.
    assert ids_c.shape == (4, lsteps, K)
    assert ids_p.shape == (4, T, K)
    ids_x, lp_x, lz_x = _expand_compact_stride2(
        ids_c, lp_c, lz_c, seq_len=T
    )
    assert ids_x.shape == (4, T, K)
    assert torch.equal(ids_x, ids_p), "expanded compact ids != non-compact stride-2 read"
    assert torch.equal(lp_x, lp_p)
    assert torch.equal(lz_x, lz_p)
    assert torch.equal(mask_c, mask_p)
    # Odd slots are zero and masked out.
    assert ids_x[:, 1::2].abs().sum().item() == 0
    assert not mask_c[:, 1::2].any()


def test_kd_fp8_defaults_and_meta_source():
    from train_kd import parse_args as kd_parse_args

    args = kd_parse_args(["--max-tokens", "1000", "--synthetic"])
    assert args.fp8_recipe == "auto"
    src = _src("train_kd.py")
    assert '"auto", "tensorwise", "rowwise"' in src
    assert "fp8_recipe = recommend_fp8_recipe(" in src
    assert "pending_state_dict" in src, "fp8 load-order deferral missing"
    assert '"fp8_ce": bool(getattr(cfg, "fp8_ce", False))' in src
    from fp8_utils import recommend_fp8_recipe

    assert recommend_fp8_recipe(True, 4) == "rowwise"
    assert recommend_fp8_recipe(False, 1) == "tensorwise"


def test_sft_fp8_defaults_and_meta_source():
    from train_sft import parse_args as sft_parse_args

    args = sft_parse_args(["--max-tokens", "1000"])
    assert args.fp8_recipe == "auto"
    src = _src("train_sft.py")
    assert "fp8_recipe = recommend_fp8_recipe(" in src
    assert "pending_state_dict" in src
    assert "sft_fp8_meta" in src
    assert '"fp8_ce": bool(getattr(cfg, "fp8_ce", False))' in src


# ---------------------------------------------------------------------------
# logit_shards.py: checksums + resume warnings
# ---------------------------------------------------------------------------


def _write_test_shard(path: Path, seed: int = 0, stride: int = 1, compact: bool = False):
    rng = np.random.default_rng(seed)
    N, T, K, V = 4, 16, 4, 256
    lsteps = ls.logit_positions_per_seq(T, stride)
    tokens = rng.integers(0, V, size=(N, T + 1), dtype=np.int32)
    ids = rng.integers(0, V, size=(N, lsteps, K), dtype=np.int32)
    lp = (-rng.uniform(0.1, 5.0, size=(N, lsteps, K))).astype(np.float16)
    ls.write_logit_shard(
        path, teacher="t", vocab_size=V, stride=stride, tokens=tokens,
        topk_ids=ids, topk_logprobs=lp, compact_stride2=compact,
    )
    return tokens, ids, lp


def test_zstd_checksum_catches_corruption(tmp_path: Path):
    p = tmp_path / "shard.logits.zst"
    tokens, ids, lp = _write_test_shard(p)
    data = ls.read_logit_shard(p, validate_values=True)
    assert np.array_equal(data.topk_ids, ids)
    raw = bytearray(p.read_bytes())
    raw[len(raw) // 2] ^= 0xFF
    bad = tmp_path / "bad.logits.zst"
    bad.write_bytes(bytes(raw))
    with pytest.raises(Exception) as excinfo:
        ls.read_logit_shard(bad)
    assert "checksum" in str(excinfo.value).lower() or "decompress" in str(excinfo.value).lower()


def test_zstd_compress_bytes_checksummed():
    raw = b"hello branch 3" * 100
    comp = ls._zstd_compress_bytes(raw, level=1)
    assert ls._zstd_decompress_bytes(comp) == raw
    corrupted = bytearray(comp)
    corrupted[len(corrupted) // 2] ^= 0xFF
    with pytest.raises(Exception):
        ls._zstd_decompress_bytes(bytes(corrupted))


def test_legacy_index_resume_warns(tmp_path: Path):
    p = tmp_path / "shard.logits.zst"
    _write_test_shard(p)
    ds = ls.OfflineLogitShardDataset(
        p, batch_size=2, seq_len=16, shuffle_shards=False, prefetch_batches=0
    )
    try:
        ds.next_batch()
        state = ds.state_dict()
    finally:
        ds.close()
    # Strip the name-based cursor to force the legacy index-based path.
    legacy_state = {k: v for k, v in state.items() if k != "shard_names"}
    legacy_state["order"] = [0]
    ds2 = ls.OfflineLogitShardDataset(
        p, batch_size=2, seq_len=16, shuffle_shards=False, prefetch_batches=0
    )
    try:
        with pytest.warns(UserWarning, match="Legacy index-based shard resume"):
            ds2.load_state_dict(legacy_state)
    finally:
        ds2.close()


def test_legacy_count_mismatch_resume_warns_about_replay(tmp_path: Path):
    """Bug #10d: legacy index-based resume after shards were ADDED (count mismatch)
    used to silently restart data from scratch; it must warn about the replay."""
    p = tmp_path / "shard.logits.zst"
    _write_test_shard(p)
    ds = ls.OfflineLogitShardDataset(
        p, batch_size=2, seq_len=16, shuffle_shards=False, prefetch_batches=0
    )
    try:
        ds.next_batch()
    finally:
        ds.close()
    # Legacy index-based cursor whose order length no longer matches the shard count.
    legacy_state = {"epoch": 0, "order": [0, 1, 2], "order_idx": 0, "seq_offset": 0}
    ds2 = ls.OfflineLogitShardDataset(
        p, batch_size=2, seq_len=16, shuffle_shards=False, prefetch_batches=0
    )
    try:
        with pytest.warns(UserWarning, match="REPLAYED"):
            ds2.load_state_dict(legacy_state)
    finally:
        ds2.close()


# ---------------------------------------------------------------------------
# extract_teacher_logits.py: skip zero logZ at T=1.0
# ---------------------------------------------------------------------------


def test_skip_zero_logz_at_t1_source():
    src = _src("extract_teacher_logits.py")
    assert "abs(float(logz_temperature) - 1.0) > 1e-6" in src
    assert "identically zero at T=1.0" in src


def test_chunked_lm_head_topk_logz_temperature_semantics():
    from extract_teacher_logits import chunked_lm_head_topk

    torch.manual_seed(0)
    B, T, D, V, K = 2, 8, 16, 64, 4
    h = torch.randn(B, T, D)
    W = torch.randn(V, D) * 0.02

    def lm_head(x):
        return x @ W.t()

    ids1, lp1, lz1 = chunked_lm_head_topk(h, lm_head, top_k=K, return_logz=True, logz_temperature=1.0)
    # At T=1.0 the relative logZ is identically zero.
    assert lz1.abs().max().item() == 0.0
    ids2, lp2, lz2 = chunked_lm_head_topk(h, lm_head, top_k=K, return_logz=True, logz_temperature=2.0)
    # At T=2.0 the stored relative logZ must satisfy lp/T - lz == log p_T exactly.
    logits = h @ W.t()
    lse1 = torch.logsumexp(logits, dim=-1)
    lse2 = torch.logsumexp(logits / 2.0, dim=-1)
    expected_lz = (lse2 - lse1 / 2.0).to(torch.float16)
    assert torch.allclose(lz2.float(), expected_lz.float(), atol=1e-2)


# ---------------------------------------------------------------------------
# bench_g4_turbo.py: FLOP terms, DS validation, row labels
# ---------------------------------------------------------------------------


def test_flop_estimator_loop_powlu_terms():
    import bench_g4_turbo as B

    cfg = get_preset_config("looped_engram_50m_v4")
    none = B._estimate_looped_flops_per_token(cfg, 2048, "full", ckpt_mode="none")
    powlu = B._estimate_looped_flops_per_token(cfg, 2048, "full", ckpt_mode="powlu")
    loop = B._estimate_looped_flops_per_token(cfg, 2048, "full", ckpt_mode="loop")
    full = B._estimate_looped_flops_per_token(cfg, 2048, "full", ckpt_mode="full")
    # Regression guard: "loop" previously scored identical to "none" ( Probe C1 ).
    assert loop > none, "ckpt=loop must add a recompute term"
    assert none < powlu < loop < full
    # The doc's verified baseline number (Probe C1) must be preserved for none/full.
    assert abs(none / 1e9 - 1.4768) < 1e-3


def test_flop_estimator_rejects_unknown_modes():
    import bench_g4_turbo as B

    cfg = get_preset_config("looped_engram_50m_v4")
    with pytest.raises(ValueError, match="Unknown deep_supervision"):
        B._estimate_looped_flops_per_token(cfg, 2048, "stoch", ckpt_mode="none")
    with pytest.raises(ValueError, match="Unknown ckpt_mode"):
        B._estimate_looped_flops_per_token(cfg, 2048, "full", ckpt_mode="bogus")


def test_bench_rows_labels_and_new_rows_source():
    src = _src("bench_g4_turbo.py")
    # Mislabeled rows renamed; a true inductor-cg row added.
    assert '"4b_bs64_default_cg_bf16"' in src
    assert '"9b_bs64_default_fp8_cg"' in src
    assert '"4c_bs64_inductor_cg_bf16"' in src
    assert '"reduce-overhead"' in src
    # New B=32 / max-autotune-no-cudagraphs / cudnn SDPA rows.
    assert '"12_bs32_nockpt_maxauto"' in src
    assert '"14_bs32_nockpt_cudnn"' in src
    assert '"cudnn"' in src
    assert "sdpa_backend" in src
    # No default-compile row may keep the inductor_cg label.
    assert '"4b_bs64_inductor_cg_bf16"' not in src
    assert '"9b_bs64_inductor_fp8_cg"' not in src


# ---------------------------------------------------------------------------
# bench_extract.py: timer scope + real-path warmup
# ---------------------------------------------------------------------------


def test_bench_extract_timer_includes_serialize_source():
    src = _src("bench_extract.py")
    assert "_serialize_compress" in src
    idx = src.find("while True:")
    assert idx != -1
    window = src[idx : idx + 1600]
    assert "_serialize_compress(" in window, "serialize/compress must run inside the timer"
    elapsed_idx = src.find("elapsed = max(1e-6, time.perf_counter() - t0)")
    ser_idx = src.find("last_comp = _serialize_compress(")
    assert ser_idx != -1 and ser_idx < elapsed_idx
    # Warmup must exercise the real path too.
    warm_idx = src.find("Warm the REAL extraction path")
    assert warm_idx != -1
    assert "_serialize_compress(" in src[warm_idx : warm_idx + 600]


def test_bench_extract_functional_smoke():
    import bench_extract as B

    class FakeExtractor:
        lm_head_chunk_size = 8

        def extract_batch(self, batch_in, *, top_k, stride, **kw):
            Bsz, T = batch_in.shape
            V = 64
            rng = np.random.default_rng(0)
            ids = rng.integers(0, V, size=(Bsz, T, top_k)).astype(np.int32)
            lp = (-rng.uniform(0.1, 4.0, size=(Bsz, T, top_k))).astype(np.float16)
            return ids, lp

    res = B.benchmark_single_config(
        FakeExtractor(),
        model_name="fake",
        backend="hf",
        seq_len=8,
        stride=1,
        batch_size=2,
        top_k=4,
        vocab_size=64,
        duration_s=0.2,
        warmup_batches=1,
    )
    assert res.tok_s > 0
    assert res.bytes_per_tok_zstd > 0
    assert res.tokens_measured > 0


# ---------------------------------------------------------------------------
# run_g4.sh: preset fixes
# ---------------------------------------------------------------------------


def test_run_g4_shell_fixes_source():
    src = _src("run_g4.sh")
    # CKPT_MODE -> PRETRAIN_CKPT_MODE in the ablation call (both call sites now use
    # the pretrain-scoped variable).
    assert src.count('--grad-checkpoint-mode "$PRETRAIN_CKPT_MODE"') >= 2
    assert '--grad-checkpoint-mode "$CKPT_MODE"' not in src
    # G4 96GB preset: B=32 GA=2, sparse adamw on, max-autotune-no-cudagraphs.
    g4_idx = src.find('IS_G4_96GB" -eq 1')
    assert g4_idx != -1
    window = src[g4_idx : g4_idx + 900]
    assert 'PRETRAIN_GA="${PRETRAIN_GA:-2}"' in window
    assert 'ENGRAM_SPARSE_ADAMW="${ENGRAM_SPARSE_ADAMW:-1}"' in window
    assert 'COMPILE_MODE="${COMPILE_MODE:-max-autotune-no-cudagraphs}"' in window
    # torchao pinned, no unpinned upgrade.
    assert '"torchao==${TORCHAO_VERSION}"' in src
    assert "--upgrade torchao" not in src
    assert 'TORCHAO_VERSION="${TORCHAO_VERSION:-' in src
    # fp8 recipe passed through (scripts resolve auto natively now).
    assert 'FP8_ARGS=(--fp8 --fp8-recipe "$FP8_RECIPE")' in src
    assert "RESOLVED_FP8_RECIPE" not in src
    # Shell syntax must be valid.
    proc = subprocess.run(["bash", "-n", str(REPO / "run_g4.sh")], capture_output=True)
    assert proc.returncode == 0, proc.stderr.decode()


# ---------------------------------------------------------------------------
# Cross-checks: parser defaults for the new/changed flags
# ---------------------------------------------------------------------------


def test_train_powlu_choice_and_kd_compile_optimizer_flag():
    from train import parse_args as train_parse_args
    from train_kd import parse_args as kd_parse_args

    args = train_parse_args(["--grad-checkpoint-mode", "powlu", "--max-tokens", "1000", "--synthetic"])
    assert args.grad_checkpoint_mode == "powlu"
    kd_args = kd_parse_args(["--compile-optimizer", "--max-tokens", "1000", "--synthetic"])
    assert bool(kd_args.compile_optimizer) is True
