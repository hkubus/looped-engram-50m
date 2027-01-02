"""CPU/AST verification for Stage 2.5 KD-SFT bridge, abkd wiring, and CE/logprob kernels.

Covers:
  - Track C1 masked-token CE parity on chunked/tiled references + AST/source
    verification that the Triton fwd/dx/online/multi-exit kernels load targets first
    and skip the V-loop for all-masked tiles, and that dw kernels skip all-+inf lse
    N-tiles (all CUDA-graph safe, no host syncs or shape changes).
  - Track C2 `fused_linear_logprob` forward/backward parity vs exact materialized
    references, double-precision autograd gradcheck, all-ignored/empty inputs, and
    export from losses.py.
  - P1-13 `abkd` end-to-end chunked dispatch parity (single/multi exits, quad head,
    bias, masks, Triton->chunked fallback) and train_kd CLI/wiring.
  - P1-11/P1-12/P1-26/P2-24 Stage 2.5 / KD-SFT bridge: real-token probe budget,
    --max-steps override, GKD budget formula, embed/PLE & SFT stream tuning flags,
    conflicting data-flag rejection, multi-exit self-distill dispatch.
  - logit_shards `force_explicit_targets` (no auto-compaction on uniform rows) and
    mixed-shard concatenation compatibility.
  - extract_teacher_logits `--sft-jsonl` producer: encode_sft_record tokenization,
    right-padded x/target with -100, stride=1, explicit-target shards,
    force-include-gold on supervised positions, resume, and CLI main() round-trip.
"""

from __future__ import annotations

import ast
import functools
import json
import math
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import extract_teacher_logits as etl
import logit_shards as ls
import losses
import tokenizer_utils
import train_kd
import train_sft
import triton_ce


REPO_ROOT = Path(__file__).resolve().parent.parent


def _read_src(name: str) -> str:
    return (REPO_ROOT / name).read_text(encoding="utf-8")


def _kernel_src(name: str) -> str:
    src = _read_src("triton_ce.py")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            seg = ast.get_source_segment(src, node)
            assert seg is not None
            return seg
    raise AssertionError(f"kernel {name!r} not found")


# ===========================================================================
# Shared test model / tokenizer helpers
# ===========================================================================


class _WordTokenizer:
    """Deterministic tiny tokenizer for offline CPU tests."""

    def __init__(self, vocab_size: int = 256) -> None:
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.unk_token_id = None
        self._special = {
            "<|endoftext|>": 0,
            "<|im_start|>": 2,
            "<|im_end|>": 3,
            "<think>": 4,
            "</think>": 5,
            "\n": 6,
        }

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self._special.get(tok, -1)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if not text:
            return []
        if text in self._special:
            return [self._special[text]]
        ids: list[int] = []
        for piece in text.split():
            if piece in self._special:
                ids.append(self._special[piece])
            else:
                h = sum((i + 1) * ord(ch) for i, ch in enumerate(piece))
                ids.append(10 + (h % (self.vocab_size - 10)))
        if not ids and "\n" in text:
            ids.append(6)
        return ids


class _TinyBackbone(nn.Module):
    def __init__(self, vocab_size: int, d_model: int) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
        h = torch.tanh(self.proj(self.emb(input_ids)))
        return SimpleNamespace(last_hidden_state=h)


class _TinyTeacher(nn.Module):
    def __init__(self, vocab_size: int = 64, d_model: int = 16) -> None:
        super().__init__()
        self.config = SimpleNamespace(vocab_size=vocab_size)
        self.model = _TinyBackbone(vocab_size, d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
        h = self.model(input_ids=input_ids, use_cache=use_cache).last_hidden_state
        return SimpleNamespace(logits=self.lm_head(h))


def _tiny_student_overrides(vocab_size: int) -> dict:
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
        "engram_2gram_primes": (31, 37, 41, 43),
        "engram_3gram_primes": (53, 59, 61, 67),
        "engram_d_head": 4,
        "engram_core_layer_idx": 0,
    }


# ===========================================================================
# 1. Track C1: masked-token CE parity + kernel tile early-out
# ===========================================================================


def _ref_linear_ce(x, w, t, bias=None, z_w=0.0, ignore=-100):
    x = x.float()
    w = w.float()
    logits = F.linear(x, w, bias.float() if bias is not None else None)
    V = w.shape[0]
    valid = (t != ignore) & (t >= 0) & (t < V)
    denom = valid.sum().to(torch.float32).clamp(min=1.0)
    safe_t = torch.where(valid, t, torch.zeros_like(t))
    lse = torch.logsumexp(logits, dim=-1)
    tlog = logits.gather(-1, safe_t.unsqueeze(1)).squeeze(1)
    tok = torch.where(valid, lse - tlog + z_w * (lse * lse), torch.zeros_like(lse))
    return tok.sum() / denom


def _ref_quad_ce(h, q, w, c_det, t, bias=None, z_w=0.0, ignore=-100):
    E = h.shape[0]
    wf = w.float()
    w2 = wf * wf - (wf * wf).mean(dim=0, keepdim=True)
    out = []
    for e in range(E):
        logits = h[e].float() @ wf.t() + c_det.float() * (q[e].float() @ w2.t())
        if bias is not None:
            logits = logits + bias.float().unsqueeze(0)
        V = w.shape[0]
        valid = (t != ignore) & (t >= 0) & (t < V)
        denom = valid.sum().to(torch.float32).clamp(min=1.0)
        safe_t = torch.where(valid, t, torch.zeros_like(t))
        lse = torch.logsumexp(logits, dim=-1)
        tlog = logits.gather(-1, safe_t.unsqueeze(1)).squeeze(1)
        tok = torch.where(valid, lse - tlog + z_w * (lse * lse), torch.zeros_like(lse))
        out.append(tok.sum() / denom)
    return torch.stack(out)


@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize("z_w", [0.0, 0.01])
def test_masked_token_ce_linear_parity_random_spans(with_bias, z_w):
    torch.manual_seed(7)
    N, V, D = 29, 43, 7
    x = torch.randn(N, D, requires_grad=True)
    w = torch.randn(V, D, requires_grad=True)
    b = torch.randn(V, requires_grad=True) if with_bias else None
    t = torch.randint(0, V, (N,))
    t[0] = -100
    t[3:11] = -100
    t[17] = 9999  # out of range ignored
    t[22:29] = -100
    got = losses.chunked_linear_cross_entropy(
        x, w, t, chunk_size=5, ignore_index=-100, backend="chunked",
        bias=b, z_loss_weight=z_w,
    )
    ref = _ref_linear_ce(x, w, t, bias=b, z_w=z_w)
    assert torch.allclose(got, ref, atol=1e-5, rtol=1e-5)
    got.backward()
    gx, gw = x.grad.clone(), w.grad.clone()
    gb = b.grad.clone() if b is not None else None
    for tns in (x, w, b):
        if tns is not None:
            tns.grad = None
    ref.backward()
    assert torch.allclose(gx, x.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(gw, w.grad, atol=1e-5, rtol=1e-5)
    if b is not None:
        assert torch.allclose(gb, b.grad, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("E", [1, 2, 3])
def test_masked_token_ce_quad_and_multi_parity_all_masked(E):
    torch.manual_seed(11)
    N, V, D = 19, 37, 6
    h = torch.randn(E, N, D, requires_grad=True)
    q = torch.randn(E, N, D, requires_grad=True)
    w = torch.randn(V, D, requires_grad=True)
    c_det = torch.tensor(0.07, requires_grad=True)
    b = torch.randn(V, requires_grad=True)
    t = torch.randint(0, V, (N,))
    t[:6] = -100
    t[10:15] = -100
    t[-1] = -100
    ref = _ref_quad_ce(h, q, w, c_det, t, bias=b, z_w=0.01)
    if E == 1:
        got = losses.chunked_quad_rbf_cross_entropy(
            h[0], q[0], w, t, chunk_size=5, backend="chunked",
            bias=b, c_det=c_det, z_loss_weight=0.01,
        )
        got = got.reshape(1)
    else:
        got = losses.multi_quad_rbf_cross_entropy(
            h, q, w, t, chunk_size=5, ignore_index=-100, backend="chunked",
            bias=b, c_det=c_det, z_loss_weight=0.01,
        )
    assert torch.allclose(got, ref, atol=1e-5, rtol=1e-5)
    got.sum().backward()
    gh, gq, gw, gc, gb = (
        h.grad.clone(), q.grad.clone(), w.grad.clone(), c_det.grad.clone(), b.grad.clone()
    )
    for tns in (h, q, w, c_det, b):
        tns.grad = None
    ref.sum().backward()
    for name, g, r in (
        ("h", gh, h.grad), ("q", gq, q.grad), ("w", gw, w.grad),
        ("c", gc, c_det.grad), ("b", gb, b.grad),
    ):
        assert torch.allclose(g, r, atol=1e-5, rtol=1e-5), name

    # All-ignored batch: exact zero loss and zero grads.
    h2 = torch.randn(E, N, D, requires_grad=True)
    q2 = torch.randn(E, N, D, requires_grad=True)
    w2 = torch.randn(V, D, requires_grad=True)
    c2 = torch.tensor(0.07, requires_grad=True)
    t_all = torch.full((N,), -100, dtype=torch.long)
    if E == 1:
        loss2 = losses.chunked_quad_rbf_cross_entropy(
            h2[0], q2[0], w2, t_all, chunk_size=4, backend="chunked",
            bias=b, c_det=c2, z_loss_weight=0.01,
        )
    else:
        loss2 = losses.multi_quad_rbf_cross_entropy(
            h2, q2, w2, t_all, chunk_size=4, backend="chunked",
            bias=b, c_det=c2, z_loss_weight=0.01,
        )
    assert torch.all(loss2 == 0.0)
    loss2.sum().backward()
    for tns in (h2, q2, w2, c2):
        assert tns.grad is not None
        assert torch.all(tns.grad == 0.0)


def test_masked_ce_all_ignored_and_empty_n_linear_tiled():
    torch.manual_seed(3)
    N, V, D = 9, 31, 6
    x = torch.randn(N, D, requires_grad=True)
    w = torch.randn(V, D, requires_grad=True)
    t = torch.full((N,), -100, dtype=torch.long)
    loss = losses.chunked_linear_cross_entropy(x, w, t, chunk_size=4, backend="chunked")
    assert float(loss.detach()) == 0.0
    loss.backward()
    assert torch.all(x.grad == 0.0) and torch.all(w.grad == 0.0)

    # Empty N: chunked CE and fused_linear_logprob must stay zero/empty.
    xe = torch.randn(0, D, requires_grad=True)
    we = torch.randn(V, D, requires_grad=True)
    te = torch.empty(0, dtype=torch.long)
    le = losses.chunked_linear_cross_entropy(xe, we, te, chunk_size=4, backend="chunked")
    assert float(le.detach()) == 0.0

    # Tiled online reference: all-ignored block yields lse=inf, loss=0, dx=0.
    _, lse, _, dx, dq = triton_ce.online_fwd_dx_ce_ref(
        torch.randn(1, N, D),
        torch.randn(1, N, D),
        w.detach(),
        t,
        0.05,
    )
    assert torch.all(lse == float("inf"))
    assert torch.all(dx == 0.0) and torch.all(dq == 0.0)


def test_triton_ce_masked_tile_early_out_source_and_ast():
    """AST/source verification of target-first early-out + dw all-inf tile skip."""
    vloop_kernels = [
        "_linear_ce_fwd_kernel",
        "_linear_ce_dx_kernel",
        "_dual_linear_ce_fwd_kernel",
        "_dual_linear_ce_dx_kernel",
        "_quad_rbf_ce_fwd_kernel",
        "cutlass_quad_rbf_ce_dx_kernel",
        "_dual_quad_rbf_ce_fwd_kernel",
        "_dual_quad_rbf_ce_dx_kernel",
        "_multi_quad_rbf_ce_fwd_kernel",
        "cutlass_multi_quad_rbf_ce_online_fwd_dx_kernel",
        "cutlass_multi_quad_rbf_ce_dx_kernel",
    ]
    for name in vloop_kernels:
        src = _kernel_src(name)
        assert ".item(" not in src and ".cpu(" not in src
        # Target tile loaded before the V-loop and used to gate the loop bound.
        t_load = src.find("T_ptr + n_offs")
        loop = src.find("for v_start in range(0, v_end, BLOCK_V)")
        assert t_load != -1 and loop != -1 and t_load < loop, name
        assert "tl.max(valid.to(tl.int32), axis=0)" in src, name
        assert "v_end = V * tl.max(valid.to(tl.int32), axis=0)" in src, name
        # No break/continue/return inside the kernel's loops.
        tree = ast.parse("def _wrap():\n" + "\n".join("    " + line for line in src.splitlines()))
        for node in ast.walk(tree):
            if isinstance(node, (ast.For, ast.While)):
                for sub in ast.walk(node):
                    assert not isinstance(sub, (ast.Return, ast.Continue, ast.Break)), name

    # Split-V forward kernels: target-first gate on all splits.
    for name in ("_linear_ce_fwd_splitv_kernel", "_quad_rbf_ce_fwd_splitv_kernel"):
        src = _kernel_src(name)
        assert src.find("T_ptr + n_offs") != -1
        assert src.find("T_ptr + n_offs") < src.find("for v_start in range(v_lo, v_hi, BLOCK_V)")
        assert "v_hi = tl.where(tl.max(valid.to(tl.int32), axis=0) > 0" in src
        assert ".item(" not in src
    for name in ("_linear_ce_dx_splitv_kernel", "_quad_rbf_ce_dx_splitv_kernel"):
        src = _kernel_src(name)
        assert "v_hi = tl.where(tl.max((lse_2 < 1e30).to(tl.int32), axis=0) > 0" in src
        assert src.find("lse_2 = tl.load") < src.find("for v_start in range(v_lo, v_hi, BLOCK_V)")
        assert ".item(" not in src

    # dw kernels skip N-tiles whose lse tile is all +inf.
    dw_kernels = [
        "_linear_ce_dw_kernel",
        "_dual_linear_ce_dw_kernel",
        "cutlass_quad_rbf_ce_dw_kernel",
        "_dual_quad_rbf_ce_dw_kernel",
        "cutlass_multi_quad_rbf_ce_dw_kernel",
    ]
    for name in dw_kernels:
        src = _kernel_src(name)
        assert ".item(" not in src and "tl.max((lse" in src, name
        assert "< 1e30" in src, name
        assert "axis=0) > 0" in src, name
        assert "for n_start in range(0, N, BLOCK_N)" in src, name
        # Guard appears after loading the lse tile and before the dot products.
        assert src.find("lse") < src.find("< 1e30"), name
        assert src.find("< 1e30") < src.find("tl.dot("), name


# ===========================================================================
# 2. Track C2: fused_linear_logprob
# ===========================================================================


def _ref_linear_logprob(
    h, weight, targets, *, bias=None, quad_hidden=None, c_det=None,
    temperature=1.0, ignore_index=-100, return_entropy=False,
):
    is64 = h.dtype == torch.float64 or weight.dtype == torch.float64
    logits = F.linear(h, weight, bias)
    if quad_hidden is not None and c_det is not None:
        wf = weight if is64 else weight.float()
        w2 = wf * wf - (wf * wf).mean(dim=0, keepdim=True)
        if is64:
            logits = logits + c_det.to(torch.float64) * F.linear(quad_hidden, w2)
        else:
            w2 = w2.to(weight.dtype)
            logits = logits.float() + c_det.float() * F.linear(quad_hidden, w2).float()
    else:
        if not is64:
            logits = logits.float()
    s = logits / float(temperature)
    lse = torch.logsumexp(s, dim=-1)
    V = weight.shape[0]
    valid = (targets != ignore_index) & (targets >= 0) & (targets < V)
    st = torch.where(valid, targets, torch.zeros_like(targets))
    tlog = s.gather(-1, st.unsqueeze(1)).squeeze(1)
    logp = torch.where(valid, tlog - lse, torch.zeros_like(lse))
    if return_entropy:
        p = torch.exp(s - lse.unsqueeze(-1))
        ent = (p * (lse.unsqueeze(-1) - s)).sum(dim=-1)
        ent = torch.where(valid, ent, torch.zeros_like(ent))
        return logp, ent
    return logp


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("quad", [False, True])
@pytest.mark.parametrize("has_bias", [False, True])
@pytest.mark.parametrize("temperature", [1.0, 1.7])
def test_fused_linear_logprob_forward_backward_parity(dtype, quad, has_bias, temperature):
    torch.manual_seed(5)
    N, V, D = 13, 31, 7
    h = torch.randn(N, D, dtype=dtype, requires_grad=True)
    w = torch.randn(V, D, dtype=dtype, requires_grad=True)
    t = torch.randint(0, V, (N,))
    t[0] = -100
    t[4] = -100
    t[-1] = -100
    b = torch.randn(V, dtype=dtype, requires_grad=True) if has_bias else None
    q = torch.randn(N, D, dtype=dtype, requires_grad=True) if quad else None
    c = torch.tensor(0.11, dtype=dtype, requires_grad=True) if quad else None
    gl = torch.randn(N, dtype=dtype)
    ge = torch.randn(N, dtype=dtype)
    gl[2] = 0.0  # non-uniform upstream, including zeros
    gl[4] = 7.5
    ge[0] = -3.25
    lp, ent = losses.fused_linear_logprob(
        h, w, t, bias=b, quad_hidden=q, c_det=c, temperature=temperature,
        ignore_index=-100, return_entropy=True, backend="chunked", chunk_size=4,
    )
    ref_lp, ref_ent = _ref_linear_logprob(
        h, w, t, bias=b, quad_hidden=q, c_det=c, temperature=temperature,
        ignore_index=-100, return_entropy=True,
    )
    atol = 1e-5 if dtype == torch.float32 else 1e-12
    assert torch.allclose(lp, ref_lp, atol=atol, rtol=atol)
    assert torch.allclose(ent, ref_ent, atol=atol, rtol=atol)
    assert torch.all(lp[t == -100] == 0.0)
    assert torch.all(ent[t == -100] == 0.0)
    loss = (lp * gl).sum() + (ent * ge).sum()
    inputs = [h, w] + ([b] if b is not None else []) + ([q, c] if quad else [])
    grads = torch.autograd.grad(loss, inputs)

    h2 = h.detach().clone().requires_grad_(True)
    w2 = w.detach().clone().requires_grad_(True)
    b2 = b.detach().clone().requires_grad_(True) if b is not None else None
    q2 = q.detach().clone().requires_grad_(True) if quad else None
    c2 = c.detach().clone().requires_grad_(True) if quad else None
    rlp, rent = _ref_linear_logprob(
        h2, w2, t, bias=b2, quad_hidden=q2, c_det=c2, temperature=temperature,
        ignore_index=-100, return_entropy=True,
    )
    rloss = (rlp * gl).sum() + (rent * ge).sum()
    rinputs = [h2, w2] + ([b2] if b2 is not None else []) + ([q2, c2] if quad else [])
    rgrads = torch.autograd.grad(rloss, rinputs)
    for g, rg in zip(grads, rgrads):
        assert torch.allclose(g, rg, atol=1e-4 if dtype == torch.float32 else 1e-10,
                              rtol=1e-4 if dtype == torch.float32 else 1e-10)


def test_fused_linear_logprob_gradcheck_double():
    torch.manual_seed(9)
    N, V, D = 4, 9, 5
    t = torch.tensor([1, 2, -100, 4])
    gl = torch.randn(N, dtype=torch.float64)
    ge = torch.randn(N, dtype=torch.float64)
    gl[1] = -2.5
    ge[0] = 1.75
    for quad in (False, True):
        h = torch.randn(N, D, dtype=torch.float64, requires_grad=True)
        w = torch.randn(V, D, dtype=torch.float64, requires_grad=True)
        b = torch.randn(V, dtype=torch.float64, requires_grad=True)
        q = torch.randn(N, D, dtype=torch.float64, requires_grad=True) if quad else None
        c = torch.tensor(0.13, dtype=torch.float64, requires_grad=True) if quad else None
        if quad:
            def fn(h_, w_, b_, q_, c_):
                lp, ent = losses.fused_linear_logprob(
                    h_, w_, t, bias=b_, quad_hidden=q_, c_det=c_,
                    temperature=1.3, ignore_index=-100, return_entropy=True,
                    backend="chunked", chunk_size=3,
                )
                return (lp * gl).sum() + (ent * ge).sum()
            inputs = [h, w, b, q, c]
        else:
            def fn(h_, w_, b_):
                lp, ent = losses.fused_linear_logprob(
                    h_, w_, t, bias=b_, quad_hidden=None, c_det=None,
                    temperature=1.3, ignore_index=-100, return_entropy=True,
                    backend="chunked", chunk_size=3,
                )
                return (lp * gl).sum() + (ent * ge).sum()
            inputs = [h, w, b]
        assert torch.autograd.gradcheck(fn, inputs, eps=1e-6, atol=1e-5, rtol=1e-4)


def test_fused_linear_logprob_all_ignored_empty_and_export():
    assert losses.fused_linear_logprob is triton_ce.fused_linear_logprob
    assert hasattr(torch.ops.looped_engram, "fused_linear_logprob_fwd")
    assert hasattr(torch.ops.looped_engram, "fused_linear_logprob_bwd")
    torch.manual_seed(4)
    N, V, D = 6, 17, 5
    h = torch.randn(N, D, requires_grad=True)
    w = torch.randn(V, D, requires_grad=True)
    q = torch.randn(N, D, requires_grad=True)
    c = torch.tensor(0.05, requires_grad=True)
    b = torch.randn(V, requires_grad=True)
    t = torch.full((N,), -100, dtype=torch.long)
    lp = losses.fused_linear_logprob(
        h, w, t, bias=b, quad_hidden=q, c_det=c, temperature=2.0,
        return_entropy=True, backend="chunked",
    )
    assert torch.all(lp[0] == 0.0) and torch.all(lp[1] == 0.0)
    (lp[0].sum() + 3.0 * lp[1].sum()).backward()
    for tns in (h, w, q, c, b):
        assert tns.grad is not None and torch.all(tns.grad == 0.0)

    # N == 0
    he = torch.randn(0, D, requires_grad=True)
    te = torch.empty(0, dtype=torch.long)
    lpe, ente = losses.fused_linear_logprob(
        he, w.detach(), te, bias=b.detach(), quad_hidden=torch.randn(0, D),
        c_det=c.detach(), return_entropy=True, backend="chunked",
    )
    assert lpe.numel() == 0 and ente.numel() == 0
    with pytest.raises(RuntimeError, match="backend='triton'"):
        losses.fused_linear_logprob(
            h.detach(), w.detach(), torch.zeros(N, dtype=torch.long), backend="triton"
        )


# ===========================================================================
# 3. P1-13: abkd wiring & parity
# ===========================================================================


def test_abkd_chunked_dispatch_quad_bias_masks_and_fallback():
    torch.manual_seed(13)
    N, V, D, K = 11, 29, 6, 5
    # Student logits are a perturbed copy of the teacher logits.
    t_xt = torch.randn(N, D)
    t_wt = torch.randn(V, D)
    teacher_logits = F.linear(t_xt, t_wt)
    top = torch.topk(teacher_logits, K, dim=-1)
    top_idx = top.indices
    top_lp = F.log_softmax(teacher_logits, dim=-1).gather(-1, top_idx)
    targets = torch.randint(0, V, (N,))
    targets[0] = -100
    targets[5:7] = -100
    x = torch.randn(N, D, requires_grad=True)
    w = torch.randn(V, D, requires_grad=True)
    b = torch.randn(V, requires_grad=True)
    q = torch.randn(N, D, requires_grad=True)
    c = torch.tensor(0.06, requires_grad=True)

    def ref_total(alpha_ab, beta_ab):
        wf = w.float()
        w2 = wf * wf - (wf * wf).mean(dim=0, keepdim=True)
        logits = F.linear(x, w, b).float() + c.float() * F.linear(q, w2).float()
        valid = (targets != -100) & (targets >= 0) & (targets < V)
        ab = losses.abkd_topk_divergence(
            logits, top_idx, top_lp, alpha_ab=alpha_ab, beta_ab=beta_ab,
            temperature=1.0, return_per_token=True,
        )
        kl = (ab * valid.float()).sum() / valid.sum().clamp(min=1.0)
        ce = F.cross_entropy(logits, targets, ignore_index=-100, reduction="mean")
        return 0.7 * kl + 0.3 * ce

    kw = dict(
        targets=targets, temperature=1.0, alpha=0.7, chunk_size=4,
        kl_mode="abkd", tail_bucket=True, bias=b, quad_emb=q, c_det=c,
        abkd_alpha=0.65, abkd_beta=0.35,
    )
    tot_ch, kl_ch, ce_ch = losses.chunked_topk_kd_loss(
        x, w, top_idx, top_lp, backend="chunked", **kw
    )
    tot_tri, kl_tri, ce_tri = losses.chunked_topk_kd_loss(
        x, w, top_idx, top_lp, backend="triton", **kw
    )
    assert torch.allclose(tot_ch, tot_tri) and torch.allclose(kl_ch, kl_tri) and torch.allclose(ce_ch, ce_tri)
    ref = ref_total(0.65, 0.35)
    assert torch.allclose(tot_ch, ref, atol=1e-5, rtol=1e-5)
    tot_ch.backward()
    grads = [t.grad.clone() for t in (x, w, b, q, c)]
    for tns in (x, w, b, q, c):
        tns.grad = None
    ref.backward()
    for g, tns in zip(grads, (x, w, b, q, c)):
        assert torch.allclose(g, tns.grad, atol=2e-4, rtol=2e-4)

    # Multi-exit dispatch matches per-exit single calls (with Triton->chunked fallback).
    xm = torch.stack([x.detach().clone().requires_grad_(True), (x.detach() * 0.4).requires_grad_(True)])
    qm = torch.stack([q.detach().clone().requires_grad_(True), (q.detach() * 0.7).requires_grad_(True)])
    kw_m = dict(
        targets=targets, temperature=1.0, alpha=0.7, chunk_size=4, kl_mode="abkd",
        tail_bucket=True, bias=b.detach(), quad_embs=qm, c_det=c.detach(),
        abkd_alpha=0.65, abkd_beta=0.35,
    )
    tot_m, kl_m, ce_m = losses.chunked_topk_kd_loss_multi(
        xm, w.detach(), top_idx, top_lp, backend="triton", **kw_m
    )
    for e in range(2):
        te, kle, cee = losses.chunked_topk_kd_loss(
            xm[e], w.detach(), top_idx, top_lp, backend="chunked",
            targets=targets, temperature=1.0, alpha=0.7, chunk_size=4,
            kl_mode="abkd", tail_bucket=True, bias=b.detach(), quad_emb=qm[e],
            c_det=c.detach(), abkd_alpha=0.65, abkd_beta=0.35,
        )
        assert torch.allclose(tot_m[e], te, atol=1e-6)
        assert torch.allclose(kl_m[e], kle, atol=1e-6)
        assert torch.allclose(ce_m[e], cee, atol=1e-6)

    with pytest.raises(ValueError, match="abkd_alpha"):
        losses.chunked_topk_kd_loss(
            x.detach(), w.detach(), top_idx, top_lp, targets=targets,
            temperature=1.0, kl_mode="abkd", abkd_alpha=0.0, abkd_beta=0.3,
        )
    with pytest.raises(ValueError, match="abkd"):
        losses.chunked_topk_kd_loss(
            x.detach(), w.detach(), top_idx, top_lp, targets=targets,
            temperature=1.0, kl_mode="abkd", abkd_beta=-0.1,
        )


def test_abkd_train_kd_cli_and_self_distill_multi_source():
    a0 = train_kd.parse_args([])
    assert a0.abkd_alpha == 0.7 and a0.abkd_beta == 0.3
    a1 = train_kd.parse_args(
        ["--kl-mode", "abkd", "--abkd-alpha", "0.6", "--abkd-beta", "0.4"]
    )
    assert a1.kl_mode == "abkd" and a1.abkd_alpha == 0.6 and a1.abkd_beta == 0.4
    with pytest.raises(ValueError, match="abkd"):
        train_kd.train_kd(
            train_kd.parse_args(
                ["--kl-mode", "abkd", "--abkd-alpha", "0.0", "--synthetic", "--device", "cpu"]
            ),
            student_overrides=_tiny_student_overrides(64),
        )
    src = _read_src("train_kd.py")
    assert 'choices=["forward", "skew", "reverse", "jsd", "abkd"]' in src
    assert "--abkd-alpha" in src and "--abkd-beta" in src
    assert "abkd_alpha=abkd_alpha," in src and "abkd_beta=abkd_beta," in src
    # Self-distill loop must route early exits through the multi-exit entry point.
    sd_idx = src.index("if self_distill_weight > 0.0 and len(h_exits) > 1:")
    mr_idx = src.index("# B4: optional detached monotonic margin-rank loss", sd_idx)
    sd_block = src[sd_idx:mr_idx]
    assert "chunked_topk_kd_loss_multi(" in sd_block
    assert "chunked_topk_kd_loss(" not in sd_block
    assert "early_h = torch.stack(" in sd_block


# ===========================================================================
# 4. train_kd Stage 2.5 / P1-11 / P1-26
# ===========================================================================


def test_train_kd_rejects_conflicting_sft_and_offline_flags(tmp_path):
    with pytest.raises(SystemExit):
        train_kd.parse_args(
            ["--sft-data", str(tmp_path / "a.jsonl"), "--teacher-logits-dir", str(tmp_path / "d")]
        )
    args = train_kd.parse_args(["--sft-data", str(tmp_path / "a.jsonl"), "--device", "cpu"])
    args.teacher_logits_dir = str(tmp_path / "d")
    with pytest.raises(ValueError, match="Cannot specify both --sft-data and --teacher-logits-dir"):
        train_kd.train_kd(args, student_overrides=_tiny_student_overrides(64))


def test_train_kd_masked_probe_flags_and_abkd_dispatch(tmp_path, monkeypatch, capsys):
    vocab = 64
    tok = _WordTokenizer(vocab_size=vocab)
    records = [
        {
            "messages": [
                {"role": "user", "content": "what is six times seven"},
                {"role": "assistant", "content": "six times seven equals forty two"},
            ]
        },
        {
            "messages": [
                {"role": "user", "content": "say hello now"},
                {"role": "assistant", "content": "hello there friend"},
            ]
        },
    ]
    sft_jsonl = tmp_path / "sft.jsonl"
    with sft_jsonl.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec) + "\n")

    seq_len, batch_size, grad_accum = 16, 2, 2
    # Compute the exact supervised tokens/step the probe will see.
    probe_stream = train_sft.PackedSFTStream(
        tokenizer=tok,
        seq_len=seq_len,
        batch_size=batch_size,
        jsonl_path=str(sft_jsonl),
        seed=42,
        prefetch_batches=0,
        assistant_only=True,
        pad_multiple=8,
        bucket_window_mult=1,
    )
    real_per_step = 0
    for _ in range(grad_accum):
        _, y_b = probe_stream.next_batch()
        real_per_step += int((y_b != -100).sum())
    probe_stream.close()
    assert real_per_step > 0
    max_tokens = real_per_step * 3
    padded_steps = max(1, max_tokens // (batch_size * grad_accum * seq_len))
    assert padded_steps < 3

    captured_opt: dict = {}
    orig_build_optimizer = train_kd.build_optimizer

    @functools.wraps(orig_build_optimizer)
    def spy_build_optimizer(*a, **kw):
        captured_opt.update(kw)
        return orig_build_optimizer(*a, **kw)

    monkeypatch.setattr(train_kd, "build_optimizer", spy_build_optimizer)

    captured_stream: dict = {}
    orig_stream = train_kd.PackedSFTStream

    class _SpyStream(orig_stream):
        def __init__(self, *a, **kw):
            captured_stream.update(kw)
            super().__init__(*a, **kw)

    monkeypatch.setattr(train_kd, "PackedSFTStream", _SpyStream)

    kd_calls: list[tuple[str, dict]] = []
    for fn_name in ("chunked_topk_kd_loss", "chunked_topk_kd_loss_multi"):
        orig = getattr(train_kd, fn_name)

        @functools.wraps(orig)
        def _spy(*a, _name=fn_name, _orig=orig, **kw):
            kd_calls.append((_name, dict(kw)))
            return _orig(*a, **kw)

        monkeypatch.setattr(train_kd, fn_name, _spy)

    out_dir = tmp_path / "kd_probe"
    probe_flags = [
            "--variant", "looped_50m",
            "--sft-data", str(sft_jsonl),
            "--out-dir", str(out_dir),
            "--device", "cpu",
            "--dtype", "fp32",
            "--no-compile",
            "--no-fused-ops",
            "--ce-backend", "chunked",
            "--seq-len", str(seq_len),
            "--batch-size", str(batch_size),
            "--grad-accum", str(grad_accum),
            "--max-tokens", str(max_tokens),
            "--top-k", "4",
            "--temperature", "1.0",
            "--alpha", "0.7",
            "--kl-mode", "abkd",
            "--abkd-alpha", "0.6",
            "--abkd-beta", "0.4",
            "--ce-chunk-size", "8",
            "--teacher-chunk-size", "8",
            "--optimizer", "adamw",
            "--lr", "1e-3",
            "--log-every", "1",
            "--eval-every", "0",
            "--save-every", "0",
            "--prefetch-batches", "0",
            "--embed-lr-mult", "0.15",
            "--engram-ple-lr-mult", "0.1",
            "--pad-multiple", "8",
            "--bucket-window-mult", "1",
            "--check-finite-grads",
    ]
    args = train_kd.parse_args(probe_flags)
    teacher = _TinyTeacher(vocab_size=vocab, d_model=16)
    res = train_kd.train_kd(
        args,
        teacher_model=teacher,
        student_overrides=_tiny_student_overrides(vocab),
        tokenizer=tok,
    )
    out = capsys.readouterr().out
    assert "masked-mode real-token probe" in out
    assert re.search(r"total_steps=3\b", out), out
    assert res["steps"] == 3
    assert len(res["loss_history"]) == 3
    assert all(math.isfinite(float(v)) for v in res["loss_history"])
    ckpt = torch.load(Path(res["final_checkpoint"]), map_location="cpu", weights_only=False)
    assert ckpt["total_steps"] == 3
    assert ckpt["max_tokens"] == max_tokens
    assert captured_opt.get("embed_lr_mult") == pytest.approx(0.15)
    assert captured_opt.get("engram_ple_lr_mult") == pytest.approx(0.1)
    assert captured_stream.get("pad_multiple") == 8
    assert captured_stream.get("bucket_window_mult") == 1
    assert captured_stream.get("prefetch_batches") == 0
    assert kd_calls, "KD loss dispatched at least once"
    assert all(kw.get("kl_mode") == "abkd" for _, kw in kd_calls)
    assert all(kw.get("abkd_alpha") == pytest.approx(0.6) for _, kw in kd_calls)
    assert all(kw.get("abkd_beta") == pytest.approx(0.4) for _, kw in kd_calls)

    # Masked-mode resume reuses the persisted total_steps/max_tokens without probing.
    args_resume = train_kd.parse_args(probe_flags + ["--resume", "auto"])
    res_resume = train_kd.train_kd(
        args_resume,
        teacher_model=_TinyTeacher(vocab_size=vocab, d_model=16),
        student_overrides=_tiny_student_overrides(vocab),
        tokenizer=tok,
    )
    out_resume = capsys.readouterr().out
    assert res_resume["steps"] == 3
    assert "resuming saved step budget" in out_resume
    assert "masked-mode real-token probe" not in out_resume

    # --max-steps always wins and skips probing.
    kd_calls.clear()
    out_dir2 = tmp_path / "kd_max_steps"
    args2 = train_kd.parse_args(
        [
            "--variant", "looped_50m",
            "--sft-data", str(sft_jsonl),
            "--out-dir", str(out_dir2),
            "--device", "cpu",
            "--dtype", "fp32",
            "--no-compile",
            "--no-fused-ops",
            "--ce-backend", "chunked",
            "--seq-len", str(seq_len),
            "--batch-size", str(batch_size),
            "--grad-accum", "1",
            "--max-steps", "1",
            "--min-loops", "3",
            "--max-loops", "3",
            "--self-distill-weight", "0.1",
            "--self-distill-top-k", "4",
            "--top-k", "4",
            "--temperature", "1.0",
            "--ce-chunk-size", "8",
            "--teacher-chunk-size", "8",
            "--optimizer", "adamw",
            "--lr", "1e-3",
            "--log-every", "1",
            "--eval-every", "0",
            "--save-every", "0",
            "--prefetch-batches", "0",
            "--check-finite-grads",
        ]
    )
    res2 = train_kd.train_kd(
        args2,
        teacher_model=_TinyTeacher(vocab_size=vocab, d_model=16),
        student_overrides=_tiny_student_overrides(vocab),
        tokenizer=tok,
    )
    out2 = capsys.readouterr().out
    assert res2["steps"] == 1
    assert "masked-mode real-token probe" not in out2
    # Self-distill loop routes early exits through chunked_topk_kd_loss_multi
    # (alpha=1.0 pure KL, E=2 early exits at fixed R=3).
    assert any(
        name == "chunked_topk_kd_loss_multi" and kw.get("alpha") == 1.0
        for name, kw in kd_calls
    ), kd_calls


def test_train_kd_gkd_budget_formula_source():
    src = _read_src("train_kd.py")
    assert "batch({args.batch_size}) *" in src
    assert "grad_accum({args.grad_accum}) * gkd_max_new_tokens({gkd_max_new_tokens})" in src
    assert "int(args.batch_size) * int(args.grad_accum) * max(1, int(gkd_max_new_tokens))" in src
    # --max-steps and real-token probe are present.
    assert '"--max-steps"' in src
    assert "masked-mode real-token probe" in src
    assert 'prefetched_mbs = [_next_mb() for _ in range(args.grad_accum)]' in src


# ===========================================================================
# 5. logit_shards force_explicit_targets
# ===========================================================================


def test_logit_shards_force_explicit_targets_and_mixed_concat(tmp_path):
    S, T, K, V = 2, 8, 4, 32
    tokens = np.arange(S * (T + 1), dtype=np.int32).reshape(S, T + 1)
    uniformly_shifted = tokens[:, :-1] + 1
    np.testing.assert_array_equal(tokens[:, 1:], uniformly_shifted)
    top_ids = np.zeros((S, T, K), dtype=np.int32)
    top_lp = np.zeros((S, T, K), dtype=np.float16)

    # Default behavior still auto-compacts uniform rows to non-explicit.
    p_compact = tmp_path / "compact.logits.zst"
    hdr_c, _, _ = ls.write_logit_shard(
        p_compact, teacher="t", vocab_size=V, stride=1,
        tokens=tokens, topk_ids=top_ids, topk_logprobs=top_lp,
    )
    assert hdr_c.explicit_targets is False
    rd_c = ls.read_logit_shard(p_compact)
    assert np.array_equal(rd_c.input_ids, tokens[:, :-1])
    assert np.array_equal(rd_c.target_ids, tokens[:, 1:])

    # tokens= path with force_explicit_targets stays explicit even when uniform.
    p_tok = tmp_path / "forced_tokens.logits.zst"
    hdr_t, _, _ = ls.write_logit_shard(
        p_tok, teacher="t", vocab_size=V, stride=1,
        tokens=tokens, topk_ids=top_ids, topk_logprobs=top_lp,
        force_explicit_targets=True,
    )
    assert hdr_t.explicit_targets is True
    rd_t = ls.read_logit_shard(p_tok)
    assert np.array_equal(rd_t.input_ids, tokens[:, :-1])
    assert np.array_equal(rd_t.target_ids, tokens[:, 1:])

    # input_ids/target_ids path with force_explicit_targets.
    p_pair = tmp_path / "forced_pair.logits.zst"
    hdr_p, _, _ = ls.write_logit_shard(
        p_pair, teacher="t", vocab_size=V, stride=1,
        input_ids=tokens[:, :-1], target_ids=tokens[:, 1:],
        topk_ids=top_ids, topk_logprobs=top_lp,
        force_explicit_targets=True,
    )
    assert hdr_p.explicit_targets is True
    assert np.array_equal(ls.read_logit_shard(p_pair).target_ids, tokens[:, 1:])

    # AsyncLogitShardWriter submit path threads the flag.
    p_async = tmp_path / "forced_async.logits.zst"
    with ls.AsyncLogitShardWriter(max_pending=1) as writer:
        writer.submit(
            p_async, teacher="t", vocab_size=V, stride=1,
            tokens=tokens, topk_ids=top_ids, topk_logprobs=top_lp,
            force_explicit_targets=True,
        )
        writer.flush()
    assert ls.read_logit_shard_header(p_async).explicit_targets is True

    # Mixed directory: uniform forced-explicit + masked explicit concatenate cleanly.
    mix_dir = tmp_path / "mixed"
    mix_dir.mkdir()
    ls.write_logit_shard(
        mix_dir / "s0.logits.zst", teacher="t", vocab_size=V, stride=1,
        tokens=tokens, topk_ids=top_ids, topk_logprobs=top_lp,
        force_explicit_targets=True,
    )
    masked_tgt = np.full((S, T), -100, dtype=np.int32)
    masked_tgt[:, 3:6] = 5
    nas = np.arange(S * T, dtype=np.int32).reshape(S, T)
    ls.write_logit_shard(
        mix_dir / "s1.logits.zst", teacher="t", vocab_size=V, stride=1,
        input_ids=nas, target_ids=masked_tgt,
        topk_ids=top_ids, topk_logprobs=top_lp,
        force_explicit_targets=True,
    )
    ds = ls.OfflineLogitShardDataset(
        mix_dir, batch_size=2, seq_len=T, shuffle_shards=False, prefetch_batches=0
    )
    try:
        assert ds.explicit_targets is True
        batches = []
        for _ in range(2):
            xb, yb, ti, tl, km = ds.next_batch()[:5]
            assert tuple(xb.shape) == (2, T)
            batches.append((yb.clone(), km.clone()))
        # One batch is the uniform explicit shard, the other is the masked shard.
        assert any(torch.equal(yb, torch.from_numpy(tokens[:, 1:].astype(np.int64))) for yb, _ in batches)
        assert any(torch.equal(yb, torch.from_numpy(masked_tgt.astype(np.int64))) for yb, _ in batches)
        for yb, km in batches:
            assert torch.equal(km, yb != -100)
    finally:
        ds.close()


# ===========================================================================
# 6. extract_teacher_logits --sft-jsonl producer
# ===========================================================================


def _make_sft_jsonl(path: Path) -> list[dict]:
    recs = [
        {
            "messages": [
                {"role": "user", "content": "add two numbers"},
                {"role": "assistant", "content": "the answer is four"},
            ]
        },
        {
            "messages": [
                {"role": "user", "content": "say hi"},
                {"role": "assistant", "content": "hello world now"},
            ]
        },
        {
            "messages": [
                {"role": "user", "content": "short"},
                {"role": "assistant", "content": "reply text"},
            ]
        },
    ]
    with path.open("w", encoding="utf-8") as fh:
        for rec in recs:
            fh.write(json.dumps(rec) + "\n")
    return recs


class _CountingExtractor:
    """Deterministic CPU extractor for resume / round-trip tests."""

    def __init__(self) -> None:
        self.calls = 0
        self.seen_targets: list[np.ndarray] = []

    def extract_batch(
        self, input_ids, *, top_k=16, stride=1, target_ids=None,
        force_include_gold=False, return_logz=False, logz_temperature=1.0,
    ):
        self.calls += 1
        B, T = input_ids.shape
        ids = np.tile(np.arange(top_k, dtype=np.int32), (B, T, 1))
        lp = np.full((B, T, top_k), -0.9, dtype=np.float16)
        if target_ids is not None:
            self.seen_targets.append(np.array(target_ids, copy=True))
        return ids, lp

    def close(self) -> None:
        return None


def test_extract_sft_jsonl_record_encoding_and_shard_roundtrip(tmp_path):
    tok = _WordTokenizer(vocab_size=64)
    jsonl = tmp_path / "mini.jsonl"
    recs = _make_sft_jsonl(jsonl)
    seq_len, pad_id = 16, 0

    # encode_sft_record -> right-padded x and assistant-masked targets.
    ids, mask = train_sft.encode_sft_record(recs[0], tok, assistant_only=True)
    xr, yr = etl.sft_record_to_xy(
        recs[0], tok, seq_len, assistant_only=True, ignore_index=-100,
        pad_id=pad_id, vocab_size=64,
    )
    assert xr.shape == (seq_len,) and yr.shape == (seq_len,)
    assert xr.dtype == np.int32 and yr.dtype == np.int32
    assert xr[: len(ids)].tolist() == [int(t) for t in ids]
    assert np.all(xr[len(ids):] == pad_id)
    n_t = min(len(ids) - 1, seq_len)
    expected_y = np.full(seq_len, -100, dtype=np.int32)
    for t in range(n_t):
        if mask[t + 1]:
            expected_y[t] = ids[t + 1]
    assert np.array_equal(yr, expected_y)
    assert int((yr != -100).sum()) > 0
    assert int((yr != -100).sum()) < int((xr > 0).sum() or 1) + 100

    # Full synthetic shard extraction with a tiny HF teacher on CPU.
    teacher = _TinyTeacher(vocab_size=64, d_model=8).eval()
    extractor = etl.HFChunkedExtractor(
        teacher, teacher_dtype="fp32", device="cpu", lm_head_chunk_size=8
    )
    out_dir = tmp_path / "sft_shards"
    top_k = 4
    summary = etl.extract_shards(
        extractor,
        [],
        out_dir,
        teacher="tiny",
        vocab_size=64,
        seq_len=seq_len,
        batch_size=2,
        top_k=top_k,
        stride=1,
        force_include_gold=True,
        store_logz=False,
        resume=False,
        sft_jsonl=jsonl,
        sft_tokenizer=tok,
        sft_seqs_per_shard=2,
        sft_assistant_only=True,
    )
    assert summary["written_shards"] == 2
    assert summary["total_tokens"] == 3 * seq_len
    shard_paths = ls.discover_logit_shards(out_dir)
    assert len(shard_paths) == 2
    all_x = []
    all_y = []
    all_ids = []
    for sp in shard_paths:
        data = ls.read_logit_shard(sp, validate_values=True)
        assert data.header.explicit_targets is True
        assert data.header.stride == 1
        assert data.header.seq_len == seq_len
        assert data.header.top_k == top_k
        assert data.topk_ids.shape[1:] == (seq_len, top_k)
        all_x.append(data.input_ids)
        all_y.append(data.target_ids)
        all_ids.append(data.topk_ids)
    x_cat = np.concatenate(all_x, axis=0)
    y_cat = np.concatenate(all_y, axis=0)
    ids_cat = np.concatenate(all_ids, axis=0)
    exp_x, exp_y = [], []
    for rec in recs:
        ex, ey = etl.sft_record_to_xy(
            rec, tok, seq_len, assistant_only=True, ignore_index=-100,
            pad_id=pad_id, vocab_size=64,
        )
        exp_x.append(ex)
        exp_y.append(ey)
    assert np.array_equal(x_cat, np.stack(exp_x))
    assert np.array_equal(y_cat, np.stack(exp_y))
    # force_include_gold: every supervised gold token is present in top-K.
    sup = y_cat != -100
    assert int(sup.sum()) > 0
    assert all(
        int(y_cat[b, t]) in ids_cat[b, t].tolist()
        for b, t in zip(*np.nonzero(sup))
    )

    # OfflineLogitShardDataset consumes explicit-target shards with kl_mask == supervised.
    ds = ls.OfflineLogitShardDataset(
        out_dir, batch_size=1, seq_len=seq_len, shuffle_shards=False, prefetch_batches=0
    )
    try:
        assert ds.explicit_targets is True
        assert ds.stride == 1
        seen_rows = 0
        for _ in range(3):
            batch = ds.next_batch()
            xb, yb, ti, tl, km = batch[:5]
            nrows = xb.shape[0]
            seen_rows += nrows
            for r in range(nrows):
                assert torch.equal(km[r], yb[r] != -100)
        assert seen_rows == 3
    finally:
        ds.close()

    # Resume skips existing shards without calling the extractor.
    ex_resume = _CountingExtractor()
    summary2 = etl.extract_shards(
        ex_resume, [], out_dir, teacher="tiny", vocab_size=64, seq_len=seq_len,
        batch_size=2, top_k=top_k, stride=1, force_include_gold=True,
        store_logz=False, resume=True, sft_jsonl=jsonl, sft_tokenizer=tok,
        sft_seqs_per_shard=2, sft_assistant_only=True,
    )
    assert summary2["written_shards"] == 0
    assert summary2["skipped_shards"] == 2
    assert ex_resume.calls == 0

    # stride=2 is rejected in sft-jsonl mode.
    with pytest.raises(ValueError, match="stride=1"):
        etl.extract_shards(
            _CountingExtractor(), [], tmp_path / "bad_out", teacher="tiny",
            vocab_size=64, seq_len=seq_len, stride=2, sft_jsonl=jsonl,
            sft_tokenizer=tok, force_include_gold=False, store_logz=False,
        )


def test_extract_sft_jsonl_main_cli_roundtrip(tmp_path, monkeypatch):
    tok = _WordTokenizer(vocab_size=64)
    jsonl = tmp_path / "mini.jsonl"
    _make_sft_jsonl(jsonl)
    out_dir = tmp_path / "cli_out"
    seen: dict = {}

    class _FakeHFExtractor:
        def __init__(self, model, **kwargs):
            seen["init"] = dict(kwargs, model=model)
            self.extract_batch_calls = 0

        def extract_batch(
            self, input_ids, *, top_k=16, stride=1, target_ids=None,
            force_include_gold=False, return_logz=False, logz_temperature=1.0,
        ):
            self.extract_batch_calls += 1
            seen["target_ids"] = np.array(target_ids, copy=True)
            seen["force_include_gold"] = bool(force_include_gold)
            B, T = input_ids.shape
            ids = np.tile(np.arange(top_k, dtype=np.int32), (B, T, 1))
            lp = np.full((B, T, top_k), -0.5, dtype=np.float16)
            return ids, lp

        def close(self):
            return None

    monkeypatch.setattr(etl, "HFChunkedExtractor", _FakeHFExtractor)
    monkeypatch.setattr(tokenizer_utils, "load_qwen_tokenizer", lambda *a, **kw: tok)

    etl.main(
        [
            "--backend", "hf",
            "--model", "tiny-model",
            "--sft-jsonl", str(jsonl),
            "--out-dir", str(out_dir),
            "--seq-len", "512",
            "--vocab-size", "64",
            "--top-k", "4",
            "--no-store-logz",
            "--no-resume",
        ]
    )
    shard_path = out_dir / "mini_000000.logits.zst"
    assert shard_path.is_file()
    hdr = ls.read_logit_shard_header(shard_path)
    assert hdr.explicit_targets is True
    assert hdr.stride == 1
    assert hdr.seq_len == 512
    assert hdr.top_k == 4
    seen_t = seen["target_ids"]
    assert seen_t.shape == (3, 512)
    assert int((seen_t == -100).sum()) > 0
    assert bool((seen_t != -100).any())
    assert seen["force_include_gold"] is True
    data = ls.read_logit_shard(shard_path)
    assert data.input_ids.shape == (3, 512)
    assert np.array_equal(data.target_ids, seen_t)
    # Padded tails are -100 in targets.
    assert np.all(data.target_ids[:, -4:] == -100)

    with pytest.raises(ValueError, match="stride 1"):
        etl.main(
            [
                "--backend", "hf",
                "--model", "tiny-model",
                "--sft-jsonl", str(jsonl),
                "--out-dir", str(tmp_path / "bad"),
                "--stride", "2",
                "--no-store-logz",
                "--no-resume",
            ]
        )
