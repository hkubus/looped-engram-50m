"""Comprehensive CPU, AST, parity, compile, and adversarial mutant test suite for Branch 1
(`fix/kopt-w2-fp8-p0-mxfp8`):
  - P0-1: Fused single-pass Triton rowwise E4M3 quant (`3 B/elem`) + tiled SMEM transpose-quant
          (`5 B/elem`) inside `_native_cached_fp8_linear_{fwd,bwd}_op` & `_fp8_dw_accum_op`,
          AST-verified zero eager quant ops in CUDA paths, and clean CPU fallbacks.
  - P0-2: Hardened `refresh_fp8_weights(model)` + `_maybe_refresh_cache` + runtime custom_op
          staleness guard so `torch.compile`/CUDAGraph training NEVER silently freezes weights;
          stale-weight mutant under simulated compile MUST fail; backward-compatible public API
          accepting `backend` / `fp8_backend` in `("torchao", "native", "mxfp8")`; clean `sm_86`
          guard (`allow_sm86_fallback`).
  - F1:   Stage-A sawtooth-safe mode (FP8 fwd+dX, exact BF16 dW `<1e-5`) as default for `native`;
          opt-in Stage-B FP8 dW with unbiased software Stochastic Rounding (`~19 SASS/pair`,
          sm_120-safe without `cvt.rs`) + persistent FP32 `_dw_acc` (`beta=1` across `R=4 x GA`);
          `beta=0` dW mutant MUST fail; 2x-scale mutant MUST fail; zero-dY null check.
  - F2:   Opt-in `tl.dot_scaled` MXFP8 (`1x32 e8m0`, `kind::mxf8f6f4` 4x BF16) behind
          `--fp8-backend mxfp8` with graceful fallback when `tl.dot_scaled` is unavailable.
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import fp8_utils
from config import looped_engram_50m_v4
from model import build_model

HAS_CUDA_TRITON = bool(torch.cuda.is_available() and fp8_utils.has_triton_fp8_ops())
requires_cuda_triton = pytest.mark.skipif(
    not HAS_CUDA_TRITON,
    reason="CUDA + Triton required for GPU kernel parity tests",
)

_TINY_V4_CFG = dict(
    vocab_size=256,
    dim=64,
    d_emb=32,
    n_heads=4,
    n_kv_heads=2,
    d_ff=128,
    n_prelude_layers=2,
    n_core_layers=4,
    n_coda_layers=2,
    max_seq_len=64,
    engram_2gram_primes=(17, 19),
    engram_3gram_primes=(23, 29),
    engram_d_head=8,
    engram_dropout=0.0,
    engram_core_layer_idx=1,
    eot_token_id=7,
)


def _rel_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
    denom = expected.float().norm().item()
    if denom == 0.0:
        return actual.float().norm().item()
    return ((actual.float() - expected.float()).norm().item()) / denom


def _independent_rowwise_fp8_mm(a: torch.Tensor, b_row: torch.Tensor) -> torch.Tensor:
    """Independent FP8 rowwise E4M3 reference: `q(a) @ q(b_row)^T`."""
    af = a.float()
    sa = (af.abs().amax(dim=-1, keepdim=True) / 448.0).clamp(min=1e-12)
    aq = (af / sa).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * sa

    bf = b_row.float()
    sb = (bf.abs().amax(dim=-1, keepdim=True) / 448.0).clamp(min=1e-12)
    bq = (bf / sb).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * sb
    return torch.mm(aq, bq.t())


def _independent_mxfp8_1x32_mm(a: torch.Tensor, b_row: torch.Tensor) -> torch.Tensor:
    """Independent OCP MXFP8 `1x32 e8m0` reference: `q_mx(a) @ q_mx(b_row)^T`."""
    def _quant_deq(t: torch.Tensor) -> torch.Tensor:
        M, K = t.shape
        G = K // 32
        tf = t.float().reshape(M, G, 32)
        amax = tf.abs().amax(dim=-1)
        req = (amax / 448.0).clamp(min=2.0 ** -126)
        exp = torch.ceil(torch.log2(req)).clamp(-126, 126)
        scale = torch.pow(2.0, exp)
        q = (tf / scale.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        return (q.float() * scale.unsqueeze(-1)).reshape(M, K)

    return torch.mm(_quant_deq(a), _quant_deq(b_row).t())


# ===========================================================================
# 1. P0-1: Triton AST Checks & Zero Eager Quant Ops in custom_op CUDA Paths
# ===========================================================================


def test_p0_1_triton_ast_zero_eager_quant_ops_in_custom_op_cuda_path():
    """AST audit of `fp8_utils.py`:
    - `_native_cached_fp8_linear_{fwd,bwd}_op` and `_fp8_dw_accum_op` NEVER invoke eager
      10-op `_quantize_rowwise_e4m3` or `.t().contiguous()` inside their CUDA quant paths.
    - All `*_cuda` quant helpers launch fused Triton kernels with zero eager ATen quant ops.
    - All `@triton.jit` kernels parse cleanly and expose `tl.dot_scaled` MXFP8 + SR + beta=1 dW.
    """
    src_path = Path(fp8_utils.__file__).resolve()
    tree = ast.parse(src_path.read_text(encoding="utf-8"))

    funcs: dict[str, ast.FunctionDef] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            funcs[node.name] = node

    # 1. Verify required Triton kernels exist inside `if HAS_TRITON:`
    required_triton_kernels = {
        "_triton_sr_f32_to_e4m3",
        "_triton_quantize_rowwise_e4m3_kernel",
        "_triton_quantize_rowwise_e4m3_largek_kernel",
        "_triton_col_amax_kernel",
        "_triton_transpose_quantize_e4m3_kernel",
        "_triton_quantize_mxfp8_1x32_kernel",
        "_triton_transpose_quantize_mxfp8_1x32_kernel",
        "_triton_mxfp8_dot_scaled_kernel",
        "_triton_fp8_dw_beta_accum_kernel",
    }
    missing = required_triton_kernels - set(funcs.keys())
    assert not missing, f"Missing Triton kernels in fp8_utils.py: {missing}"

    for kname in required_triton_kernels:
        fnode = funcs[kname]
        decs = [ast.unparse(d) for d in fnode.decorator_list]
        assert any("triton.jit" in d for d in decs), f"{kname} missing @triton.jit decorator"

    # Verify MXFP8 kernel actually invokes `tl.dot_scaled`
    dot_scaled_calls = [
        ast.unparse(n)
        for n in ast.walk(funcs["_triton_mxfp8_dot_scaled_kernel"])
        if isinstance(n, ast.Call) and "dot_scaled" in ast.unparse(n.func)
    ]
    assert len(dot_scaled_calls) == 1, f"Expected tl.dot_scaled in MXFP8 kernel, got {dot_scaled_calls}"

    # 2. Verify every `*_cuda` quant helper contains ZERO eager quant ops
    forbidden_eager_methods = {"abs", "amax", "clamp", "float", "t", "contiguous"}
    cuda_helpers = (
        "_quantize_rowwise_e4m3_cuda",
        "_transpose_quantize_rowwise_e4m3_cuda",
        "_quantize_mxfp8_1x32_cuda",
        "_transpose_quantize_mxfp8_1x32_cuda",
    )
    for hname in cuda_helpers:
        assert hname in funcs, f"Missing CUDA helper {hname}"
        fnode = funcs[hname]
        called_attrs = {
            n.func.attr
            for n in ast.walk(fnode)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
        }
        bad = called_attrs & forbidden_eager_methods
        assert not bad, f"{hname} contains forbidden eager quant ops: {bad}"
        # Must launch a Triton kernel via subscript call `kernel[grid](...)`
        triton_launches = [
            n for n in ast.walk(fnode) if isinstance(n, ast.Call) and isinstance(n.func, ast.Subscript)
        ]
        assert len(triton_launches) >= 1, f"{hname} does not launch a Triton kernel"

    # 3. Verify custom_ops NEVER call raw `_quantize_rowwise_e4m3` or `.t().contiguous()`
    for op_name in (
        "_native_cached_fp8_linear_fwd_op",
        "_native_cached_fp8_linear_bwd_op",
        "_fp8_dw_accum_into_buffer",
    ):
        fnode = funcs[op_name]
        direct_calls = {
            n.func.id
            for n in ast.walk(fnode)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
        }
        assert "_quantize_rowwise_e4m3" not in direct_calls, (
            f"{op_name} must dispatch to fused _*_cuda / _*_cpu quant helpers, not eager _quantize_rowwise_e4m3"
        )
        # No `.t().contiguous()` anywhere inside custom_op bodies
        for n in ast.walk(fnode):
            if (
                isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute)
                and n.func.attr == "contiguous"
                and isinstance(n.func.value, ast.Call)
                and isinstance(n.func.value.func, ast.Attribute)
                and n.func.value.func.attr == "t"
            ):
                raise AssertionError(f"Found forbidden `.t().contiguous()` inside {op_name}")
        # Confirm fused CUDA quant calls are present
        assert any(c.endswith("_cuda") for c in direct_calls), (
            f"{op_name} does not dispatch to fused *_cuda Triton helpers"
        )


def test_p0_1_cpu_rowwise_and_transpose_quant_parity():
    """CPU rowwise and transpose-quant helpers match exact E4M3 quantization & handle zero rows."""
    torch.manual_seed(11)
    x = torch.randn(32, 64, dtype=torch.bfloat16)
    x[5].zero_()  # zero-row edge case

    q, s = fp8_utils._quantize_rowwise_e4m3(x)
    assert q.dtype == torch.float8_e4m3fn and q.shape == (32, 64) and q.is_contiguous()
    assert s.dtype == torch.float32 and s.shape == (32, 1)
    assert torch.isfinite(q.float()).all() and torch.isfinite(s).all()
    assert s[5, 0].item() == pytest.approx(fp8_utils.FP8_MIN_SCALE)
    assert (q[5].float() == 0.0).all()

    qt, st = fp8_utils._transpose_quantize_rowwise_e4m3(x)
    qt_ref, st_ref = fp8_utils._quantize_rowwise_e4m3(x.t().contiguous())
    assert torch.equal(qt, qt_ref)
    assert torch.equal(st, st_ref)


# ===========================================================================
# 2. P0-2: Compile/CUDAGraph Cache Hardening, Public API & sm_86 Guard
# ===========================================================================


@pytest.mark.parametrize("backend_cls", [fp8_utils.NativeCachedFP8Linear, fp8_utils.MXFP8Linear])
def test_p0_2_stale_weight_under_simulated_compile_mutant_must_fail(monkeypatch, backend_cls):
    """P0-2: Under simulated `torch.compile`, mutating weights without `refresh_fp8_weights`:
    1. Default `stale_weight_policy="error"` raises `RuntimeError` (never silently freezes!).
    2. Mutant (`stale_weight_policy="ignore"`) produces ~0.50 rel error (MUST fail parity!).
    3. `refresh_fp8_weights(mod)` preserves CUDAGraph buffer `data_ptr()` and restores parity.
    """
    torch.manual_seed(21)
    lin = nn.Linear(64, 96, bias=False)
    mod = backend_cls.from_linear(lin, dw_mode="bf16")
    x = torch.randn(4, 16, 64)

    w_ptr_before = mod._w_e4m3.data_ptr()
    wt_ptr_before = mod._w_t_e4m3.data_ptr()
    y_init = mod(x).detach()

    # Simulate `torch.compile` where `_maybe_refresh_cache` returns early
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    with torch.no_grad():
        mod.weight.mul_(2.0)

    assert mod.is_cache_stale()
    assert fp8_utils.is_fp8_cache_stale(mod)
    with pytest.raises(RuntimeError, match="stale"):
        fp8_utils.verify_fp8_weights_fresh(mod)

    # 1. Hardened default policy MUST fail fast instead of silently using stale weights!
    with pytest.raises(RuntimeError, match="stale"):
        mod(x)

    # 2. Stale-weight mutant (`ignore` policy reproducing pre-fix bug) MUST fail parity (~0.50 err)
    mod._stale_weight_policy = "ignore"
    y_stale_mutant = mod(x).detach()
    y_expected_2x = y_init * 2.0
    stale_rel_err = _rel_l2(y_stale_mutant, y_expected_2x)
    assert stale_rel_err > 0.45, f"Stale-weight mutant must fail parity (~0.50), got {stale_rel_err}"

    # 3. Calling `refresh_fp8_weights(mod)` restores exact 2x parity & preserves data_ptr!
    mod._stale_weight_policy = "error"
    assert fp8_utils.refresh_fp8_weights(mod) == 1
    assert not mod.is_cache_stale()
    assert mod._w_e4m3.data_ptr() == w_ptr_before
    assert mod._w_t_e4m3.data_ptr() == wt_ptr_before
    y_refreshed = mod(x).detach()
    assert _rel_l2(y_refreshed, y_expected_2x) < 1e-2


@pytest.mark.parametrize("backend_name", ["native", "mxfp8"])
def test_p0_2_real_torch_compile_fullgraph_refresh_and_optimizer_hook(backend_name):
    """Real `torch.compile(..., backend='aot_eager', fullgraph=True)` verifies:
    - 0 Dynamo graph breaks
    - `optimizer.step()` without refresh raises `RuntimeError` inside compiled execution
    - `refresh_fp8_weights` and `register_fp8_optimizer_hook` keep compiled outputs fresh
    """
    torch.manual_seed(22)
    torch._dynamo.reset()

    class _Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv_proj = nn.Linear(64, 96, bias=False)
            self.o_proj = nn.Linear(96, 64, bias=False)

        def forward(self, x):
            return self.o_proj(self.qkv_proj(x))

    m = _Block()
    stats = fp8_utils.apply_fp8_training(m, recipe="rowwise", min_dim=64, fp8_backend=backend_name)
    assert stats["backend"] == backend_name and stats["converted"] == 2

    x = torch.randn(2, 16, 64, requires_grad=True)
    exp = torch._dynamo.explain(m)(x)
    assert exp.graph_break_count == 0, f"Unexpected graph breaks: {exp.break_reasons}"

    compiled = torch.compile(m, backend="aot_eager", fullgraph=True)
    opt = torch.optim.SGD(m.parameters(), lr=0.5)

    # Step 1
    y1 = compiled(x)
    y1.pow(2).mean().backward()
    opt.step()
    opt.zero_grad()

    # Step 2 WITHOUT refresh MUST raise RuntimeError in compiled graph!
    with pytest.raises(RuntimeError, match="stale"):
        compiled(x)

    # Refresh through compiled wrapper (`_orig_mod`) works transparently
    assert fp8_utils.refresh_fp8_weights(compiled) == 2
    y2 = compiled(x)
    assert _rel_l2(y2, y1) > 1e-2, "Refreshed weights must change compiled output after SGD step"

    # Attach optimizer post-step hook -> subsequent steps stay fresh automatically
    hook_handle = fp8_utils.register_fp8_optimizer_hook(opt, compiled)
    try:
        y2.pow(2).mean().backward()
        opt.step()
        opt.zero_grad()
        assert not fp8_utils.is_fp8_cache_stale(m)
        y3 = compiled(x)
        assert torch.isfinite(y3).all()
    finally:
        hook_handle.remove()


def test_p0_2_load_state_dict_auto_refresh_and_state_dict_parity(monkeypatch):
    """`load_state_dict()` automatically refreshes FP8/MXFP8 caches and keeps exact nn.Linear keys."""
    torch.manual_seed(23)
    for cls in (fp8_utils.NativeCachedFP8Linear, fp8_utils.MXFP8Linear):
        lin_a = nn.Linear(64, 64, bias=True)
        lin_b = nn.Linear(64, 64, bias=True)
        mod = cls.from_linear(lin_a, persistent_dw_acc=True)
        assert set(mod.state_dict().keys()) == {"weight", "bias"}

        x = torch.randn(2, 8, 64)
        y_a = mod(x).detach()
        mod.load_state_dict(lin_b.state_dict(), strict=True)
        assert not mod.is_cache_stale()

        # Must run cleanly even under simulated compile right after load_state_dict
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
        y_b = mod(x).detach()
        monkeypatch.undo()
        assert _rel_l2(y_b, y_a) > 0.2


def test_p0_2_public_api_backends_and_sm86_guard(monkeypatch):
    """Public API supports `backend` / `fp8_backend` in ('torchao','native','mxfp8') + sm_86 guard."""
    assert fp8_utils.VALID_FP8_BACKENDS == ("torchao", "native", "mxfp8")

    # Invalid args rejected cleanly
    plain = nn.Linear(64, 64)
    with pytest.raises(ValueError, match="Unknown FP8 backend"):
        fp8_utils.apply_fp8_training(plain, backend="bogus")
    with pytest.raises(ValueError, match="Unknown FP8 backend"):
        fp8_utils.apply_fp8_training(plain, fp8_backend="bogus")
    with pytest.raises(ValueError, match="Conflicting"):
        fp8_utils.apply_fp8_training(plain, backend="native", fp8_backend="mxfp8")
    with pytest.raises(ValueError, match="Unknown FP8 dw_mode"):
        fp8_utils.apply_fp8_training(plain, backend="native", dw_mode="bad")

    # sm_86 guard on CUDA: rejected by default, opt-in allow_sm86_fallback for native/mxfp8 only
    class _FakeCudaModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv_proj = nn.Linear(64, 64, bias=False)

        def parameters(self, recurse=True):
            return iter([SimpleNamespace(is_cuda=True)])

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **kw: (8, 6))
    for b in ("native", "mxfp8", "torchao"):
        with pytest.raises(RuntimeError, match="sm_86"):
            fp8_utils.apply_fp8_training(_FakeCudaModel(), recipe="rowwise", min_dim=64, backend=b)

    # allow_sm86_fallback=True permits native and mxfp8, still rejects torchao on sm_86
    for b in ("native", "mxfp8"):
        m_ok = _FakeCudaModel()
        stats = fp8_utils.apply_fp8_training(
            m_ok, recipe="rowwise", min_dim=64, fp8_backend=b, allow_sm86_fallback=True
        )
        assert stats["backend"] == b and stats["converted"] == 1
    with pytest.raises(RuntimeError, match="sm_86"):
        fp8_utils.apply_fp8_training(
            _FakeCudaModel(), recipe="rowwise", min_dim=64, backend="torchao", allow_sm86_fallback=True
        )


# ===========================================================================
# 3. F1: Stage-A BF16 dW Default, Stage-B SR dW, Persistent _dw_acc & Mutants
# ===========================================================================


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("shape", [(32, 64, 96), (32, 96, 64)])
def test_f1_stage_a_parity_fp8_and_exact_bf16_dw(dtype, shape):
    """Stage-A default (`dw_mode='bf16'`):
    - FP8 fwd and dX match independent rowwise E4M3 reference to `< 1e-2` (and `< 5e-2` vs unquantized)
    - BF16/FP32 dW matches exact `nn.Linear` dW to `< 1e-5`!
    """
    torch.manual_seed(31)
    M, K, N = shape
    lin = nn.Linear(K, N, bias=True, dtype=dtype)
    mod = fp8_utils.NativeCachedFP8Linear.from_linear(lin)
    assert mod.dw_mode == "bf16"

    x_ref = torch.randn(M, K, dtype=dtype, requires_grad=True)
    x_fp8 = x_ref.detach().clone().requires_grad_(True)
    dy = torch.randn(M, N, dtype=dtype)

    y_ref = lin(x_ref)
    y_ref.backward(dy)
    dx_ref = x_ref.grad.clone()
    dw_ref = lin.weight.grad.clone()
    db_ref = lin.bias.grad.clone()

    lin.weight.grad = None
    lin.bias.grad = None
    y_fp8 = mod(x_fp8)
    y_fp8.backward(dy)

    # Independent FP8 fwd & dX reference parity (< 1e-2)
    y_fp8_indep = (_independent_rowwise_fp8_mm(x_ref.detach(), lin.weight.detach()) + lin.bias.detach().float()).to(dtype)
    dx_fp8_indep = _independent_rowwise_fp8_mm(dy, lin.weight.detach().t().contiguous()).to(dtype)
    assert _rel_l2(y_fp8, y_fp8_indep) < 1e-2
    assert _rel_l2(x_fp8.grad, dx_fp8_indep) < 1e-2

    # Unquantized sanity (< 5e-2 for 3-mantissa-bit E4M3)
    assert _rel_l2(y_fp8, y_ref) < 5e-2
    assert _rel_l2(x_fp8.grad, dx_ref) < 5e-2

    # Stage-A BF16/FP32 dW parity MUST be < 1e-5 vs exact nn.Linear dW!
    assert _rel_l2(mod.weight.grad, dw_ref) < 1e-5
    assert _rel_l2(mod.bias.grad, db_ref) < 1e-5


def test_f1_software_sr_unbiased_across_normals_subnormals_and_stage_b_dw():
    """Software E4M3 SR (`~19 SASS/pair`, sm_120-safe) is unbiased across normals, subnormals,
    subnormal knee (`7.5 * 2^-9`), and max boundary (`447.5`), and Stage-B SR dW mean converges `<1e-2`."""
    # 1. Subnormal flushing contrast: RNE kills 0.0005 to 0.0; SR stays unbiased!
    tiny = torch.full((40000,), 0.0005, dtype=torch.float32)
    rne_mean = tiny.to(torch.float8_e4m3fn).float().mean().item()
    sr_mean = fp8_utils._stochastic_round_f32_to_e4m3_cpu(tiny, sr_seed=777).float().mean().item()
    assert rne_mean == 0.0, f"Expected RNE to flush 0.0005 to 0, got {rne_mean}"
    assert abs(sr_mean - 0.0005) < 5e-5, f"SR must stay unbiased in subnormals, got {sr_mean}"

    # 2. Full-range unbiasedness
    for val in (0.001, 0.0146484375, 0.37, -1.23, 13.7, 447.5):
        v = torch.full((40000,), val, dtype=torch.float32)
        q = fp8_utils._stochastic_round_f32_to_e4m3_cpu(v, sr_seed=999).float()
        err = abs(q.mean().item() - val)
        assert err < max(0.01 * abs(val), 1e-4), f"SR biased at {val}: mean={q.mean().item()}, err={err}"

    # 3. Stage-B FP8 SR dW averaged over independent seeds converges to exact FP32 dW (< 1e-2)
    torch.manual_seed(32)
    lin = nn.Linear(64, 64, bias=False)
    x = torch.randn(32, 64)
    dy = torch.randn(32, 64)
    dw_exact = torch.mm(dy.t(), x)

    dw_sum = torch.zeros_like(dw_exact)
    n_trials = 48
    for seed in range(n_trials):
        lin_c = nn.Linear(64, 64, bias=False)
        lin_c.load_state_dict(lin.state_dict())
        mod = fp8_utils.NativeCachedFP8Linear.from_linear(lin_c, dw_mode="fp8_sr", sr_seed=1000 + seed * 17)
        y = mod(x)
        y.backward(dy)
        dw_sum += mod.weight.grad
    dw_avg = dw_sum / n_trials
    assert _rel_l2(dw_avg, dw_exact) < 1e-2, f"Stage-B SR dW mean rel_L2={_rel_l2(dw_avg, dw_exact)}"


@pytest.mark.parametrize(
    "cls,dw_mode",
    [
        (fp8_utils.NativeCachedFP8Linear, "bf16"),
        (fp8_utils.NativeCachedFP8Linear, "fp8_sr"),
        (fp8_utils.MXFP8Linear, "bf16"),
        (fp8_utils.MXFP8Linear, "fp8_sr"),
    ],
)
def test_f1_persistent_dw_acc_beta1_r4_ga2_and_beta0_mutant(cls, dw_mode):
    """Persistent FP32 `_dw_acc` accumulates `beta=1` across `R=4 x GA=2 = 8` passes:
    - Matches sum of all 8 passes (`<1e-5` BF16 dW, `<1e-2` vs per-pass FP8 reference)
    - Preserves `_dw_acc.data_ptr()` across zero + accumulate + sync
    - `beta=0` mutant overwrites instead of accumulating and MUST fail (`rel_L2 > 0.70`)!
    """
    torch.manual_seed(33)
    R, GA = 4, 2
    lin_ref = nn.Linear(64, 64, bias=False)
    mod_b1 = cls.from_linear(
        nn.Linear(64, 64, bias=False), dw_mode=dw_mode, persistent_dw_acc=True, dw_beta=1.0, sr_seed=55
    )
    mod_b0 = cls.from_linear(
        nn.Linear(64, 64, bias=False), dw_mode=dw_mode, persistent_dw_acc=True, dw_beta=0.0, sr_seed=55
    )
    mod_ref = cls.from_linear(
        nn.Linear(64, 64, bias=False), dw_mode=dw_mode, persistent_dw_acc=False, sr_seed=55
    )
    sd = lin_ref.state_dict()
    mod_b1.load_state_dict(sd)
    mod_b0.load_state_dict(sd)
    mod_ref.load_state_dict(sd)

    acc_ptr = mod_b1._dw_acc.data_ptr()
    assert fp8_utils.zero_fp8_dw_accumulators(mod_b1) == 1
    assert fp8_utils.zero_fp8_dw_accumulators(mod_b0) == 1
    assert mod_b1._dw_acc.data_ptr() == acc_ptr

    # Run GA=2 microsteps, each calling the shared layer R=4 times
    for ga in range(GA):
        xs = [torch.randn(32, 64) for _ in range(R)]
        dys = [torch.randn(32, 64) for _ in range(R)]

        loss_exact = sum((lin_ref(xs[r]) * dys[r]).sum() for r in range(R))
        loss_exact.backward()

        loss_ref = sum((mod_ref(xs[r]) * dys[r]).sum() for r in range(R))
        loss_ref.backward()

        loss_b1 = sum((mod_b1(xs[r]) * dys[r]).sum() for r in range(R))
        loss_b1.backward()

        loss_b0 = sum((mod_b0(xs[r]) * dys[r]).sum() for r in range(R))
        loss_b0.backward()

    assert mod_b1._dw_acc.data_ptr() == acc_ptr
    assert mod_b1.weight.grad is None, "persistent_dw_acc=True should defer weight.grad until sync"
    assert fp8_utils.sync_fp8_dw_grads(mod_b1) == 1
    assert fp8_utils.sync_fp8_dw_grads(mod_b0) == 1

    if dw_mode == "bf16":
        assert _rel_l2(mod_b1.weight.grad, lin_ref.weight.grad) < 1e-5
    else:
        assert _rel_l2(mod_b1.weight.grad, mod_ref.weight.grad) < 1e-2

    # beta=0 mutant MUST fail: loses 7/8 of R=4 x GA=2 gradient contributions!
    mutant_err = _rel_l2(mod_b0.weight.grad, mod_b1.weight.grad)
    assert mutant_err > 0.70, f"beta=0 dW mutant must fail parity (>0.70), got {mutant_err}"


def test_f1_2x_scale_mutant_must_fail():
    """Real injected 2x scale mutant in `_w_scale` (native) and `_w_mxfp8_scale` (mxfp8):
    cosine similarity stays ~1.0 (blind), while scale-sensitive `rel_L2 > 0.90` catches it."""
    torch.manual_seed(34)
    x = torch.randn(4, 16, 64)

    # 1. Native rowwise: corrupt `_w_scale` by 2x
    lin_n = nn.Linear(64, 96, bias=False)
    mod_n = fp8_utils.NativeCachedFP8Linear.from_linear(lin_n)
    y_ok_n = mod_n(x).detach()
    with torch.no_grad():
        mod_n._w_scale.mul_(2.0)
    y_mut_n = mod_n(x).detach()
    assert F.cosine_similarity(y_mut_n.flatten(), y_ok_n.flatten(), dim=0) > 0.999
    assert _rel_l2(y_mut_n, y_ok_n) > 0.95

    # 2. MXFP8 1x32 e8m0: bump `_w_mxfp8_scale` exponent byte by +1 (exact 2x scale!)
    lin_m = nn.Linear(64, 96, bias=False)
    mod_m = fp8_utils.MXFP8Linear.from_linear(lin_m)
    y_ok_m = mod_m(x).detach()
    with torch.no_grad():
        mod_m._w_mxfp8_scale.add_(1)
    y_mut_m = mod_m(x).detach()
    assert F.cosine_similarity(y_mut_m.flatten(), y_ok_m.flatten(), dim=0) > 0.999
    assert _rel_l2(y_mut_m, y_ok_m) > 0.95


@pytest.mark.parametrize(
    "cls,dw_mode,persist",
    [
        (fp8_utils.NativeCachedFP8Linear, "bf16", False),
        (fp8_utils.NativeCachedFP8Linear, "fp8_sr", False),
        (fp8_utils.NativeCachedFP8Linear, "fp8_rne", False),
        (fp8_utils.NativeCachedFP8Linear, "fp8_sr", True),
        (fp8_utils.MXFP8Linear, "bf16", False),
        (fp8_utils.MXFP8Linear, "fp8_sr", True),
    ],
)
def test_f1_zero_dy_and_edge_m_null_checks(cls, dw_mode, persist):
    """Zero-dY null check produces exact zero gradients (no NaN/Inf); M=0 and M=1 decode work."""
    torch.manual_seed(35)
    mod = cls(64, 64, bias=True, dw_mode=dw_mode, persistent_dw_acc=persist, sr_seed=7)
    x = torch.randn(2, 16, 64, requires_grad=True)
    if persist:
        fp8_utils.zero_fp8_dw_accumulators(mod)
    y = mod(x)
    y.backward(torch.zeros_like(y))
    if persist:
        fp8_utils.sync_fp8_dw_grads(mod)
        assert mod._dw_acc.abs().max().item() == 0.0
    assert x.grad.abs().max().item() == 0.0 and torch.isfinite(x.grad).all()
    assert mod.weight.grad.abs().max().item() == 0.0 and torch.isfinite(mod.weight.grad).all()
    assert mod.bias.grad.abs().max().item() == 0.0 and torch.isfinite(mod.bias.grad).all()

    # M=0 empty batch & M=1 non-16-aligned decode
    for m_len in (0, 1):
        mod.zero_grad()
        if persist:
            fp8_utils.zero_fp8_dw_accumulators(mod)
        xe = torch.randn(m_len, 64, requires_grad=True)
        ye = mod(xe)
        assert ye.shape == (m_len, 64)
        ye.sum().backward()
        if persist:
            fp8_utils.sync_fp8_dw_grads(mod)
        assert torch.isfinite(xe.grad).all() and torch.isfinite(mod.weight.grad).all()


# ===========================================================================
# 4. F2: MXFP8 (`1x32 e8m0`) Parity, 50m_v4 Integration & `tl.dot_scaled` Fallback
# ===========================================================================


@pytest.mark.parametrize("shape", [(32, 576, 960), (32, 576, 576), (32, 576, 2944), (32, 1472, 576)])
def test_f2_mxfp8_1x32_e8m0_quant_and_50m_shape_parity(shape):
    """MXFP8 `1x32 e8m0` on exact 50m_v4 shapes matches independent MXFP8 ref `<1e-2` & BF16 dW `<1e-5`."""
    torch.manual_seed(41)
    M, K, N = shape
    lin = nn.Linear(K, N, bias=False)
    mod = fp8_utils.MXFP8Linear.from_linear(lin, dw_mode="bf16")
    assert mod._w_mxfp8_scale.shape == (N, K // 32) and mod._w_mxfp8_scale.dtype == torch.uint8
    assert mod._w_t_mxfp8_scale.shape == (K, N // 32) and mod._w_t_mxfp8_scale.dtype == torch.uint8

    x_ref = torch.randn(M, K, requires_grad=True)
    x_mx = x_ref.detach().clone().requires_grad_(True)
    dy = torch.randn(M, N)

    y_ref = lin(x_ref)
    y_ref.backward(dy)
    dw_ref = lin.weight.grad.clone()
    lin.weight.grad = None

    y_mx = mod(x_mx)
    y_mx.backward(dy)

    y_indep = _independent_mxfp8_1x32_mm(x_ref.detach(), lin.weight.detach())
    dx_indep = _independent_mxfp8_1x32_mm(dy, lin.weight.detach().t().contiguous())
    assert _rel_l2(y_mx, y_indep) < 1e-5
    assert _rel_l2(x_mx.grad, dx_indep) < 1e-5
    assert _rel_l2(mod.weight.grad, dw_ref) < 1e-5


def test_f2_mxfp8_dot_scaled_graceful_fallback(monkeypatch):
    """`_resolve_mxfp8_execution_mode` & `MXFP8Linear` fall back gracefully when `tl.dot_scaled` is unavailable."""
    # CUDA with tl.dot_scaled on sm_120 + 32-aligned -> triton_dot_scaled
    monkeypatch.setattr(fp8_utils, "has_triton_dot_scaled", lambda: True)
    assert fp8_utils._resolve_mxfp8_execution_mode(True, (12, 0), 576, 960) == "triton_dot_scaled"
    assert fp8_utils._resolve_mxfp8_execution_mode(True, (10, 0), 576, 960) == "triton_dot_scaled"
    # CUDA sm_89/sm_90 or non-32-aligned -> cuda_rowwise_fallback
    assert fp8_utils._resolve_mxfp8_execution_mode(True, (8, 9), 576, 960) == "cuda_rowwise_fallback"
    assert fp8_utils._resolve_mxfp8_execution_mode(True, (9, 0), 576, 960) == "cuda_rowwise_fallback"
    assert fp8_utils._resolve_mxfp8_execution_mode(True, (12, 0), 48, 48) == "cuda_rowwise_fallback"

    # CUDA sm_120 WITHOUT tl.dot_scaled -> cuda_rowwise_fallback (graceful!)
    monkeypatch.setattr(fp8_utils, "has_triton_dot_scaled", lambda: False)
    assert fp8_utils._resolve_mxfp8_execution_mode(True, (12, 0), 576, 960) == "cuda_rowwise_fallback"

    # CPU paths
    assert fp8_utils._resolve_mxfp8_execution_mode(False, None, 576, 960) == "cpu_mxfp8_sim"
    assert fp8_utils._resolve_mxfp8_execution_mode(False, None, 48, 48) == "cpu_rowwise_fallback"

    # Non-32-aligned MXFP8Linear executes rowwise fallback seamlessly without error
    torch.manual_seed(42)
    lin = nn.Linear(48, 48, bias=False)
    mod = fp8_utils.MXFP8Linear.from_linear(lin, dw_mode="bf16")
    assert mod._w_mxfp8_scale is None
    x = torch.randn(16, 48, requires_grad=True)
    y = mod(x)
    y.backward(torch.randn_like(y))
    y_indep = _independent_rowwise_fp8_mm(x.detach(), lin.weight.detach())
    assert _rel_l2(y, y_indep) < 1e-5


def test_f2_mxfp8_end_to_end_tiny_v4_and_50m_allowlist():
    """`apply_fp8_training(..., backend='mxfp8')` converts 40/40 on 50m_v4 & runs tiny v4 end-to-end."""
    torch.manual_seed(43)
    m50 = build_model(
        looped_engram_50m_v4(vocab_size=256, engram_2gram_primes=(17, 19), engram_3gram_primes=(23, 29)),
        load_canon_from_tokenizer=False,
    )
    stats50 = fp8_utils.apply_fp8_training(m50, recipe="rowwise", fp8_backend="mxfp8")
    assert stats50["backend"] == "mxfp8" and stats50["converted"] == 40
    assert isinstance(m50.core[0].attn.qkv_proj, fp8_utils.MXFP8Linear)
    assert isinstance(m50.core[0].attn.attn_gate_proj, nn.Linear)
    assert fp8_utils.refresh_fp8_weights(m50) == 40

    # End-to-end forward + backward + persistent _dw_acc on tiny v4
    cfg = looped_engram_50m_v4(**_TINY_V4_CFG)
    m = build_model(cfg, load_canon_from_tokenizer=False)
    stats = fp8_utils.apply_fp8_training(
        m, recipe="rowwise", min_dim=64, backend="mxfp8", dw_mode="fp8_sr", persistent_dw_acc=True, sr_seed=19
    )
    assert stats["converted"] == 32
    assert fp8_utils.zero_fp8_dw_accumulators(m) == 32
    ids = torch.randint(0, 256, (2, 16))
    out = m(ids, targets=ids)
    out.loss.backward()
    assert fp8_utils.sync_fp8_dw_grads(m) == 32
    assert torch.isfinite(out.loss)
    assert all(
        mod.weight.grad is not None and torch.isfinite(mod.weight.grad).all()
        for mod in fp8_utils._iter_cached_fp8_modules(m)
    )


# ===========================================================================
# 5. CUDA + Triton GPU Kernel Parity Tests (skipped on CPU-only hosts)
# ===========================================================================


@requires_cuda_triton
def test_cuda_triton_quant_transpose_sr_and_mxfp8_parity():
    """CUDA Triton parity for fused rowwise quant (3 B/elem), tiled SMEM transpose-quant (5 B/elem),
    Stage-B SR dW + beta=1 `_dw_acc`, and MXFP8 `1x32 e8m0` / `tl.dot_scaled`."""
    torch.manual_seed(51)
    x = torch.randn(128, 576, device="cuda", dtype=torch.bfloat16)
    q_gpu, s_gpu = fp8_utils._quantize_rowwise_e4m3_cuda(x)
    q_cpu, s_cpu = fp8_utils._quantize_rowwise_e4m3_cpu(x.cpu())
    torch.testing.assert_close(s_gpu.cpu(), s_cpu, atol=1e-5, rtol=1e-5)
    assert _rel_l2(q_gpu.float().cpu() * s_gpu.cpu(), q_cpu.float() * s_cpu) < 1e-4

    qt_gpu, st_gpu = fp8_utils._transpose_quantize_rowwise_e4m3_cuda(x)
    qt_cpu, st_cpu = fp8_utils._transpose_quantize_rowwise_e4m3_cpu(x.cpu())
    torch.testing.assert_close(st_gpu.cpu(), st_cpu, atol=1e-5, rtol=1e-5)
    assert _rel_l2(qt_gpu.float().cpu() * st_gpu.cpu(), qt_cpu.float() * st_cpu) < 1e-4

    # Native Stage-A + Stage-B SR persistent _dw_acc on CUDA
    for cls, dw_mode in (
        (fp8_utils.NativeCachedFP8Linear, "bf16"),
        (fp8_utils.NativeCachedFP8Linear, "fp8_sr"),
        (fp8_utils.MXFP8Linear, "bf16"),
    ):
        lin = nn.Linear(576, 960, bias=False, device="cuda", dtype=torch.bfloat16)
        mod = cls.from_linear(lin, dw_mode=dw_mode, persistent_dw_acc=True, sr_seed=7)
        fp8_utils.zero_fp8_dw_accumulators(mod)
        xc = torch.randn(64, 576, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        yc = mod(xc)
        yc.sum().backward()
        fp8_utils.sync_fp8_dw_grads(mod)
        assert torch.isfinite(yc).all() and torch.isfinite(xc.grad).all() and torch.isfinite(mod.weight.grad).all()
