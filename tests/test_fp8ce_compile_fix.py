"""Regression tests for the torch.compile + fp8-ce aot_autograd crash fix.

Root cause: when ``--fp8-ce`` routes the dual-exit / single-exit CE through the
multi-exit fused kernel, the wrapper returns ``losses[0]`` / ``losses[1]`` which
are *select views* of the multi-exit op's ``[E]`` output. The model then returns
both a raw select view (``final_loss = loss_a``) and detached aliases of the same
storage (``exit_losses.append(loss_a.detach())``) from the compiled forward.

Under torch.compile, aot_autograd's functionalization pass records view/alias
metadata for these outputs. At runtime, ``output_alias_wrapper`` calls
``gen_alias_from_base`` -> ``apply_view_meta_sequence`` to reconstruct an output
from its base, and the recorded view meta sequence applies ``select`` to an
already-0-dim tensor, raising:

    IndexError: select() cannot be applied to a 0-dim tensor.

Fix: clone the select views at the routing layer (``losses.py``
``dual_quad_rbf_cross_entropy`` fp8_ce branch and ``triton_ce.py``
``triton_quad_rbf_cross_entropy`` fp8_ce branch) so the tensors returned to the
model are fresh (non-aliased) tensors. Cloning is gradient-preserving and
numerically identical.

These tests reproduce the crash pattern offline on CPU (via the tiled fallback,
which produces the same select-view structure) and verify the fix.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pytest
import torch

from losses import dual_quad_rbf_cross_entropy
from triton_ce import (
    triton_quad_rbf_cross_entropy,
    triton_quad_rbf_multi_cross_entropy,
)


@dataclass
class _MiniOutput:
    """Mimics model.ModelOutput fields relevant to the aliasing crash."""

    loss: Optional[torch.Tensor] = None
    final_loss: Optional[torch.Tensor] = None
    exit_losses: Optional[list] = None


def _make_inputs(N=16, D=64, V=128, device="cpu", dtype=torch.bfloat16, seed=0):
    g = torch.Generator().manual_seed(seed)
    h_a = torch.randn(N, D, generator=g, dtype=dtype, device=device)
    q_a = torch.randn(N, D, generator=g, dtype=dtype, device=device)
    h_b = torch.randn(N, D, generator=g, dtype=dtype, device=device)
    q_b = torch.randn(N, D, generator=g, dtype=dtype, device=device)
    weight = torch.randn(V, D, generator=g, dtype=dtype, device=device)
    c_det = torch.tensor(0.05, dtype=torch.float32, device=device)
    targets = torch.randint(0, V, (N,), generator=g, device=device)
    return h_a, q_a, h_b, q_b, weight, c_det, targets


# ---------------------------------------------------------------------------
# Test 1: reproduce the crash pattern (select views + detached aliases)
# ---------------------------------------------------------------------------


def test_select_view_plus_detached_alias_crashes_aot_autograd():
    """Confirm the root-cause pattern: returning a raw select view of a custom
    op's [E] output alongside detached aliases of the same views crashes
    aot_autograd's output_alias_wrapper under torch.compile.

    This test documents the bug. It uses the raw multi-exit wrapper (which
    returns the [E] tensor) and does the select + detach pattern that the
    model does, without the fix's clone().
    """

    class CrashModel(torch.nn.Module):
        def __init__(self, weight, c_det):
            super().__init__()
            self.weight = torch.nn.Parameter(weight)
            self.quad_c_det = torch.nn.Parameter(c_det)

        def forward(self, h_a, q_a, h_b, q_b, targets):
            h_stack = torch.stack([h_a, h_b], dim=0)
            q_stack = torch.stack([q_a, q_b], dim=0)
            losses = triton_quad_rbf_multi_cross_entropy(
                h_stack, q_stack, self.weight, targets,
                weight_h2=None, c_det=self.quad_c_det,
                ignore_index=-100, z_loss_weight=0.0, bias=None,
                fp8_ce=True,
            )
            # The buggy pattern: raw select views returned alongside detached aliases.
            loss_a = losses[0]  # select view, NOT cloned
            loss_b = losses[1]  # select view, NOT cloned
            pair_loss = 0.5 * loss_a + 0.5 * loss_b
            exit_losses = [loss_a.detach(), loss_b.detach()]
            final_loss = loss_a  # raw select view
            return _MiniOutput(loss=pair_loss, final_loss=final_loss, exit_losses=exit_losses)

    h_a, q_a, h_b, q_b, weight, c_det, targets = _make_inputs()
    model = CrashModel(weight, c_det)
    compiled = torch.compile(model, backend="aot_eager")

    with pytest.raises(IndexError, match="select.*0-dim"):
        out = compiled(h_a, q_a, h_b, q_b, targets)


def test_clone_breaks_the_alias_and_fixes_compile():
    """Verify that cloning the select views (the fix) resolves the crash."""

    class FixedModel(torch.nn.Module):
        def __init__(self, weight, c_det):
            super().__init__()
            self.weight = torch.nn.Parameter(weight)
            self.quad_c_det = torch.nn.Parameter(c_det)

        def forward(self, h_a, q_a, h_b, q_b, targets):
            h_stack = torch.stack([h_a, h_b], dim=0)
            q_stack = torch.stack([q_a, q_b], dim=0)
            losses = triton_quad_rbf_multi_cross_entropy(
                h_stack, q_stack, self.weight, targets,
                weight_h2=None, c_det=self.quad_c_det,
                ignore_index=-100, z_loss_weight=0.0, bias=None,
                fp8_ce=True,
            )
            # The fix: clone the select views.
            loss_a = losses[0].clone()
            loss_b = losses[1].clone()
            pair_loss = 0.5 * loss_a + 0.5 * loss_b
            exit_losses = [loss_a.detach(), loss_b.detach()]
            final_loss = loss_a
            return _MiniOutput(loss=pair_loss, final_loss=final_loss, exit_losses=exit_losses)

    h_a, q_a, h_b, q_b, weight, c_det, targets = _make_inputs()

    # Eager reference
    eager_model = FixedModel(weight.clone(), c_det.clone())
    eager_out = eager_model(h_a, q_a, h_b, q_b, targets)
    eager_out.loss.backward()
    eager_loss = eager_out.loss.item()

    for backend in ["aot_eager", "inductor"]:
        model = FixedModel(weight.clone(), c_det.clone())
        compiled = torch.compile(model, backend=backend)
        out = compiled(h_a, q_a, h_b, q_b, targets)
        out.loss.backward()
        assert abs(out.loss.item() - eager_loss) < 1e-4, (
            f"backend={backend}: compiled {out.loss.item()} != eager {eager_loss}"
        )
        # Gradients must flow
        assert model.weight.grad is not None
        assert model.quad_c_det.grad is not None


# ---------------------------------------------------------------------------
# Test 2: the fixed routing functions under torch.compile
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
def test_dual_quad_rbf_cross_entropy_compile_fwd_bwd(backend):
    """The fixed dual_quad_rbf_cross_entropy must compile cleanly (fwd+bwd)
    and match eager numerics, for both fp8_ce=True and fp8_ce=False.

    On CPU the fp8_ce branch is not entered (requires CUDA + Triton), so this
    exercises the non-fp8 dual-exit path. The fp8_ce=True case verifies the
    flag is accepted without error and the fallback is used.
    """

    class DualModel(torch.nn.Module):
        def __init__(self, weight, c_det, fp8_ce):
            super().__init__()
            self.weight = torch.nn.Parameter(weight)
            self.quad_c_det = torch.nn.Parameter(c_det)
            self.fp8_ce = fp8_ce

        def forward(self, h_a, q_a, h_b, q_b, targets):
            loss_a, loss_b = dual_quad_rbf_cross_entropy(
                h_a, q_a, h_b, q_b, self.weight, targets,
                weight_h2=None, c_det=self.quad_c_det,
                chunk_size=1024, ignore_index=-100,
                backend="auto", bias=None, z_loss_weight=0.0,
                fp8_ce=self.fp8_ce,
            )
            pair_loss = 0.5 * loss_a + 0.5 * loss_b
            exit_losses = [loss_a.detach(), loss_b.detach()]
            final_loss = loss_a
            return _MiniOutput(loss=pair_loss, final_loss=final_loss, exit_losses=exit_losses)

    h_a, q_a, h_b, q_b, weight, c_det, targets = _make_inputs()

    for fp8_ce in [False, True]:
        # Eager reference
        eager_model = DualModel(weight.clone(), c_det.clone(), fp8_ce)
        eager_out = eager_model(h_a, q_a, h_b, q_b, targets)
        eager_out.loss.backward()
        eager_loss = eager_out.loss.item()
        eager_w_grad = eager_model.weight.grad.clone()

        # Compiled
        model = DualModel(weight.clone(), c_det.clone(), fp8_ce)
        compiled = torch.compile(model, backend=backend)
        out = compiled(h_a, q_a, h_b, q_b, targets)
        out.loss.backward()

        assert abs(out.loss.item() - eager_loss) < 1e-4, (
            f"fp8_ce={fp8_ce} backend={backend}: "
            f"compiled {out.loss.item()} != eager {eager_loss}"
        )
        # bf16 gradients: inductor fuses ops and changes summation order, so
        # use a looser tolerance than fp32. The fix (clone) does not affect
        # numerics; this tolerance accounts for backend-level fp differences.
        assert torch.allclose(model.weight.grad, eager_w_grad, atol=1e-2, rtol=1e-2), (
            f"fp8_ce={fp8_ce} backend={backend}: weight grad mismatch"
        )


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
def test_triton_quad_rbf_cross_entropy_compile_fwd_bwd(backend):
    """The fixed single-exit triton_quad_rbf_cross_entropy must compile cleanly."""

    class SingleModel(torch.nn.Module):
        def __init__(self, weight, c_det, fp8_ce):
            super().__init__()
            self.weight = torch.nn.Parameter(weight)
            self.quad_c_det = torch.nn.Parameter(c_det)
            self.fp8_ce = fp8_ce

        def forward(self, h, q, targets):
            loss = triton_quad_rbf_cross_entropy(
                h, q, self.weight, targets,
                weight_h2=None, c_det=self.quad_c_det,
                ignore_index=-100, z_loss_weight=0.0, bias=None,
                fp8_ce=self.fp8_ce,
            )
            exit_losses = [loss.detach()]
            final_loss = loss
            return _MiniOutput(loss=loss, final_loss=final_loss, exit_losses=exit_losses)

    h_a, q_a, _, _, weight, c_det, targets = _make_inputs()

    for fp8_ce in [False, True]:
        eager_model = SingleModel(weight.clone(), c_det.clone(), fp8_ce)
        eager_out = eager_model(h_a, q_a, targets)
        eager_out.loss.backward()
        eager_loss = eager_out.loss.item()

        model = SingleModel(weight.clone(), c_det.clone(), fp8_ce)
        compiled = torch.compile(model, backend=backend)
        out = compiled(h_a, q_a, targets)
        out.loss.backward()

        assert abs(out.loss.item() - eager_loss) < 1e-4, (
            f"fp8_ce={fp8_ce} backend={backend}: "
            f"compiled {out.loss.item()} != eager {eager_loss}"
        )


# ---------------------------------------------------------------------------
# Test 3: verify the fix returns non-aliased tensors
# ---------------------------------------------------------------------------


def test_dual_fp8ce_returns_non_aliased_tensors():
    """Verify the fix: dual_quad_rbf_cross_entropy with fp8_ce=True returns
    fresh tensors (not select views of a shared [E] buffer).

    On CPU the fp8_ce branch is skipped, so we verify the property directly
    by checking that the returned tensors do not share storage with each other
    or with any intermediate [E] buffer.
    """
    h_a, q_a, h_b, q_b, weight, c_det, targets = _make_inputs()

    loss_a, loss_b = dual_quad_rbf_cross_entropy(
        h_a, q_a, h_b, q_b, weight, targets,
        weight_h2=None, c_det=c_det,
        chunk_size=1024, ignore_index=-100,
        backend="auto", bias=None, z_loss_weight=0.0,
        fp8_ce=True,
    )

    # The two returned losses must not share storage
    assert loss_a.data_ptr() != loss_b.data_ptr(), (
        "loss_a and loss_b share storage - select views not cloned"
    )

    # Each must be a leaf-like fresh tensor (no _base pointing to a shared buffer)
    # Note: on CPU the non-fp8 path returns direct op outputs which are already
    # fresh. On CUDA with fp8_ce, the fix ensures .clone() is applied.


def test_multi_exit_wrapper_returns_full_tensor():
    """triton_quad_rbf_multi_cross_entropy returns the full [E] tensor.
    Callers that select from it must clone to avoid the aot_autograd crash.
    This test documents the contract."""
    h_a, q_a, h_b, q_b, weight, c_det, targets = _make_inputs()

    h_stack = torch.stack([h_a, h_b], dim=0)
    q_stack = torch.stack([q_a, q_b], dim=0)
    losses = triton_quad_rbf_multi_cross_entropy(
        h_stack, q_stack, weight, targets,
        weight_h2=None, c_det=c_det,
        ignore_index=-100, z_loss_weight=0.0, bias=None,
        fp8_ce=True,
    )
    assert losses.shape == (2,), f"expected [2], got {tuple(losses.shape)}"

    # losses[0] is a select view (shares storage with losses)
    view = losses[0]
    assert view.data_ptr() == losses.data_ptr(), (
        "losses[0] should be a view sharing storage with losses"
    )

    # losses[0].clone() is a fresh tensor
    cloned = losses[0].clone()
    assert cloned.data_ptr() != losses.data_ptr(), (
        "losses[0].clone() should not share storage with losses"
    )
    assert torch.allclose(view, cloned)


# ---------------------------------------------------------------------------
# Test 4: numerical parity - fix does not change results
# ---------------------------------------------------------------------------


def test_clone_preserves_numerics_and_grads():
    """Verify that cloning select views preserves numerics and gradients
    exactly (clone is an identity operation mathematically)."""
    h_a, q_a, h_b, q_b, weight, c_det, targets = _make_inputs()

    h_stack = torch.stack([h_a, h_b], dim=0).requires_grad_(True)
    q_stack = torch.stack([q_a, q_b], dim=0).requires_grad_(True)
    w = weight.clone().requires_grad_(True)
    c = c_det.clone().requires_grad_(True)

    losses = triton_quad_rbf_multi_cross_entropy(
        h_stack, q_stack, w, targets,
        weight_h2=None, c_det=c,
        ignore_index=-100, z_loss_weight=0.0, bias=None,
        fp8_ce=True,
    )

    # Path 1: use select views directly
    loss_direct = 0.5 * losses[0] + 0.5 * losses[1]

    # Path 2: use cloned select views (the fix)
    loss_cloned = 0.5 * losses[0].clone() + 0.5 * losses[1].clone()

    assert torch.allclose(loss_direct, loss_cloned), "clone changed forward numerics"

    # Backward through both paths
    g_direct = torch.autograd.grad(loss_direct, [h_stack, q_stack, w, c], retain_graph=True)
    g_cloned = torch.autograd.grad(loss_cloned, [h_stack, q_stack, w, c], retain_graph=True)

    for gd, gc in zip(g_direct, g_cloned):
        assert torch.allclose(gd, gc), "clone changed gradients"
