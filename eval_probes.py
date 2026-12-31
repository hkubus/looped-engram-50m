"""Eval-only diagnostic probes and rigor helpers (zero retrain, no model.py changes).

Pure helpers shared by eval_mc.py and eval_reasoning.py. This module intentionally
imports only torch + stdlib so eval_mc/eval_reasoning can import it without cycles.

Contents:
  - effective rank (SVD entropy) and per-loop probe diagnostics (val_loss_by_loop,
    erank_by_loop, cosine drift across loops) used to verify L(R=8) <= L(R=4).
  - cosine-gated adaptive LoopCD math mirroring model.apply_loopcd_hidden_orthogonal
    and model.apply_loopcd_logits but with a per-token alpha
    `alpha_t = alpha_0 * clamp((1 - cos(h_R, h_e)) / tau, 0, 1)` (swarm posts
    #12/#14/#17: telemetry showed fixed-alpha hidden_ortho raises acc_norm but
    worsens val_loss/bpb, so gating the contrast on high-drift tokens is the fix
    direction). Gated variants reduce exactly to the model.py formulas when the
    gate is saturated (alpha_t == alpha_0).
  - loop-count ensemble combination (prob arithmetic-mean vs logprob
    geometric-mean over R, swarm posts #36/#38/#39/#43).
  - paired McNemar comparison (exact binomial + continuity-corrected chi2) for
    --save-preds JSONL files.
  - least-squares loop-scaling exponent over all points (post #28 p3; the legacy
    endpoint-only fit in eval_mc.fit_loop_scaling_exponent is left untouched).
"""

from __future__ import annotations

import inspect
import math
from typing import Any, Optional, Sequence

import torch
import torch.nn.functional as F

# Log-likelihoods at or below this sentinel are treated as "unscored" (matches the
# -1e9 sentinel used inside eval_mc.evaluate_task for unscorable choices).
UNSCORED_LL_SENTINEL = -1e8


# ---------------------------------------------------------------------------
# effective rank / loop diagnostics
# ---------------------------------------------------------------------------


def effective_rank(hidden_states: torch.Tensor, eps: float = 1e-12) -> float:
    """Normalized effective rank `exp(H(s)) / min(N, D)` via SVD entropy.

    Same math as eval_mc.compute_effective_rank (duplicated here to keep this
    module import-cycle-free); cross-checked against it in tests.
    """
    x = hidden_states.detach().float().reshape(-1, hidden_states.shape[-1])
    if x.shape[0] < 2 or x.shape[1] < 2:
        return 1.0
    x = x - x.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(x)
    p = s / s.sum().clamp(min=eps)
    p = p.clamp(min=eps)
    ent = -(p * p.log()).sum()
    erank = float(torch.exp(ent).item())
    return erank / float(min(x.shape[0], x.shape[1]))


def _mean_cosine(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-8) -> float:
    """Mean cosine similarity over the token dimension of two (..., D) tensors."""
    af = a.detach().float().reshape(-1, a.shape[-1])
    bf = b.detach().float().reshape(-1, b.shape[-1])
    n = min(af.shape[0], bf.shape[0])
    if n == 0:
        return float("nan")
    af = af[:n]
    bf = bf[:n]
    num = (af * bf).sum(dim=-1)
    den = af.norm(dim=-1) * bf.norm(dim=-1)
    cos = num / den.clamp(min=eps)
    return float(cos.mean().item())


def fit_loop_scaling_least_squares(losses_by_loop: dict[int, float]) -> float:
    """Least-squares log-log slope phi over ALL points: log L(R) ~ const - phi*log R.

    Positive phi when deeper loops reduce loss smoothly; <= 0 if flat/diverging.
    Unlike eval_mc.fit_loop_scaling_exponent (endpoints only), every measured
    loop count contributes (swarm post #28 p3).
    """
    items = sorted((int(r), float(v)) for r, v in losses_by_loop.items() if int(r) >= 1)
    items = [(r, v) for r, v in items if math.isfinite(v) and v > 0.0]
    if len(items) < 2:
        return 0.0
    xs = [math.log(float(r)) for r, _ in items]
    ys = [math.log(v) for _, v in items]
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0.0:
        return 0.0
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx
    return float(-slope)


def _require_probe_capabilities(model) -> None:
    """Raise a descriptive ValueError when `model` cannot run the loop probe forward.

    The probe calls model(x, targets=y, num_loops=r, return_logits=False,
    return_core_states=True). Models lacking any of these kwargs (PlainTransformer
    has no return_core_states; HF CausalLMs have no num_loops/return_core_states)
    are rejected up front with a clear message instead of a raw TypeError.
    """
    try:
        params = inspect.signature(model.forward).parameters
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"probe_loop_diagnostics: cannot inspect forward signature of "
            f"{type(model).__name__}: {exc}"
        ) from exc
    accepts_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    missing = [
        name
        for name in ("targets", "num_loops", "return_core_states")
        if name not in params and not accepts_kwargs
    ]
    if missing:
        raise ValueError(
            f"probe_loop_diagnostics: model {type(model).__name__} does not support "
            f"the required forward kwargs {missing}; loop probing requires a looped "
            "Kairo-style checkpoint model (use --checkpoint, not --hf-model or a "
            "plain_50m variant)"
        )


@torch.inference_mode()
def probe_loop_diagnostics(
    model,
    batches: Sequence[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    autocast_ctx,
    loops_list: Sequence[int],
    *,
    max_rank_tokens: int = 2048,
    states_loop: Optional[int] = None,
) -> dict[str, Any]:
    """Per-loop diagnostic probe on a small set of (x, y) token batches.

    For each R in `loops_list` runs `model(x, targets=y, num_loops=R,
    return_logits=False, return_core_states=True)` and reports:

      - val_loss_by_loop: {R: mean token NLL}  (gate: L(8) <= L(4))
      - phi_lsq: least-squares loop-scaling exponent over all R
      - erank_final_by_loop: {R: erank of the LAST loop core state} (tournament metric)
      - erank_by_loop: {r: erank of core state at loop r} within one forward at
        `states_loop` (default: max(loops_list)), i.e. per-loop rank drift
      - cosine_drift_by_loop: {r: mean cos(h_r, h_{r-1})} consecutive-loop drift
      - cosine_to_first_by_loop: {r: mean cos(h_r, h_0)}

    `batches` are (x, y) long tensors of identical shape per batch (no padding
    assumptions); the model must return an object with `final_loss`/`loss` and
    `core_states` (list of per-loop (B, T, D) tensors).
    """
    sorted_loops = sorted({int(r) for r in loops_list if int(r) >= 1})
    if not sorted_loops:
        raise ValueError("probe_loop_diagnostics requires at least one loop count >= 1")
    if not batches:
        raise ValueError("probe_loop_diagnostics requires at least one batch")
    states_r = int(states_loop) if states_loop is not None else sorted_loops[-1]

    # capability guard: the probe needs targets/num_loops/return_core_states kwargs.
    # PlainTransformer (no return_core_states) and HF CausalLMs (no num_loops /
    # return_core_states) must fail with a descriptive error, not a raw TypeError.
    _require_probe_capabilities(model)
    supports_ds = "deep_supervision" in inspect.signature(model.forward).parameters

    total_tokens = sum(int(y.numel()) for _, y in batches)
    val_loss_by_loop: dict[int, float] = {}
    erank_final_by_loop: dict[int, float] = {}
    per_loop_states: dict[int, list[torch.Tensor]] = {}

    for r in sorted_loops:
        nll_sum = 0.0
        rank_chunks: list[torch.Tensor] = []
        rank_tokens = 0
        loop_state_chunks: dict[int, list[torch.Tensor]] = {}
        loop_state_tokens = 0
        for x_cpu, y_cpu in batches:
            x = x_cpu.to(device)
            y = y_cpu.to(device)
            try:
                with autocast_ctx():
                    fwd_kw = {
                        "targets": y,
                        "num_loops": r,
                        "return_logits": False,
                        "return_core_states": True,
                    }
                    if supports_ds:
                        fwd_kw["deep_supervision"] = "final_only"
                    out = model(x, **fwd_kw)
            except TypeError as exc:
                raise ValueError(
                    f"probe_loop_diagnostics: model {type(model).__name__} rejected the "
                    f"probe forward kwargs (targets/num_loops/return_core_states): {exc}. "
                    "loop probing requires a looped Kairo-style checkpoint model."
                ) from exc
            loss_t = getattr(out, "final_loss", None)
            if loss_t is None:
                loss_t = getattr(out, "loss", None)
            if loss_t is None:
                raise ValueError("probe model output carries neither final_loss nor loss")
            nll_sum += float(loss_t.float().item()) * int(y.numel())
            core_states = getattr(out, "core_states", None)
            if not core_states:
                continue
            last_h = core_states[-1]
            flat_last = last_h.reshape(-1, last_h.shape[-1])
            if rank_tokens < max_rank_tokens:
                take = flat_last[: max_rank_tokens - rank_tokens].detach().float().cpu()
                rank_chunks.append(take)
                rank_tokens += int(take.shape[0])
            if r == states_r:
                for loop_idx, h in enumerate(core_states):
                    if loop_state_tokens >= max_rank_tokens:
                        break
                    flat_h = h.reshape(-1, h.shape[-1])
                    take = flat_h[: max_rank_tokens - loop_state_tokens].detach().float().cpu()
                    loop_state_chunks.setdefault(loop_idx, []).append(take)
                loop_state_tokens += int(flat_last.shape[0])
        val_loss_by_loop[r] = nll_sum / max(1, total_tokens)
        if rank_chunks:
            erank_final_by_loop[r] = effective_rank(torch.cat(rank_chunks, dim=0))
        if r == states_r and loop_state_chunks:
            per_loop_states = {
                loop_idx: torch.cat(chunks, dim=0)
                for loop_idx, chunks in sorted(loop_state_chunks.items())
            }

    erank_by_loop: dict[int, float] = {}
    cosine_drift_by_loop: dict[int, float] = {}
    cosine_to_first_by_loop: dict[int, float] = {}
    loop_ids = sorted(per_loop_states.keys())
    for loop_idx in loop_ids:
        erank_by_loop[loop_idx] = effective_rank(per_loop_states[loop_idx])
        cosine_to_first_by_loop[loop_idx] = _mean_cosine(
            per_loop_states[loop_idx], per_loop_states[loop_ids[0]]
        )
        if loop_idx > loop_ids[0]:
            cosine_drift_by_loop[loop_idx] = _mean_cosine(
                per_loop_states[loop_idx], per_loop_states[loop_idx - 1]
            )

    return {
        "loops": [str(r) for r in sorted_loops],
        "states_loop": str(states_r),
        "num_tokens": int(total_tokens),
        "val_loss_by_loop": {str(k): v for k, v in val_loss_by_loop.items()},
        "phi_lsq": fit_loop_scaling_least_squares(val_loss_by_loop),
        "erank_final_by_loop": {str(k): v for k, v in erank_final_by_loop.items()},
        "erank_by_loop": {str(k): v for k, v in erank_by_loop.items()},
        "cosine_drift_by_loop": {str(k): v for k, v in cosine_drift_by_loop.items()},
        "cosine_to_first_by_loop": {str(k): v for k, v in cosine_to_first_by_loop.items()},
        "monotone_L8_le_L4": (
            bool(val_loss_by_loop.get(8, float("nan")) <= val_loss_by_loop.get(4, float("inf")))
            if (8 in val_loss_by_loop and 4 in val_loss_by_loop)
            else None
        ),
    }


# ---------------------------------------------------------------------------
# cosine-gated adaptive LoopCD (mirrors model.py formulas with per-token alpha)
# ---------------------------------------------------------------------------


def parse_early_loop_spec(value: Any) -> int | str:
    """Parse a CLI/library ``loopcd_early_loop`` spec: an int or ``"mid"``.

    ``"mid"`` is kept as a sentinel until R is known and resolves to ``R//2 + 1``
    (1-based, i.e. the 0-based ``R//2`` early exit) in :func:`resolve_early_loop`.
    """
    if isinstance(value, bool):
        raise ValueError(f"invalid loopcd_early_loop {value!r}; expected int or 'mid'")
    if isinstance(value, int):
        return int(value)
    s = str(value).strip().lower()
    if s == "mid":
        return "mid"
    try:
        return int(s)
    except ValueError as exc:
        raise ValueError(
            f"invalid loopcd_early_loop {value!r}; expected an int or 'mid'"
        ) from exc


def resolve_early_loop(
    early_loop: int | str, num_loops: Optional[int], anchor: str = "fixed"
) -> int:
    """Resolve the 1-based LoopCD early anchor loop.

    `loopcd_early_loop` is 1-based in model.py (`early_r = early_loop - 1`,
    clamped to [0, R-2]). Swarm posts #12/#14/#17 identified an off-by-one in the
    proposed sweeps: anchoring at "R//2" requires early_loop = R//2 + 1.

      - early_loop="mid": return R//2 + 1 clamped to [1, max(1, R-1)]
        regardless of ``anchor`` (a non-looped/unknown R falls back to 1).
      - anchor="fixed": return `early_loop` unchanged (legacy behavior).
      - anchor="mid": return R//2 + 1 clamped to [1, max(1, R-1)].
      - anchor="supervised": anchor at the first supervised early exit
        (early_loop=2 -> 0-based r=1) used by v4 where r=0 is unsupervised;
        clamped to [1, max(1, R-1)] (R=2 -> 1).
      - anchor="auto": "mid" when callers pass it explicitly; kept as "fixed"
        here; callers resolve auto before calling (see eval_mc/eval_reasoning).
    """
    if anchor not in ("fixed", "mid", "auto", "supervised"):
        raise ValueError(f"unknown loopcd anchor {anchor!r}")
    if isinstance(early_loop, str):
        if early_loop.strip().lower() == "mid":
            if num_loops is None:
                return 1
            r = int(num_loops)
            if r < 2:
                return 1
            return int(min(max(r // 2 + 1, 1), r - 1))
        early_loop = int(early_loop)
    if num_loops is None:
        return int(early_loop)
    r = int(num_loops)
    if anchor == "supervised":
        if r < 2:
            return 1
        return int(min(max(2, 1), r - 1))
    if anchor in ("fixed", "auto"):
        return int(early_loop)
    if r < 2:
        return 1
    mid = r // 2 + 1
    return int(min(max(mid, 1), r - 1))


def cosine_gated_alpha(
    h_final: torch.Tensor,
    h_early: torch.Tensor,
    alpha0: float,
    tau: float,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Per-token gate `alpha_t = alpha0 * clamp((1 - cos(h_R, h_e)) / tau, 0, 1)`.

    Returns a tensor broadcastable over the token dims of h_final (shape
    (..., 1)). cos is computed in fp32; identical states give alpha_t = 0
    (contrast off), orthogonal states give alpha_t = alpha0 * min(1, 1/tau).
    """
    if alpha0 < 0.0:
        raise ValueError(f"loopcd_alpha must be >= 0, got {alpha0}")
    if tau <= 0.0:
        raise ValueError(f"loopcd_tau must be > 0, got {tau}")
    hf = h_final.detach().float()
    he = h_early.detach().float()
    num = (hf * he).sum(dim=-1, keepdim=True)
    den = hf.norm(dim=-1, keepdim=True) * he.norm(dim=-1, keepdim=True)
    cos = num / den.clamp(min=eps)
    gate = ((1.0 - cos) / float(tau)).clamp(0.0, 1.0)
    return float(alpha0) * gate


def apply_loopcd_hidden_orthogonal_gated(
    final_hidden: torch.Tensor,
    early_hidden: torch.Tensor,
    *,
    alpha0: float,
    tau: float,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Gated variant of model.apply_loopcd_hidden_orthogonal.

    h_cd = h_R + alpha_t * (h_R - (<h_R,h_e> / (||h_e||^2 + eps)) * h_e) with the
    per-token alpha_t from cosine_gated_alpha. Reduces exactly to the model.py
    formula when the gate saturates at alpha0 (e.g. orthogonal states, tau <= 1).
    """
    if alpha0 == 0.0:
        return final_hidden
    hf = final_hidden.float()
    he = early_hidden.float()
    alpha_t = cosine_gated_alpha(hf, he, alpha0, tau).to(dtype=hf.dtype)
    dot = (hf * he).sum(dim=-1, keepdim=True)
    he_sq = (he * he).sum(dim=-1, keepdim=True).clamp(min=eps)
    h_orth = hf - (dot / he_sq) * he
    return (hf + alpha_t * h_orth).to(dtype=final_hidden.dtype)


def apply_loopcd_logits_gated(
    final_logits: torch.Tensor,
    early_logits: torch.Tensor,
    h_final: torch.Tensor,
    h_early: torch.Tensor,
    *,
    alpha0: float,
    tau: float,
    beta: float = 0.0,
    for_sampling: bool = False,
) -> torch.Tensor:
    """Gated variant of model.apply_loopcd_logits with per-row alpha from hidden cosine.

    z' = z_R + alpha_t * (z_R - z_b); the beta plausibility mask applies only when
    for_sampling=True, exactly like the model.py original.
    """
    if alpha0 < 0.0:
        raise ValueError(f"loopcd_alpha must be >= 0, got {alpha0}")
    if beta < 0.0 or beta > 1.0:
        raise ValueError(f"loopcd_beta must be in [0, 1], got {beta}")
    if alpha0 == 0.0 and (beta == 0.0 or not for_sampling):
        return final_logits
    z_f = final_logits.float()
    z_e = early_logits.float()
    alpha_t = cosine_gated_alpha(h_final, h_early, alpha0, tau)
    # one alpha per logits row: reshape to z_f's leading dims + trailing singleton
    alpha_t = alpha_t.reshape(*z_f.shape[:-1], 1).to(dtype=z_f.dtype)
    guided = z_f + alpha_t * (z_f - z_e)
    if beta > 0.0 and for_sampling:
        log_cutoff = math.log(float(beta))
        max_zf = z_f.max(dim=-1, keepdim=True).values
        plausible = (z_f - max_zf) >= log_cutoff
        guided = guided.masked_fill(~plausible, float("-inf"))
    return guided.to(dtype=final_logits.dtype)


# ---------------------------------------------------------------------------
# loop-count ensemble (zero-retrain test-time scaling over R)
# ---------------------------------------------------------------------------


def _choice_log_probs(lls: Sequence[float]) -> torch.Tensor:
    """softmax over choices in fp64; unscored sentinel entries become -inf (prob 0)."""
    t = torch.tensor([float(v) for v in lls], dtype=torch.float64)
    t = torch.where(t <= UNSCORED_LL_SENTINEL, torch.full_like(t, float("-inf")), t)
    return F.log_softmax(t, dim=0)


def combine_loop_ensemble(lls_by_loop: Sequence[Sequence[float]], mode: str = "prob") -> list[float]:
    """Combine per-R choice log-likelihoods into one score per choice (higher better).

    `lls_by_loop[r][c]` is the summed completion log-prob of choice c at loop
    count R_r. Entries <= UNSCORED_LL_SENTINEL mark unscorable choices.

      - mode="prob" (default): arithmetic mean over R of the per-R softmax
        distribution over choices (post #38: safer default for argmax MC scoring);
        returned as log of the mean probability.
      - mode="logprob": mean of the log-likelihoods over R (geometric mean of
        probabilities, product-of-experts; post #39/#43 ablation arm).

    A choice unscorable at any participating R is excluded (score -inf), matching
    the base eval semantics where unscored choices auto-lose. A loop run where
    EVERY choice is unscored abstains for the item entirely (both modes); if all
    runs abstain, every choice is excluded. Returns a list of floats (log-space
    scores; -inf = excluded).
    """
    if mode not in ("prob", "logprob"):
        raise ValueError(f"ensemble mode must be 'prob' or 'logprob', got {mode!r}")
    if not lls_by_loop:
        raise ValueError("combine_loop_ensemble requires at least one loop run")
    n_choices = len(lls_by_loop[0])
    for lls in lls_by_loop:
        if len(lls) != n_choices:
            raise ValueError("all loop runs must score the same number of choices")
    if n_choices == 0:
        return []
    participating = [
        lls
        for lls in lls_by_loop
        if not all(float(v) <= UNSCORED_LL_SENTINEL for v in lls)
    ]
    if not participating:
        return [float("-inf")] * n_choices
    excluded = [
        any(float(lls[c]) <= UNSCORED_LL_SENTINEL for lls in participating)
        for c in range(n_choices)
    ]
    if mode == "logprob":
        out: list[float] = []
        for c in range(n_choices):
            if excluded[c]:
                out.append(float("-inf"))
            else:
                out.append(sum(float(lls[c]) for lls in participating) / len(participating))
        return out
    # prob mode: mean of per-R softmax probabilities, returned in log space.
    log_probs = torch.stack([_choice_log_probs(lls) for lls in participating], dim=0)
    mean_log_prob = torch.logsumexp(log_probs, dim=0) - math.log(len(participating))
    out = [float(v) for v in mean_log_prob.tolist()]
    for c in range(n_choices):
        if excluded[c]:
            out[c] = float("-inf")
    return out


def argmax_with_exclusions(scores: Sequence[float]) -> int:
    """Argmax over combined scores; -1 when every choice is excluded.

    Excluded (-inf) and NaN entries never win; NaN is skipped explicitly so a
    NaN at index 0 cannot become the argmax through the best_idx == -1 path.
    """
    best_idx = -1
    best_val = float("-inf")
    for i, v in enumerate(scores):
        fv = float(v)
        if math.isnan(fv) or fv == float("-inf"):
            continue
        if best_idx == -1 or fv > best_val:
            best_idx = i
            best_val = fv
    return best_idx


# ---------------------------------------------------------------------------
# paired McNemar comparison for --save-preds JSONL files
# ---------------------------------------------------------------------------


def _exact_binomial_two_sided(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value: 2 * P(X <= min(b,c)) for X ~ Bin(b+c, 0.5).

    Computed entirely in log-space (math.lgamma + logsumexp) so arbitrary n
    (10,000+) neither overflows math.comb nor underflows 0.5**n to 0.0.
    """
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    log_half_n = -float(n) * math.log(2.0)
    log_terms = [
        math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log_half_n
        for i in range(0, k + 1)
    ]
    max_log = max(log_terms)
    log_tail = max_log + math.log(sum(math.exp(t - max_log) for t in log_terms))
    # guard against fp rounding pushing the probability slightly above 1
    return min(1.0, max(0.0, 2.0 * math.exp(log_tail)))


def _mcnemar_chi2_corrected(b: int, c: int) -> tuple[float, float]:
    """Continuity-corrected McNemar chi2 and its p-value (1 dof, via erfc).

    The continuity correction clamps |b - c| - 1 at 0 BEFORE squaring, so
    |b - c| <= 1 yields chi2 = 0.0 and p = 1.0 (no correction overreach).
    """
    n = b + c
    if n == 0:
        return 0.0, 1.0
    chi2 = (max(0.0, abs(b - c) - 1.0) ** 2) / n
    p = math.erfc(math.sqrt(chi2 / 2.0))
    return chi2, min(1.0, max(0.0, p))


def mcnemar_paired(correct_a: Sequence[bool], correct_b: Sequence[bool]) -> dict[str, Any]:
    """Paired McNemar test between two per-item correctness vectors.

    Returns n, discordant counts b (A correct & B wrong) and c (A wrong & B
    correct), delta = acc_A - acc_B = (b - c)/n, the exact two-sided binomial
    p-value, and the continuity-corrected chi2 statistic with its p-value.
    """
    if len(correct_a) != len(correct_b):
        raise ValueError(
            f"paired vectors must have equal length, got {len(correct_a)} vs {len(correct_b)}"
        )
    n = len(correct_a)
    b = sum(1 for x, y in zip(correct_a, correct_b) if bool(x) and not bool(y))
    c = sum(1 for x, y in zip(correct_a, correct_b) if (not bool(x)) and bool(y))
    chi2, p_chi2 = _mcnemar_chi2_corrected(b, c)
    return {
        "n": n,
        "b": b,
        "c": c,
        "n_discordant": b + c,
        "delta": (b - c) / n if n else 0.0,
        "acc_a": sum(bool(x) for x in correct_a) / n if n else 0.0,
        "acc_b": sum(bool(y) for y in correct_b) / n if n else 0.0,
        "p_exact": _exact_binomial_two_sided(b, c),
        "chi2_corrected": chi2,
        "p_chi2_corrected": p_chi2,
    }


def _pred_key(pred: dict[str, Any]) -> tuple[str, int]:
    return (str(pred.get("task", "")), int(pred.get("idx", -1)))


def mcnemar_compare_preds(
    preds_a: Sequence[dict[str, Any]],
    preds_b: Sequence[dict[str, Any]],
    *,
    field: str = "correct",
    label_a: str = "a",
    label_b: str = "b",
) -> dict[str, Any]:
    """Aligned paired McNemar comparison of two --save-preds prediction lists.

    Items are aligned by (task, idx). Guards (raise ValueError): duplicate keys
    in either file, item-set mismatch, or gold-label mismatch on aligned items.
    `field` selects the correctness column ("correct" or "correct_norm").
    Returns an overall (micro) result plus a per-task breakdown.
    """
    if field not in ("correct", "correct_norm"):
        raise ValueError(f"field must be 'correct' or 'correct_norm', got {field!r}")

    def _index(preds: Sequence[dict[str, Any]], name: str) -> dict[tuple[str, int], dict[str, Any]]:
        out: dict[tuple[str, int], dict[str, Any]] = {}
        for pos, p in enumerate(preds):
            norm = _normalize_pred_row(p, idx=pos if "idx" not in p else None)
            if norm.get("idx") is None:
                norm["idx"] = pos
            key = _pred_key(norm)
            if key in out:
                raise ValueError(f"duplicate item key {key} in preds {name}")
            out[key] = norm
        return out

    idx_a = _index(preds_a, label_a)
    idx_b = _index(preds_b, label_b)
    keys_a = set(idx_a.keys())
    keys_b = set(idx_b.keys())
    if keys_a != keys_b:
        only_a = sorted(keys_a - keys_b)[:5]
        only_b = sorted(keys_b - keys_a)[:5]
        raise ValueError(
            "preds item sets do not match: "
            f"only in {label_a}: {only_a} ({len(keys_a - keys_b)} total), "
            f"only in {label_b}: {only_b} ({len(keys_b - keys_a)} total)"
        )
    keys = sorted(keys_a)
    for key in keys:
        ga = idx_a[key].get("gold")
        gb = idx_b[key].get("gold")
        if ga != gb:
            raise ValueError(f"gold mismatch on item {key}: {ga!r} vs {gb!r}")

    correct_a = [bool(idx_a[k].get(field, False)) for k in keys]
    correct_b = [bool(idx_b[k].get(field, False)) for k in keys]
    overall = mcnemar_paired(correct_a, correct_b)
    overall["field"] = field
    overall["label_a"] = label_a
    overall["label_b"] = label_b

    per_task: dict[str, Any] = {}
    tasks = sorted({k[0] for k in keys})
    for task in tasks:
        tkeys = [k for k in keys if k[0] == task]
        ta = [bool(idx_a[k].get(field, False)) for k in tkeys]
        tb = [bool(idx_b[k].get(field, False)) for k in tkeys]
        per_task[task] = mcnemar_paired(ta, tb)
    overall["per_task"] = per_task
    return overall


def _normalize_pred_row(
    pred: dict[str, Any],
    *,
    task: Optional[str] = None,
    idx: Optional[int] = None,
) -> dict[str, Any]:
    """Normalize a prediction row for McNemar alignment.

    Accepts both eval_mc JSONL rows (task/idx/gold/correct) and eval_reasoning
    predictions (which carry id/target/pred/correct and, after hardening,
    task/idx/gold too). Missing gold falls back to ``target`` and missing idx
    falls back to list position / id when possible.
    """
    row = dict(pred)
    if not row.get("task") and task is not None:
        row["task"] = str(task)
    if row.get("gold") is None:
        if row.get("target") is not None:
            row["gold"] = row.get("target")
        elif row.get("label") is not None:
            row["gold"] = row.get("label")
    if row.get("idx") is None:
        if idx is not None:
            row["idx"] = int(idx)
        elif isinstance(row.get("id"), int):
            row["idx"] = int(row["id"])
        elif isinstance(row.get("id"), str) and row["id"].isdigit():
            row["idx"] = int(row["id"])
    return row


def _flatten_reasoning_predictions(
    obj: Any, *, task_suffix: str = ""
) -> list[dict[str, Any]]:
    """Flatten eval_reasoning `--save-preds` summary JSON into prediction rows."""
    rows: list[dict[str, Any]] = []
    if isinstance(obj, list):
        for item in obj:
            rows.extend(_flatten_reasoning_predictions(item, task_suffix=task_suffix))
        return rows
    if not isinstance(obj, dict):
        return rows
    if isinstance(obj.get("predictions"), list):
        task = obj.get("task")
        for i, pred in enumerate(obj["predictions"]):
            if isinstance(pred, dict):
                row = _normalize_pred_row(pred, task=task, idx=i)
                if task_suffix and row.get("task"):
                    row["task"] = f"{row['task']}{task_suffix}"
                rows.append(row)
        return rows
    if isinstance(obj.get("runs"), list):
        runs = obj["runs"]
        multi = len(runs) > 1
        for run in runs:
            suffix = ""
            if multi and isinstance(run, dict) and run.get("num_loops") is not None:
                suffix = f"@R{run.get('num_loops')}"
            rows.extend(
                _flatten_reasoning_predictions(
                    run, task_suffix=task_suffix + suffix
                )
            )
        return rows
    if isinstance(obj.get("tasks"), list):
        for task_res in obj["tasks"]:
            rows.extend(_flatten_reasoning_predictions(task_res, task_suffix=task_suffix))
        return rows
    if "correct" in obj and ("task" in obj or "idx" in obj or "gold" in obj or "target" in obj):
        row = _normalize_pred_row(obj)
        if task_suffix and row.get("task"):
            row["task"] = f"{row['task']}{task_suffix}"
        rows.append(row)
        return rows
    return rows


def load_preds_jsonl(path: str) -> list[dict[str, Any]]:
    """Load --save-preds predictions from JSONL or an eval_reasoning summary JSON.

    JSONL: one prediction object per line (eval_mc --save-preds format, or a
    JSONL of eval_reasoning prediction rows). JSON document: either a list of
    prediction rows or an eval_reasoning/eval_mc summary carrying nested
    ``runs[*].tasks[*].predictions`` or ``tasks[*].predictions`` / top-level
    ``predictions``. Rows are normalized so reasoning preds expose task/idx/gold
    (target -> gold) and work seamlessly with mcnemar_compare_preds.
    """
    import json

    try:
        fh = open(path, "r", encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"cannot read preds file {path}: {exc}") from exc
    raw_text = fh.read()
    fh.close()
    if not raw_text.strip():
        raise ValueError(f"{path}: no predictions found")

    # First try the whole document as one JSON value (eval_reasoning summary JSON).
    whole: Any = None
    whole_ok = False
    try:
        whole = json.loads(raw_text)
        whole_ok = True
    except json.JSONDecodeError:
        whole_ok = False
    if whole_ok:
        if isinstance(whole, list) or isinstance(whole, dict):
            rows = _flatten_reasoning_predictions(whole)
            if rows:
                return rows
        if isinstance(whole, dict):
            # single prediction JSON object
            return [_normalize_pred_row(whole)]

    preds: list[dict[str, Any]] = []
    for lineno, line in enumerate(raw_text.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{lineno}: invalid JSON line: {exc}") from exc
        if not isinstance(obj, dict):
            raise ValueError(f"{path}:{lineno}: expected a JSON object per line")
        preds.append(_normalize_pred_row(obj, idx=len(preds)))
    if not preds:
        raise ValueError(f"{path}: no predictions found")
    return preds
