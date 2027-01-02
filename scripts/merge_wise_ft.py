#!/usr/bin/env python3
"""WiSE-FT 2-checkpoint interpolation and N-checkpoint Model Souping utility.

Supports:
  1. WiSE-FT 2-checkpoint interpolation:
       python scripts/merge_wise_ft.py --base-ckpt ckpt_kd.pt --ft-ckpt ckpt_sft.pt --alpha 0.4 --out ckpt_wise.pt
       merged = (1 - alpha) * base + alpha * ft
  2. N-checkpoint Model Souping (uniform or custom weights):
       python scripts/merge_wise_ft.py --ckpts ckpt_step_1000.pt ckpt_step_1500.pt ckpt_step_2000.pt --out ckpt_soup.pt
       python scripts/merge_wise_ft.py --ckpts a.pt b.pt c.pt --weights 0.2 0.3 0.5 --out ckpt_soup.pt

Floating-point parameters are accumulated in float32 and cast back to their original dtype.
Non-floating buffers (e.g. Engram `canon_table` int64) are preserved from the first/base
checkpoint after checking shape/value consistency. Checkpoint metadata (`config`,
`param_counts`, etc.) is preserved and annotated with `merge_meta`.

Safe-merge guards (exclusive-fact retention):
  - Engram tables can be exempted from averaging or given their own interpolation
    factor (`--keep-engram-from base|ft|N`, `--engram-alpha A`) so blind weight
    averaging cannot silently corrupt sparse Engram rows.
  - An exclusive-fact retention probe (`engram_exclusive_retention`) measures the
    fraction of source-exclusive Engram rows the merged checkpoint still retains;
    `--min-engram-retention` (default 0.80) rejects the merge when retention drops
    below the gate. A rejected merge writes NO output file and exits non-zero.
  - `--eval-gate` compares two eval summary JSONs (eval_mc.py --out-json /
    eval_reasoning.py --output shapes) so a runner can promote a merged checkpoint
    only when it matches the unmerged baseline within `--eval-tol`. When multi-loop
    results (r=4 and r=8) exist in both JSONs, it also logs and enforces r=8
    monotonicity (candidate r=8 non-regression vs baseline r=8 and vs its own r=4,
    within `--eval-loop-tol`, default = `--eval-tol`).
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import re
import sys
import warnings
import zlib
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

# Torch is imported lazily so torch-free helpers (JSON metric extraction,
# component-alpha parsing, structural config validation) can be used on hosts
# or in subprocesses where importing torch is undesirable/expensive.
torch = None


def _get_torch():
    global torch
    if torch is None:
        import torch as _torch_mod

        torch = _torch_mod
    return torch


def normalize_weights(weights: Sequence[float], n: int) -> list[float]:
    if len(weights) != n:
        raise ValueError(f"Expected {n} weights, got {len(weights)}")
    if n <= 0:
        raise ValueError("Must provide at least one checkpoint to merge")
    w = [float(x) for x in weights]
    if not all(math.isfinite(x) for x in w):
        raise ValueError(f"Merge weights must be finite, got {w}")
    if any(x < 0.0 for x in w):
        raise ValueError(f"Merge weights must be non-negative, got {w}")
    total = sum(w)
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError(f"Sum of merge weights must be finite and > 0, got {total}")
    return [x / total for x in w]


def is_engram_key(key: str) -> bool:
    """True for Engram-owned state-dict keys (tables, PL sites, core gate)."""
    return "engram" in key.lower()


_ENGRAM_PLE_SITE_PREFIXES = (
    "engram_post_prelude.",
    "engram_core_gate.",
    "engram_pre_coda.",
)


def is_engram_table_key(key: str) -> bool:
    """True only for EngramTable tensors (v4 engram_uni/engram_hash or v1/v2 table).

    The retention probe is table-only: EngramPLESite gate/out/norm tensors are PLE
    adapters (trained even when the sparse table is frozen) and must not be counted as
    Engram facts.
    """
    k = str(key)
    return k.startswith("engram_table.") or ".engram_table." in k


def is_engram_ema_key(key: str) -> bool:
    """True for EngramTableV4 running-EMA zero-mean buffers (not fact rows)."""
    if not is_engram_table_key(key):
        return False
    tail = str(key).rsplit(".", 1)[-1]
    return tail.startswith("ema_mean_") or tail == "ema_steps"


def is_engram_ema_steps_key(key: str) -> bool:
    """True for the scalar EngramTableV4 EMA step counter buffer."""
    if not is_engram_table_key(key):
        return False
    return str(key).rsplit(".", 1)[-1] == "ema_steps"


def is_engram_uni_key(key: str) -> bool:
    """True for the dense unigram embedding tensor inside EngramTableV4."""
    if not is_engram_table_key(key):
        return False
    k = str(key)
    return ".engram_uni." in k or k.endswith(".engram_uni")


# P0-01: Optional training-only auxiliary head keys that may be present in Stage-1/2
# checkpoints (e.g. v5 loop_mtp_weight=0.05) and absent in Stage-3 SFT checkpoints.
_OPTIONAL_AUX_KEYS: frozenset[str] = frozenset({"loop_mtp_proj.weight"})

# P0-08: Basis / lookup-table buffers that MUST match exactly across merged sources.
# Merging across a folded vs unfolded HadaSmooth basis produces 0.5*W*(I + H) (50%
# rank collapse), and merging across mismatched Spelling Bee byte tables corrupts
# token-to-byte alignment.
_BASIS_STRICT_BUFFER_KEYS: frozenset[str] = frozenset(
    {
        "_hadasmooth_folded",
        "_sb_has_table",
        "_sb_byte_ids",
        "_sb_byte_mask",
        "sb_byte_ids",
        "sb_byte_mask",
    }
)


def _is_strict_basis_buffer_key(key: str) -> bool:
    k = str(key)
    tail = k.rsplit(".", 1)[-1]
    return (
        k in _BASIS_STRICT_BUFFER_KEYS
        or tail in _BASIS_STRICT_BUFFER_KEYS
        or tail.startswith("_sb_")
    )


def _call_key_weight_fn(
    key_weight_fn: Optional[Callable[..., Optional[Sequence[float]]]],
    key: str,
    tensor: Any = None,
) -> Optional[Sequence[float]]:
    """Invoke key_weight_fn passing actual tensor when accepted (backward-compatible)."""
    if key_weight_fn is None:
        return None
    takes_tensor = getattr(key_weight_fn, "_takes_tensor", None)
    if takes_tensor is None:
        try:
            sig = inspect.signature(key_weight_fn)
            pos_params = [
                p
                for p in sig.parameters.values()
                if p.kind
                in (
                    inspect.Parameter.POSITIONAL_ONLY,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                )
            ]
            has_varargs = any(
                p.kind == inspect.Parameter.VAR_POSITIONAL
                for p in sig.parameters.values()
            )
            takes_tensor = has_varargs or len(pos_params) >= 2
        except (TypeError, ValueError):
            takes_tensor = False
        try:
            setattr(key_weight_fn, "_takes_tensor", takes_tensor)
        except Exception:
            pass
    if takes_tensor:
        return key_weight_fn(key, tensor)
    return key_weight_fn(key)


def is_engram_ple_key(key: str) -> bool:
    """True for an EngramPLESite module tensor (gate_proj / out_proj / h_norm)."""
    if is_engram_table_key(key):
        return False
    k = str(key)
    if k.startswith(_ENGRAM_PLE_SITE_PREFIXES):
        return True
    lk = k.lower()
    return "engram_ple" in lk or "engram_plesite" in lk


def is_engram_ple_gate_key(key: str) -> bool:
    """Backwards-compatible alias for EngramPLESite PLE-site tensors.

    The PLE group in optim.py is module identity over EngramPLESite, covering
    `gate_proj`, `out_proj` and `h_norm` (not just gate_proj). --engram-ple-alpha
    now follows that group so the whole PLE adapter is decoupled from the table.
    """
    return is_engram_ple_key(key)


_MERGE_METHODS = ("linear", "slerp", "ties", "dare")
_NON_BACKBONE_MATRIX_SUBSTRINGS = (
    "tok_emb",
    "emb_proj",
    "vocab_bias",
    "lm_head_bias",
    "norm",
    "step_cond",
    "v_res_lambdas",
    "v_res_",
    "delta_gate",
    "delta_loop_scale",
    "delta_erasure",
    "x0r_beta",
    "da_bias",
    "moa_router",
    "sink_logit",
    "ssmax_s",
    "head_shortlist",
    "spelling_bee_",
    "loop_mtp_proj",
    "hadasmooth",
    "_sb_",
    "loop_step_emb",
    "loop_attn_scales",
    "loop_ffn_scales",
    "loop_gate_bias",
    "loop_gate_temp",
    "quad_c_det",
    "attn_gate",
    "attn.gate_proj",
    "prelude_gate",
    "canon_",
)


def is_backbone_matrix_key(key: str, tensor: Any) -> bool:
    """True for plain 2D backbone matrices eligible for SLERP/TIES/DARE (B3).

    Norms, embeddings, Engram modules, loop controls, attention gates, v5 routers/
    shortlist/spelling-bee/aux heads, and canonical convs stay on linear rules.
    """
    if is_engram_key(key):
        return False
    if getattr(tensor, "dim", lambda: 0)() != 2:
        return False
    lk = key.lower()
    for sub in _NON_BACKBONE_MATRIX_SUBSTRINGS:
        if sub in lk:
            return False
    return True


_GROUP_ALIASES = {
    "head": "head",
    "head_tied": "head",
    "backbone": "backbone",
    "loop_ctrl": "loop_ctrl",
    "engram_ple": "engram_ple",
    "ple": "engram_ple",
    "engram_table": "engram_table",
}
_COMPONENT_GROUPS = ("head", "backbone", "loop_ctrl", "engram_ple", "engram_table")


def _is_loop_ctrl_key(key: str) -> bool:
    """Mirror optim._is_loop_ctrl_param's name rules for merge component grouping."""
    n = str(key)
    return (
        n.startswith("step_cond.")
        or n.startswith("delta_gate_")
        or ".delta_gate_" in n
        or n.startswith("delta_loop_scale")
        or ".delta_loop_scale" in n
        or "delta_erasure" in n
        or n.startswith("x0r_beta")
        or ".x0r_beta" in n
        or n.startswith("da_bias")
        or ".da_bias" in n
        or n.startswith("moa_router.")
        or ".moa_router." in n
        or "v_res_lambdas" in n
        or n.startswith("loop_step_emb.")
        or n.startswith("loop_attn_scales")
        or n.startswith("loop_ffn_scales")
        or "loop_gate_bias" in n
        or "loop_gate_temp" in n
        or "loopcd" in n
        or "prelude_gate." in n
    )


def classify_component_group(key: str, tensor: Any = None) -> str:
    """Map a state-dict key to one of the clean named merge component groups.

    Groups: ``engram_table`` (sparse table), ``engram_ple`` (PLE site adapter),
    ``head`` (tied/output head, embeddings projection, vocab bias, quad_c_det,
    head_shortlist, spelling_bee_emb, final norm), ``loop_ctrl`` (loop
    conditioning/DeltaLoop/DepthAttn/X0R/LC-MoA controls), ``backbone``
    (plain 2D backbone matrices), or ``other`` for unclassified/scalar tensors.
    """
    if is_engram_table_key(key):
        return "engram_table"
    if is_engram_ple_key(key):
        return "engram_ple"
    lk = str(key).lower()
    if (
        "tok_emb" in lk
        or "emb_proj" in lk
        or "vocab_bias" in lk
        or "lm_head_bias" in lk
        or "quad_c_det" in lk
        or "head_shortlist" in lk
        or "spelling_bee_emb" in lk
        or "final_norm" in lk
        or lk.endswith("ln_f.weight")
        or lk.endswith("ln_f.bias")
    ):
        return "head"
    if _is_loop_ctrl_key(key):
        return "loop_ctrl"
    if getattr(tensor, "dim", lambda: 2)() != 2:
        return "other"
    if any(
        sub in lk
        for sub in (
            "norm",
            "embedding",
            ".bias",
            "attn_gate",
            "attn.gate_proj",
            "canon_",
            "sink_logit",
            "ssmax_s",
            "spelling_bee_",
            "hadasmooth",
            "_sb_",
            "loop_mtp_proj",
        )
    ):
        return "other"
    return "backbone"


class _NamedGroupPattern:
    """Regex-like matcher for a named component group (``.search(key, tensor=None)`` API)."""

    def __init__(self, group: str) -> None:
        self.group = group
        self.pattern = group

    def search(self, key: str, tensor: Any = None) -> bool:
        return classify_component_group(key, tensor) == self.group

    def __repr__(self) -> str:
        return f"_NamedGroupPattern({self.group!r})"


def _split_component_map_entries(text: str) -> list[str]:
    """Split comma/newline-separated entries without cutting regex quantifiers."""
    parts: list[str] = []
    cur: list[str] = []
    depth = 0
    quote: Optional[str] = None
    escape = False
    for ch in str(text):
        if escape:
            cur.append(ch)
            escape = False
            continue
        if ch == "\\":
            cur.append(ch)
            escape = True
            continue
        if quote is not None:
            cur.append(ch)
            if ch == quote:
                quote = None
            continue
        if ch in ("'", '"'):
            cur.append(ch)
            quote = ch
            continue
        if ch in "{[(":
            depth += 1
            cur.append(ch)
            continue
        if ch in "}])":
            depth = max(0, depth - 1)
            cur.append(ch)
            continue
        if ch in (",", "\n") and depth == 0:
            part = "".join(cur).strip()
            if part:
                parts.append(part)
            cur = []
            continue
        cur.append(ch)
    part = "".join(cur).strip()
    if part:
        parts.append(part)
    return parts


def parse_component_alpha_map(spec: Any) -> list[tuple[str, re.Pattern[str], float]]:
    """Parse --component-alpha-map into [(pattern_str, compiled_regex, alpha)].

    Accepts either a JSON object string (``'{"regex": 0.2, ...}'``), a Python
    mapping, or comma-separated ``regex=alpha`` entries. Patterns are matched
    with ``re.search`` against state-dict keys; first match wins.
    """
    if spec is None:
        return []
    items: list[tuple[Any, Any]] = []
    if isinstance(spec, dict):
        items = list(spec.items())
    else:
        text = str(spec).strip()
        if not text:
            return []
        if text.startswith("{"):
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"component_alpha_map is not valid JSON: {exc}") from exc
            if not isinstance(parsed, dict):
                raise ValueError(
                    "component_alpha_map JSON must be an object mapping regex pattern -> alpha"
                )
            items = list(parsed.items())
        else:
            for part in _split_component_map_entries(text):
                if "=" not in part:
                    raise ValueError(
                        f"component_alpha_map entry {part!r} must be 'regex=alpha' or a JSON object"
                    )
                pat, val = part.rsplit("=", 1)
                if not pat.strip():
                    raise ValueError(f"component_alpha_map entry {part!r} has an empty regex")
                items.append((pat.strip(), val.strip()))
    out: list[tuple[str, re.Pattern[str], float]] = []
    for pat_raw, val_raw in items:
        pat_str = str(pat_raw).strip()
        if not pat_str:
            raise ValueError("component_alpha_map contains an empty regex pattern")
        group_name = pat_str.lower()
        if group_name.startswith("@"):
            group_name = group_name[1:]
        if group_name in _GROUP_ALIASES:
            compiled: Any = _NamedGroupPattern(_GROUP_ALIASES[group_name])
        else:
            try:
                compiled = re.compile(pat_str)
            except re.error as exc:
                raise ValueError(
                    f"component_alpha_map invalid regex {pat_str!r}: {exc}"
                ) from exc
        if isinstance(val_raw, bool) or not isinstance(val_raw, (int, float, str)):
            raise ValueError(
                f"component_alpha_map alpha for {pat_str!r} must be a number, got {val_raw!r}"
            )
        try:
            a = float(val_raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"component_alpha_map alpha for {pat_str!r} must be a number, got {val_raw!r}"
            ) from exc
        if not math.isfinite(a) or not (0.0 <= a <= 1.0):
            raise ValueError(
                f"component_alpha_map alpha for {pat_str!r} must be finite and in [0, 1], got {a}"
            )
        out.append((pat_str, compiled, a))
    return out


def parse_component_group_alphas(spec: Any) -> list[tuple[str, float]]:
    """Parse named component-group alphas from JSON, mapping, or ``group=alpha``.

    Accepted groups (aliases): head/head_tied, backbone, loop_ctrl,
    engram_ple/ple, engram_table.
    """
    if spec is None:
        return []
    items: list[tuple[Any, Any]] = []
    if isinstance(spec, dict):
        items = list(spec.items())
    else:
        text = str(spec).strip()
        if not text:
            return []
        if text.startswith("{"):
            parsed = json.loads(text)
            if not isinstance(parsed, dict):
                raise ValueError("component_group_alphas JSON must be an object")
            items = list(parsed.items())
        else:
            for part in _split_component_map_entries(text):
                if "=" not in part:
                    raise ValueError(
                        f"component_group_alphas entry {part!r} must be 'group=alpha'"
                    )
                pat, val = part.rsplit("=", 1)
                items.append((pat.strip(), val.strip()))
    out: list[tuple[str, float]] = []
    for raw_name, raw_val in items:
        name = str(raw_name).strip().lower()
        if name.startswith("@"):
            name = name[1:]
        if name not in _GROUP_ALIASES:
            raise ValueError(
                f"Unknown component group {raw_name!r}; expected one of {sorted(_GROUP_ALIASES)}"
            )
        if isinstance(raw_val, bool):
            raise ValueError(f"component group alpha for {raw_name!r} must be a number")
        try:
            a = float(raw_val)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"component group alpha for {raw_name!r} must be a number, got {raw_val!r}"
            ) from exc
        if not math.isfinite(a) or not (0.0 <= a <= 1.0):
            raise ValueError(
                f"component group alpha for {raw_name!r} must be finite and in [0, 1], got {a}"
            )
        out.append((_GROUP_ALIASES[name], a))
    return out


def _trim_task_vector(delta: Any, density: float) -> Any:
    """Keep the top-|density| fraction of task-vector elements by magnitude (TIES)."""
    torch = _get_torch()
    if density >= 1.0:
        return delta
    flat = delta.reshape(-1)
    numel = int(flat.numel())
    if numel <= 0:
        return delta
    k = max(1, int(round(density * numel)))
    if k >= numel:
        return delta
    idx = torch.topk(flat.abs(), k=k, largest=True, sorted=False).indices
    trimmed = torch.zeros_like(flat)
    trimmed[idx] = flat[idx]
    return trimmed.reshape(delta.shape)


def _slerp_pair_tensors(a: Any, b: Any, w_a: float, w_b: float) -> Any:
    """Spherical linear interpolation between two flattened tensors (SLERP)."""
    torch = _get_torch()
    af = a.to(dtype=torch.float32).reshape(-1)
    bf = b.to(dtype=torch.float32).reshape(-1)
    if w_a == 0.0:
        return bf
    if w_b == 0.0:
        return af
    norm_a = float(af.norm().item())
    norm_b = float(bf.norm().item())
    if norm_a <= 1e-12 or norm_b <= 1e-12:
        return w_a * af + w_b * bf
    cos = float((af @ bf).item()) / (norm_a * norm_b)
    if not math.isfinite(cos) or cos > 0.9995 or cos < -0.9995:
        return w_a * af + w_b * bf
    cos = max(-1.0, min(1.0, cos))
    omega = math.acos(cos)
    sin_omega = math.sin(omega)
    if abs(sin_omega) <= 1e-12:
        return w_a * af + w_b * bf
    t = float(w_b) / float(w_a + w_b)
    coef_a = math.sin((1.0 - t) * omega) / sin_omega
    coef_b = math.sin(t * omega) / sin_omega
    return coef_a * af + coef_b * bf


def _dare_masked_delta(
    key: str,
    delta: Any,
    p: float,
    seed: int,
    source_idx: int,
) -> Any:
    """Drop-and-rescale a task vector (DARE), deterministic per (key, source)."""
    torch = _get_torch()
    if p <= 0.0:
        return delta
    keep_prob = 1.0 - p
    gen_seed = zlib.crc32(f"{seed}:{key}:{source_idx}".encode("utf-8")) & 0xFFFFFFFF
    gen = torch.Generator()
    gen.manual_seed(int(gen_seed))
    mask = torch.rand(delta.shape, generator=gen, dtype=torch.float32).to(delta.device) < keep_prob
    return torch.where(mask, delta / keep_prob, torch.zeros_like(delta))


def _merge_advanced_tensor(
    key: str,
    tensors: Sequence[Any],
    weights: Sequence[float],
    method: str,
    *,
    dare_p: float,
    ties_density: float,
    dare_seed: int,
) -> Any:
    """Merge one 2D backbone tensor with SLERP/TIES/DARE (linear rules elsewhere)."""
    torch = _get_torch()
    n = len(tensors)
    if method == "slerp":
        if n != 2:
            raise ValueError(f"SLERP requires exactly 2 checkpoints, got {n}")
        merged = _slerp_pair_tensors(tensors[0], tensors[1], weights[0], weights[1])
        return merged.reshape(tensors[0].shape)
    base_f = tensors[0].to(dtype=torch.float32)
    if method == "dare":
        if dare_p <= 0.0:
            acc = torch.zeros_like(base_f)
            for w, t in zip(weights, tensors):
                if w != 0.0:
                    acc.add_(t.to(dtype=torch.float32), alpha=w)
            return acc
        out = base_f.clone()
        for idx in range(1, n):
            w = float(weights[idx])
            if w == 0.0:
                continue
            delta = tensors[idx].to(dtype=torch.float32) - base_f
            masked = _dare_masked_delta(key, delta, dare_p, dare_seed, idx)
            out.add_(masked, alpha=w)
        return out
    if method == "ties":
        trimmed = []
        for idx in range(n):
            delta = tensors[idx].to(dtype=torch.float32) - base_f
            trimmed.append(_trim_task_vector(delta, ties_density))
        weighted = [float(w) * d for w, d in zip(weights, trimmed)]
        sign_sum = torch.zeros_like(base_f)
        for wd in weighted:
            sign_sum.add_(wd)
        elected = torch.sign(sign_sum)
        out = base_f.clone()
        for idx in range(1, n):
            w = float(weights[idx])
            if w == 0.0:
                continue
            d = trimmed[idx]
            agree = (torch.sign(d) == elected) & (elected != 0) & (d != 0)
            out.add_(torch.where(agree, d, torch.zeros_like(d)), alpha=w)
        return out
    raise ValueError(f"Unsupported merge_method {method!r}")


class RetentionGateError(ValueError):
    """Raised when a merged checkpoint fails the exclusive-fact retention gate."""


def _find_nonfinite_keys(sd: dict[str, torch.Tensor]) -> list[str]:
    """Return float-tensor keys containing NaN or Inf (empty when all finite)."""
    _get_torch()
    bad: list[str] = []
    for k, v in sd.items():
        if isinstance(v, torch.Tensor) and v.is_floating_point():
            if not bool(torch.isfinite(v).all().item()):
                bad.append(k)
    return bad


def engram_exclusive_retention(
    source_sds: Sequence[dict[str, torch.Tensor]],
    merged_sd: dict[str, torch.Tensor],
    source_weights: Optional[Sequence[float]] = None,
    *,
    key_weight_fn: Optional[Callable[[str], Optional[Sequence[float]]]] = None,
    exclusive_cosine_max: float = 0.5,
    retain_cosine: float = 0.90,
    retain_drift: float = 0.35,
    min_row_norm: float = 1e-12,
    chunk_rows: int = 4096,
) -> dict[str, Any]:
    """Probe how many source-exclusive Engram rows the merged state dict retains.

    Weight averaging over checkpoints that wrote DISJOINT knowledge silently drops
    exclusive facts (arXiv:2612.30467 reports 33-49% loss for disjoint merges).
    This tensor-level probe operationalizes that hazard for Engram rows without
    running the model:

      - For every floating-point Engram key, each row (dim-0 slice; a 1-D tensor
        counts as one row) is owned by the source with the largest row norm
        (ties break toward the later source, i.e. the fine-tuned one in WiSE-FT;
        implemented as a flip+argmax so no additive epsilon can overwhelm tiny
        norms).
      - A row is EXCLUSIVE when its owner norm is >= `min_row_norm` and at least
        one other source disagrees with the owner's direction
        (cosine <= `exclusive_cosine_max`). Rows all sources agree on carry no
        exclusive knowledge and are not counted.
      - An exclusive row is RETAINED only when the merged row stays close to its
        owner in BOTH direction and magnitude: cosine(merged, owner) >=
        `retain_cosine` AND relative drift |merged - owner| / |owner| <=
        `retain_drift`. (Cosine alone is scale-invariant, so a row shrunk to
        0.1% of its magnitude would otherwise pass.)
      - Non-finite (NaN/Inf) values in any probed source or merged tensor raise
        `RetentionGateError` immediately instead of silently dropping rows from
        the contested set.

    Rows are processed in chunks of `chunk_rows` to bound peak CPU memory.
    Returns a dict with `retention` in [0, 1] (1.0 when no exclusive rows exist:
    vacuous pass), plus exact counters and per-key breakdowns for the manifest.
    """
    n = len(source_sds)
    if n == 0:
        raise ValueError("source_sds must be non-empty")
    _get_torch()
    if source_weights is None:
        norm_w = [1.0 / n] * n
    else:
        norm_w = normalize_weights(source_weights, n)
    if chunk_rows < 1:
        raise ValueError(f"chunk_rows must be >= 1, got {chunk_rows}")

    def _key_weights(key: str, tensor: Any = None) -> list[float]:
        if key_weight_fn is not None:
            kw = _call_key_weight_fn(key_weight_fn, key, tensor)
            if kw is not None:
                return normalize_weights(kw, n)
        return norm_w

    per_key: dict[str, Any] = {}
    source_weights_by_key: dict[str, list[float]] = {}
    total_contested = 0
    total_retained = 0
    exempt_one_hot_keys = 0
    exempt_one_hot_rows = 0
    for key, ref in source_sds[0].items():
        # Table-only retention: PLE adapters and running-EMA stats (ema_mean_*/ema_steps)
        # are not Engram fact rows and must be excluded from the probe (P1-12).
        if (
            not is_engram_table_key(key)
            or is_engram_ema_key(key)
            or not isinstance(ref, torch.Tensor)
        ):
            continue
        if not ref.is_floating_point():
            continue  # int64 buffers (canon_table) carry no averaged knowledge
        if ref.dim() == 0:
            continue  # scalar tensors carry no per-row exclusive knowledge
        if key not in merged_sd or not isinstance(merged_sd[key], torch.Tensor):
            continue
        raw_tensors = []
        tensors = []
        skip = False
        for sd in source_sds:
            t = sd.get(key)
            if not isinstance(t, torch.Tensor) or t.shape != ref.shape or not t.is_floating_point():
                skip = True
                break
            raw_tensors.append(t)
            # Keep the ORIGINAL dtype here: rows are sliced per chunk and only the
            # chunk is upcast to fp32 below (P1: stacking full fp32 copies of
            # multi-million-row Engram tables up front cost ~2 GB peak RAM).
            tensors.append(t.detach())
        if skip:
            continue
        merged_t = merged_sd[key].detach()
        if merged_t.shape != ref.shape:
            continue
        eff_w = _key_weights(key, ref)
        source_weights_by_key[key] = [round(w, 6) for w in eff_w]
        nonzero_srcs = [i for i, w in enumerate(eff_w) if w > 0.0]
        one_hot_nonbase = (
            len(nonzero_srcs) == 1
            and abs(eff_w[nonzero_srcs[0]] - 1.0) <= 1e-9
            and nonzero_srcs[0] != 0
        )
        if one_hot_nonbase:
            sel_idx = nonzero_srcs[0]
            if not bool(torch.isfinite(merged_t).all().item()):
                raise RetentionGateError(
                    f"non-finite (NaN/Inf) values in merged tensor {key!r}; "
                    f"refusing to evaluate retention on corrupted weights"
                )
            if not bool(torch.isfinite(tensors[sel_idx]).all().item()):
                raise RetentionGateError(
                    f"non-finite (NaN/Inf) values in source checkpoint {sel_idx} tensor {key!r}; "
                    f"refusing to evaluate retention on corrupted weights"
                )
            r_exempt = int(ref.shape[0]) if ref.dim() > 0 else 1
            exempt_one_hot_keys += 1
            exempt_one_hot_rows += r_exempt
            per_key[key] = {
                "rows": r_exempt,
                "contested_rows": 0,
                "retained_rows": 0,
                "retention": 1.0,
                "fast_path": "exempt_one_hot",
                "exempt_reason": f"one_hot_source_{sel_idx}",
                "source_weights": source_weights_by_key[key],
            }
            continue

        # Normalize every tensor to [R, D] rows (1-D tensors become a single row).
        if ref.dim() == 1:
            tensors = [t.unsqueeze(0) for t in tensors]
            merged_t = merged_t.unsqueeze(0)
        elif ref.dim() > 2:
            tensors = [t.reshape(t.shape[0], -1) for t in tensors]
            merged_t = merged_t.reshape(merged_t.shape[0], -1)
        s_count = len(tensors)
        r_count = int(tensors[0].shape[0])

        # Fast path: when every source tensor is identical (e.g. frozen Engram
        # tables across SFT/GRPO checkpoints), there are NO source-exclusive
        # rows, so the expensive row/cosine probe can be skipped. Still fail
        # loudly on non-finite values to preserve fail-closed semantics.
        first_raw = raw_tensors[0]
        identical_sources = True
        for t_raw in raw_tensors[1:]:
            if t_raw is first_raw:
                continue
            if not torch.equal(t_raw, first_raw):
                identical_sources = False
                break
        if identical_sources:
            if not bool(torch.isfinite(tensors[0]).all().item()):
                raise RetentionGateError(
                    f"non-finite (NaN/Inf) values in source checkpoint 0 tensor {key!r}; "
                    f"refusing to evaluate retention on corrupted weights"
                )
            if not torch.equal(merged_t, tensors[0]):
                if not bool(torch.isfinite(merged_t).all().item()):
                    raise RetentionGateError(
                        f"non-finite (NaN/Inf) values in merged tensor {key!r}; "
                        f"refusing to evaluate retention on corrupted weights"
                    )
            per_key[key] = {
                "rows": r_count,
                "contested_rows": 0,
                "retained_rows": 0,
                "retention": 1.0,
                "fast_path": "identical_sources",
                "source_weights": source_weights_by_key[key],
            }
            continue

        n_contested = 0
        n_retained = 0
        for start in range(0, r_count, chunk_rows):
            end = min(start + chunk_rows, r_count)
            # Slice rows in the original dtype FIRST, then upcast only this chunk
            # to fp32: peak memory is bounded by S * chunk_rows * D * 4 bytes.
            chunk = torch.stack(
                [t[start:end, :].to(dtype=torch.float32) for t in tensors], dim=0
            )  # [S, r, D]
            merged_chunk = merged_t[start:end, :].to(dtype=torch.float32)  # [r, D]
            r_chunk = end - start

            # Non-finite weights must fail loudly, never silently skip rows.
            for idx in range(s_count):
                if not bool(torch.isfinite(chunk[idx]).all().item()):
                    raise RetentionGateError(
                        f"non-finite (NaN/Inf) values in source checkpoint {idx} tensor {key!r}; "
                        f"refusing to evaluate retention on corrupted weights"
                    )
            if not bool(torch.isfinite(merged_chunk).all().item()):
                raise RetentionGateError(
                    f"non-finite (NaN/Inf) values in merged tensor {key!r}; "
                    f"refusing to evaluate retention on corrupted weights"
                )

            norms = chunk.norm(dim=-1)  # [S, r]
            # Owner = largest row norm; ties break toward the LATER source index
            # via flip+argmax (no additive epsilon, so tiny norms are never
            # overwhelmed by a tie-break constant).
            owner_idx = (s_count - 1) - norms.flip(0).argmax(dim=0)  # [r]
            owner_norm = norms.max(dim=0).values  # [r]
            rows_arange = torch.arange(r_chunk)
            owner_rows = chunk[owner_idx, rows_arange]  # [r, D]

            # Cosine of every source row against its owner row.
            chunk_n = chunk / chunk.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            owner_n = owner_rows / owner_rows.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            cos_to_owner = torch.einsum("srd,rd->sr", chunk_n, owner_n)  # [S, r]
            # Min cosine over the NON-owner sources (owner itself cosines 1.0).
            owner_mask = torch.zeros_like(cos_to_owner, dtype=torch.bool)
            owner_mask[owner_idx, rows_arange] = True
            masked = cos_to_owner.masked_fill(owner_mask, float("inf"))
            min_other_cos = masked.min(dim=0).values  # [r]; inf when S == 1

            contested = (owner_norm >= min_row_norm) & (min_other_cos <= exclusive_cosine_max)
            if s_count < 2:
                contested = torch.zeros_like(contested)

            merged_n = merged_chunk / merged_chunk.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            cos_merged = torch.einsum("rd,rd->r", merged_n, owner_n)
            rel_drift = (merged_chunk - owner_rows).norm(dim=-1) / owner_norm.clamp(min=1e-12)
            # BOTH direction (cosine) and magnitude (relative drift) must hold:
            # cosine alone is scale-invariant and would pass destroyed rows.
            retained = (cos_merged >= retain_cosine) & (rel_drift <= retain_drift)

            n_contested += int(contested.sum().item())
            n_retained += int((contested & retained).sum().item())

        total_contested += n_contested
        total_retained += n_retained
        per_key[key] = {
            "rows": r_count,
            "contested_rows": n_contested,
            "retained_rows": n_retained,
            "retention": round(n_retained / n_contested, 6) if n_contested else 1.0,
            "source_weights": source_weights_by_key[key],
        }

    retention = round(total_retained / total_contested, 6) if total_contested else 1.0
    return {
        "scope": "engram_table",
        "retention": retention,
        "contested_rows": total_contested,
        "retained_rows": total_retained,
        "exempt_one_hot_keys": exempt_one_hot_keys,
        "exempt_one_hot_rows": exempt_one_hot_rows,
        "exclusive_cosine_max": exclusive_cosine_max,
        "retain_cosine": retain_cosine,
        "retain_drift": retain_drift,
        "chunk_rows": chunk_rows,
        "source_weights": [round(w, 6) for w in norm_w],
        "source_weights_by_key": source_weights_by_key,
        "per_key": per_key,
    }


def merge_state_dicts(
    state_dicts: Sequence[dict[str, torch.Tensor]],
    weights: Optional[Sequence[float]] = None,
    *,
    key_weight_fn: Optional[Callable[..., Optional[Sequence[float]]]] = None,
    merge_method: str = "linear",
    dare_p: float = 0.1,
    ties_density: float = 0.2,
    dare_seed: int = 0,
    dropped_aux_keys_out: Optional[list[str]] = None,
) -> dict[str, torch.Tensor]:
    """Weighted average of N model state dicts in float32, preserving dtypes and non-float buffers.

    `key_weight_fn` optionally returns per-key replacement weights (same length as
    `state_dicts`, normalized internally); keys returning None use the global
    weights. For non-floating buffers a one-hot override selects the source index
    to copy verbatim (used by --keep-engram-from). Optional training-only aux keys
    (`_OPTIONAL_AUX_KEYS`) absent from any source are dropped with an explicit
    warning. Basis/table buffers (`_hadasmooth_folded`, `_sb_*`) fail closed on
    any mismatch across sources.
    """
    _get_torch()
    n = len(state_dicts)
    if n == 0:
        raise ValueError("state_dicts must be non-empty")
    if weights is None:
        norm_w = [1.0 / n] * n
    else:
        norm_w = normalize_weights(weights, n)
    method = str(merge_method).lower()
    if method not in _MERGE_METHODS:
        raise ValueError(f"merge_method must be one of {_MERGE_METHODS}, got {merge_method!r}")
    if method == "slerp" and n != 2:
        raise ValueError(f"merge_method='slerp' requires exactly 2 checkpoints, got {n}")
    if not math.isfinite(float(dare_p)) or float(dare_p) < 0.0:
        raise ValueError(f"dare_p must be finite and >= 0, got {dare_p}")
    eff_dare_p = min(float(dare_p), 0.5)
    if not math.isfinite(float(ties_density)) or not (0.0 < float(ties_density) <= 1.0):
        raise ValueError(f"ties_density must be finite and in (0, 1], got {ties_density}")

    base_sd = state_dicts[0]
    base_keys = set(base_sd.keys())
    dropped_optional: set[str] = set()
    for idx, sd in enumerate(state_dicts[1:], start=1):
        keys = set(sd.keys())
        if keys != base_keys:
            missing_all = base_keys - keys
            extra_all = keys - base_keys
            opt_miss = missing_all & _OPTIONAL_AUX_KEYS
            opt_extra = extra_all & _OPTIONAL_AUX_KEYS
            bad_missing = sorted(missing_all - opt_miss)
            bad_extra = sorted(extra_all - opt_extra)
            if bad_missing or bad_extra:
                raise ValueError(
                    f"State dict key mismatch at index {idx}: missing={bad_missing[:5]}, extra={bad_extra[:5]}"
                )
            dropped_optional.update(opt_miss)
            dropped_optional.update(opt_extra)
    if dropped_optional:
        dropped_sorted = sorted(dropped_optional)
        warnings.warn(
            f"Dropping optional training-only aux key(s) absent from at least one "
            f"source checkpoint: {dropped_sorted}",
            RuntimeWarning,
            stacklevel=2,
        )
        if dropped_aux_keys_out is not None:
            dropped_aux_keys_out.extend(dropped_sorted)

    merged: dict[str, torch.Tensor] = {}
    for k, ref_t in base_sd.items():
        if k in dropped_optional:
            continue
        if not isinstance(ref_t, torch.Tensor):
            if _is_strict_basis_buffer_key(k):
                for idx, sd in enumerate(state_dicts[1:], start=1):
                    if sd[k] != ref_t:
                        raise ValueError(
                            f"Basis/table buffer mismatch for {k!r} at checkpoint {idx}: "
                            f"{sd[k]!r} != {ref_t!r}; refusing to merge across incompatible bases."
                        )
            merged[k] = ref_t
            continue
        for idx, sd in enumerate(state_dicts[1:], start=1):
            other_t = sd[k]
            if not isinstance(other_t, torch.Tensor) or other_t.shape != ref_t.shape:
                shape = tuple(other_t.shape) if isinstance(other_t, torch.Tensor) else type(other_t).__name__
                raise ValueError(
                    f"Shape mismatch for tensor {k!r} at index {idx}: "
                    f"{shape} != {tuple(ref_t.shape)}"
                )
            if _is_strict_basis_buffer_key(k):
                if not torch.equal(other_t.detach().cpu(), ref_t.detach().cpu()):
                    raise ValueError(
                        f"Basis/table buffer mismatch for {k!r} at checkpoint {idx}: "
                        "refusing to merge across incompatible HadaSmooth/SpellingBee bases."
                    )

        key_w = _call_key_weight_fn(key_weight_fn, k, ref_t)
        if key_w is not None:
            key_w = normalize_weights(key_w, n)

        if ref_t.is_floating_point():
            if is_engram_ema_steps_key(k):
                # P1-12: EMA step counters are monotone counts, never fractionally averaged.
                stacked = torch.stack(
                    [sd[k].to(dtype=torch.float32) for sd in state_dicts], dim=0
                )
                merged[k] = stacked.max(dim=0).values.to(dtype=ref_t.dtype)
                continue
            use_w = key_w if key_w is not None else norm_w
            if method != "linear" and is_backbone_matrix_key(k, ref_t):
                tensors = [sd[k] for sd in state_dicts]
                merged_val = _merge_advanced_tensor(
                    k,
                    tensors,
                    use_w,
                    method,
                    dare_p=eff_dare_p,
                    ties_density=float(ties_density),
                    dare_seed=int(dare_seed),
                )
                merged[k] = merged_val.to(dtype=ref_t.dtype)
            else:
                acc = torch.zeros_like(ref_t, dtype=torch.float32)
                for w, sd in zip(use_w, state_dicts):
                    if w == 0.0:
                        continue
                    acc.add_(sd[k].to(dtype=torch.float32), alpha=w)
                merged[k] = acc.to(dtype=ref_t.dtype)
        else:
            src_idx = 0
            if key_w is not None:
                # One-hot (or dominated) override: copy the buffer from the
                # selected source instead of always taking the base checkpoint.
                src_idx = max(range(n), key=lambda i: key_w[i])
                ref_t = state_dicts[src_idx][k]
            # Check EVERY source against the selected buffer (including index 0
            # when src_idx != 0), so a diverging buffer is never silently skipped.
            for idx, sd in enumerate(state_dicts):
                if idx == src_idx:
                    continue
                if not torch.equal(sd[k], ref_t):
                    if _is_strict_basis_buffer_key(k):
                        raise ValueError(
                            f"Basis/table buffer mismatch for {k!r} at checkpoint {idx}: "
                            "refusing to merge across incompatible HadaSmooth/SpellingBee bases."
                        )
                    warnings.warn(
                        f"Non-floating buffer {k!r} differs at checkpoint {idx}; keeping "
                        f"checkpoint {src_idx} buffer.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
            merged[k] = ref_t.clone()
    return merged


_STRUCTURAL_CONFIG_KEYS: tuple[str, ...] = (
    "variant",
    "vocab_size",
    "eot_token_id",
    "tokenizer_name",
    "d_emb",
    "dim",
    "n_heads",
    "n_kv_heads",
    "d_ff",
    "rope_theta",
    "norm_eps",
    "is_looped",
    "n_layers",
    "n_prelude_layers",
    "n_core_layers",
    "n_coda_layers",
    "max_loops",
    "use_engram",
    "engram_d_head",
    "engram_2gram_primes",
    "engram_3gram_primes",
    "engram_conv_kernel",
    "engram_in_core",
    "engram_core_layer_idx",
    "engram_1gram",
    "engram_splitmix64",
    "engram_loop_gate_bias",
    "engram_count_sketch",
    "skip_prelude_gate_r0",
    "step_cond_type",
    "vocab_bias",
    "use_canon_ac",
    "use_gated_attn",
    "use_value_residual",
    "use_peri_ln",
    "per_head_qk_norm",
    "nope_layer_indices",
    "coda_free_intermediate_exits",
    # v4 architecture flags (config.py ModelConfig defaults mirrored below).
    "use_powlu",
    "use_olt",
    "use_deltaloop",
    "use_quad_rbf_head",
    "loop_mup_r_ref",
    "engram_version",
    "engram_loop_depth_decay",
    # P1-27: behavior/shape config keys that must not silently diverge across
    # merged checkpoints (default loop depth, seq len, EOT ids, conformal and
    # engram decay).
    "default_num_loops",
    "max_seq_len",
    "eot_token_ids",
    "conformal_decay_floor",
    "engram_pre_coda_loop_decay",
    # P0-08: all 20 v5 structural architecture keys (exact defaults from config.py).
    "split_qkv_gate_proj",
    "deltaloop_v5",
    "use_proj_spheretnorm",
    "conformal_g2_stationary",
    "use_x0r",
    "use_depth_attention",
    "use_sink_logit",
    "use_ssmax",
    "prope_fraction",
    "use_hadasmooth",
    "use_oec",
    "use_spelling_bee",
    "engram_d_uni",
    "engram_pre_proj_ple",
    "engram_pre_coda_site",
    "engram_ema_zero_mean",
    "use_lc_moa",
    "use_unit_rms_norm",
    "use_tiered_quad_head",
    "tiered_quad_k",
)

# Training-only regularization/loss knobs: these do NOT change weight shapes or
# inference math (eval runs with dropout=0 and loss weights unused), so a
# mismatch between merged checkpoints must NEVER abort a WiSE-FT merge. They are
# validated warn-only below (RuntimeWarning) instead of hard-rejected here.
_TRAINING_ONLY_CONFIG_KEYS: tuple[str, ...] = (
    "exit_weights",
    "r_min_sup",
    "use_eot_doc_mask",
    "engram_dropout",
    "z_loss_weight",
    "engram_freq_mask_tau",
    # P0-08: v5 training-only loss/optimizer keys.
    "dispersion_loss_weight",
    "loop_mtp_weight",
    "engram_split_uni_optim",
)

_DEFAULT_STRUCTURAL_VALUES: dict[str, Any] = {
    "eot_token_id": None,
    "engram_1gram": False,
    "engram_splitmix64": False,
    "engram_loop_gate_bias": False,
    "engram_count_sketch": False,
    "skip_prelude_gate_r0": False,
    "step_cond_type": "discrete",
    "vocab_bias": False,
    "use_canon_ac": False,
    "use_gated_attn": False,
    "use_value_residual": False,
    "use_peri_ln": False,
    "per_head_qk_norm": False,
    "nope_layer_indices": (),
    "coda_free_intermediate_exits": False,
    "use_powlu": False,
    "use_olt": False,
    "use_deltaloop": False,
    "use_quad_rbf_head": False,
    "loop_mup_r_ref": 0,
    "engram_version": 2,
    "engram_loop_depth_decay": 0.35,
    "default_num_loops": 4,
    "exit_weights": (0.10, 0.15, 0.25, 0.50),
    "r_min_sup": 0,
    "max_seq_len": 2048,
    "eot_token_ids": None,
    "use_eot_doc_mask": False,
    "engram_dropout": 0.1,
    "z_loss_weight": 0.0,
    "conformal_decay_floor": 0.0,
    "engram_pre_coda_loop_decay": None,
    "engram_freq_mask_tau": 8,
    # P0-08: exact v5 defaults from config.py ModelConfig.
    "split_qkv_gate_proj": False,
    "deltaloop_v5": False,
    "use_proj_spheretnorm": False,
    "conformal_g2_stationary": False,
    "use_x0r": False,
    "use_depth_attention": False,
    "use_sink_logit": False,
    "use_ssmax": False,
    "prope_fraction": 1.0,
    "use_hadasmooth": False,
    "use_oec": False,
    "use_spelling_bee": False,
    "engram_d_uni": 0,
    "engram_pre_proj_ple": False,
    "engram_pre_coda_site": True,
    "engram_ema_zero_mean": False,
    "use_lc_moa": False,
    "use_unit_rms_norm": False,
    "use_tiered_quad_head": False,
    "tiered_quad_k": 8192,
    "dispersion_loss_weight": 0.0,
    "loop_mtp_weight": 0.0,
    "engram_split_uni_optim": False,
}

_FORWARD_FUNCTION_CONFIG_KEYS: tuple[str, ...] = (
    "conformal_decay_floor",
    "engram_pre_coda_loop_decay",
)


def parse_config_merge_policy(spec: Any) -> dict[str, str]:
    """Normalize a config/structural-key merge policy into ``{key: action}``.

    Actions: ``strict`` (default; mismatch raises), ``ft``/``last`` (adopt the
    fine-tuned source's value), ``base`` (adopt the base value), ``normalize``
    (reset to the structural default). Accepted presets:
      - ``strict`` / ``""`` / None: no overrides
      - ``v31`` / ``forward_from_ft`` / ``ft_forward``: allow the two
        forward-function keys to adopt the ft value and normalize training-only
        ``use_eot_doc_mask`` to False.
    """
    if spec is None:
        return {}
    if isinstance(spec, dict):
        raw_items = list(spec.items())
    else:
        text = str(spec).strip()
        if not text:
            return {}
        tl = text.lower()
        if tl in ("strict", "none"):
            return {}
        if tl in ("v31", "forward_from_ft", "ft_forward", "forward"):
            out = {k: "ft" for k in _FORWARD_FUNCTION_CONFIG_KEYS}
            out["use_eot_doc_mask"] = "normalize"
            return out
        if tl in ("allow_forward", "allow_forward_keys", "permissive"):
            return {k: "ft" for k in _FORWARD_FUNCTION_CONFIG_KEYS}
        if text.startswith("{"):
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"config merge policy is not valid JSON: {exc}") from exc
            if not isinstance(parsed, dict):
                raise ValueError("config merge policy JSON must be an object")
            raw_items = list(parsed.items())
        else:
            raw_items = []
            for part in _split_component_map_entries(text):
                if "=" not in part:
                    raise ValueError(
                        f"config merge policy entry {part!r} must be 'key=action'"
                    )
                k, v = part.rsplit("=", 1)
                raw_items.append((k.strip(), v.strip()))
    out: dict[str, str] = {}
    for key_raw, act_raw in raw_items:
        key = str(key_raw).strip()
        if key not in _STRUCTURAL_CONFIG_KEYS and key not in _TRAINING_ONLY_CONFIG_KEYS:
            raise ValueError(
                f"Unknown config merge policy key {key!r}; expected one of "
                f"{_STRUCTURAL_CONFIG_KEYS + _TRAINING_ONLY_CONFIG_KEYS}"
            )
        act = str(act_raw).strip().lower()
        if act in ("last", "fine_tuned"):
            act = "ft"
        if act not in ("strict", "ft", "base", "normalize"):
            raise ValueError(
                f"Invalid config merge policy action {act_raw!r} for {key!r}; "
                "expected strict|ft|base|normalize"
            )
        out[key] = act
    return out


def _policy_action(policy: dict[str, str], key: str) -> str:
    return policy.get(key, "strict")


def _apply_config_merge_policy(
    out_cfg: dict[str, Any],
    payloads: Sequence[dict[str, Any]],
    policy: dict[str, str],
) -> None:
    """Apply config merge policy overrides to ``out_cfg`` in place."""
    if not policy:
        return
    cfgs = [pl.get("config") for pl in payloads if isinstance(pl.get("config"), dict)]
    for key, act in policy.items():
        if act in ("ft", "last"):
            if cfgs:
                for cfg in reversed(cfgs):
                    if key in cfg:
                        out_cfg[key] = cfg[key]
                        break
                else:
                    out_cfg[key] = _DEFAULT_STRUCTURAL_VALUES.get(key)
        elif act == "base":
            for cfg in cfgs:
                if key in cfg:
                    out_cfg[key] = cfg[key]
                    break
            else:
                out_cfg[key] = _DEFAULT_STRUCTURAL_VALUES.get(key)
        elif act == "normalize":
            if key == "use_eot_doc_mask":
                out_cfg[key] = False
            else:
                out_cfg[key] = _DEFAULT_STRUCTURAL_VALUES.get(key)


def _norm_cfg_val(val: Any) -> Any:
    if isinstance(val, list):
        return tuple(val)
    return val


def validate_configs_compatible(
    payloads: Sequence[dict[str, Any]],
    paths: Sequence[Path],
    policy: Any = None,
) -> None:
    """Validate that all merged checkpoints share identical structural model config.

    ``policy`` (see :func:`parse_config_merge_policy`) may explicitly allow selected
    keys to diverge: ``key=ft|base|normalize``. Without a policy every structural
    mismatch raises. Training-only regularization/loss knobs
    (``_TRAINING_ONLY_CONFIG_KEYS``: engram_dropout, z_loss_weight, exit_weights,
    r_min_sup, use_eot_doc_mask, engram_freq_mask_tau) do not change weight shapes
    or inference math (eval runs with dropout=0), so they are warn-only: a mismatch
    logs a RuntimeWarning and never aborts the merge.
    """
    if len(payloads) <= 1:
        return
    parsed_policy = parse_config_merge_policy(policy)
    base_cfg = payloads[0].get("config")
    for idx, (p, pl) in enumerate(zip(paths[1:], payloads[1:]), start=1):
        other_cfg = pl.get("config")
        if base_cfg is None and other_cfg is None:
            continue
        if not isinstance(base_cfg, dict) or not isinstance(other_cfg, dict):
            raise ValueError(
                f"Config presence/type mismatch between {paths[0]} ({type(base_cfg).__name__}) "
                f"and {p} ({type(other_cfg).__name__})"
            )
        mismatches: list[str] = []
        for key in _STRUCTURAL_CONFIG_KEYS + _TRAINING_ONLY_CONFIG_KEYS:
            in_base = key in base_cfg
            in_other = key in other_cfg
            if not in_base and not in_other:
                continue
            v0 = _norm_cfg_val(base_cfg[key]) if in_base else _DEFAULT_STRUCTURAL_VALUES.get(key)
            vi = _norm_cfg_val(other_cfg[key]) if in_other else _DEFAULT_STRUCTURAL_VALUES.get(key)
            if v0 != vi:
                if _policy_action(parsed_policy, key) != "strict":
                    continue
                if key in _TRAINING_ONLY_CONFIG_KEYS:
                    # Warn-only: training regularization/loss knobs never abort a
                    # WiSE-FT merge; the merged checkpoint keeps the base config
                    # value unless an explicit policy action overrides it.
                    warnings.warn(
                        f"Training-only config key {key!r} differs between {paths[0]} "
                        f"({v0!r}) and {p} ({vi!r}); keeping base value {v0!r}. "
                        f"This does not affect weight shapes or inference math.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    continue
                mismatches.append(f"{key}: {v0!r} != {vi!r}")
        if mismatches:
            raise ValueError(
                f"Structural config mismatch between {paths[0]} and {p} (index {idx}): "
                + "; ".join(mismatches)
            )


def _resolve_keep_engram_index(keep_engram_from: str | int, n: int) -> int:
    """Resolve --keep-engram-from (base|ft|NONNEG INT) to a source index."""
    if isinstance(keep_engram_from, int):
        idx = keep_engram_from
    else:
        raw = str(keep_engram_from).strip().lower()
        if raw == "base":
            idx = 0
        elif raw == "ft":
            idx = n - 1
        else:
            try:
                idx = int(raw)
            except ValueError:
                raise ValueError(
                    f"--keep-engram-from must be 'base', 'ft', or a non-negative integer "
                    f"index; got {keep_engram_from!r}"
                )
    if not (0 <= idx < n):
        raise ValueError(
            f"--keep-engram-from index {idx} out of range for {n} checkpoint(s)"
        )
    return idx


_HEAVY_PAYLOAD_KEYS = (
    "optimizer_state_dict",
    "scaler_state_dict",
    "data_state",
    "rng_state",
)


def _load_checkpoint_payload(path: Path) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    torch = _get_torch()
    pl = torch.load(path, map_location="cpu", weights_only=False)
    if "model_state_dict" not in pl:
        raise KeyError(f"Checkpoint {path} missing 'model_state_dict'")
    sd = pl["model_state_dict"]
    meta = {k: v for k, v in pl.items() if k not in _HEAVY_PAYLOAD_KEYS and k != "model_state_dict"}
    return sd, meta


def _validate_state_dict_shapes(
    base_sd: dict[str, torch.Tensor],
    sd: dict[str, torch.Tensor],
    idx: int,
    base_keys: set[str],
    dropped_optional: Optional[set[str]] = None,
) -> set[str]:
    keys = set(sd.keys())
    newly_dropped: set[str] = set()
    if keys != base_keys:
        missing_all = base_keys - keys
        extra_all = keys - base_keys
        opt_miss = missing_all & _OPTIONAL_AUX_KEYS
        opt_extra = extra_all & _OPTIONAL_AUX_KEYS
        bad_missing = sorted(missing_all - opt_miss)
        bad_extra = sorted(extra_all - opt_extra)
        if bad_missing or bad_extra:
            raise ValueError(
                f"State dict key mismatch at index {idx}: missing={bad_missing[:5]}, extra={bad_extra[:5]}"
            )
        newly_dropped.update(opt_miss)
        newly_dropped.update(opt_extra)
        if dropped_optional is not None:
            dropped_optional.update(newly_dropped)
    skip_keys = (dropped_optional or set()) | newly_dropped
    for k, ref_t in base_sd.items():
        if k in skip_keys:
            continue
        if not isinstance(ref_t, torch.Tensor):
            if _is_strict_basis_buffer_key(k) and sd[k] != ref_t:
                raise ValueError(
                    f"Basis/table buffer mismatch for {k!r} at index {idx}: "
                    f"{sd[k]!r} != {ref_t!r}; refusing to merge across incompatible bases."
                )
            continue
        other_t = sd[k]
        if not isinstance(other_t, torch.Tensor) or other_t.shape != ref_t.shape:
            shape = tuple(other_t.shape) if isinstance(other_t, torch.Tensor) else type(other_t).__name__
            raise ValueError(
                f"Shape mismatch for tensor {k!r} at index {idx}: "
                f"{shape} != {tuple(ref_t.shape)}"
            )
        if _is_strict_basis_buffer_key(k):
            if not torch.equal(other_t.detach().cpu(), ref_t.detach().cpu()):
                raise ValueError(
                    f"Basis/table buffer mismatch for {k!r} at index {idx}: "
                    "refusing to merge across incompatible HadaSmooth/SpellingBee bases."
                )
    return newly_dropped


def _stream_soup_state_dicts(
    paths: Sequence[Path],
    norm_w: Sequence[float],
    key_weight_fn: Optional[Callable[..., Optional[Sequence[float]]]],
    *,
    merge_method: str,
    dare_p: float,
    ties_density: float,
    dare_seed: int,
    config_merge_policy: Any = None,
) -> dict[str, Any]:
    """Memory-bounded N-checkpoint soup (K>=4): load one checkpoint at a time.

    Only the base checkpoint (needed for engram-probe equality and TIES/DARE
    task-vector arithmetic) and per-tensor fp32 accumulators stay resident;
    the N loaded checkpoints are discarded one by one instead of holding N
    full state dicts in RAM simultaneously.
    """
    torch = _get_torch()
    n = len(paths)
    method = str(merge_method).lower()
    base_sd, base_meta = _load_checkpoint_payload(paths[0])
    base_keys = set(base_sd.keys())
    dropped_optional: set[str] = set()
    bad = _find_nonfinite_keys(base_sd)
    if bad:
        raise RetentionGateError(
            f"non-finite (NaN/Inf) values in {paths[0]} tensors {bad[:5]}; refusing to merge "
            f"corrupted weights"
        )
    key_weights: dict[str, list[float]] = {}
    for k, ref_v in base_sd.items():
        kw = _call_key_weight_fn(key_weight_fn, k, ref_v)
        key_weights[k] = normalize_weights(kw, n) if kw is not None else list(norm_w)

    float_keys = [
        k
        for k, v in base_sd.items()
        if isinstance(v, torch.Tensor) and v.is_floating_point()
    ]
    ema_steps_keys = {k for k in float_keys if is_engram_ema_steps_key(k)}
    ema_steps_max = {
        k: base_sd[k].to(dtype=torch.float32).clone() for k in ema_steps_keys
    }
    nonfloat_keys = [
        k
        for k, v in base_sd.items()
        if isinstance(v, torch.Tensor) and not v.is_floating_point()
    ]
    dtypes = {k: base_sd[k].dtype for k in float_keys}
    nonfloat_info: dict[str, dict[str, Any]] = {}
    for k in nonfloat_keys:
        src_idx = max(range(n), key=lambda i: key_weights[k][i])
        nonfloat_info[k] = {"src_idx": src_idx, "value": None, "pending": []}
    probe_keys = [
        k
        for k in float_keys
        if is_engram_table_key(k) and not is_engram_ema_key(k) and base_sd[k].dim() > 0
    ]
    engram_identical = True
    backbone_keys = {k for k in float_keys if is_backbone_matrix_key(k, base_sd[k])}
    acc = {k: torch.zeros_like(base_sd[k], dtype=torch.float32) for k in float_keys}
    metas: list[dict[str, Any]] = [base_meta]

    def _process_common(idx: int, sd: dict[str, torch.Tensor], path: Path) -> None:
        nonlocal engram_identical
        if idx > 0:
            _validate_state_dict_shapes(
                base_sd, sd, idx, base_keys, dropped_optional=dropped_optional
            )
            bad_keys = [k for k in _find_nonfinite_keys(sd) if k not in dropped_optional]
            if bad_keys:
                raise RetentionGateError(
                    f"non-finite (NaN/Inf) values in {path} tensors {bad_keys[:5]}; "
                    f"refusing to merge corrupted weights"
                )
        for k in ema_steps_keys:
            if k in dropped_optional or k not in sd:
                continue
            ema_steps_max[k] = torch.maximum(
                ema_steps_max[k], sd[k].to(dtype=torch.float32)
            )
        for k in nonfloat_keys:
            if k in dropped_optional or k not in sd:
                continue
            info = nonfloat_info[k]
            t = sd[k]
            src_idx = info["src_idx"]
            if idx == src_idx:
                info["value"] = t.clone()
                for prev_idx, prev_t in info["pending"]:
                    if not torch.equal(prev_t, info["value"]):
                        if _is_strict_basis_buffer_key(k):
                            raise ValueError(
                                f"Basis/table buffer mismatch for {k!r} at checkpoint {prev_idx}: "
                                "refusing to merge across incompatible HadaSmooth/SpellingBee bases."
                            )
                        warnings.warn(
                            f"Non-floating buffer {k!r} differs at checkpoint {prev_idx}; "
                            f"keeping checkpoint {src_idx} buffer.",
                            RuntimeWarning,
                            stacklevel=2,
                        )
                info["pending"] = []
            elif info["value"] is None and idx < src_idx:
                info["pending"].append((idx, t.clone()))
            elif info["value"] is not None:
                if not torch.equal(t, info["value"]):
                    if _is_strict_basis_buffer_key(k):
                        raise ValueError(
                            f"Basis/table buffer mismatch for {k!r} at checkpoint {idx}: "
                            "refusing to merge across incompatible HadaSmooth/SpellingBee bases."
                        )
                    warnings.warn(
                        f"Non-floating buffer {k!r} differs at checkpoint {idx}; keeping "
                        f"checkpoint {src_idx} buffer.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
        if idx > 0 and engram_identical and probe_keys:
            for k in probe_keys:
                t = sd.get(k)
                ref = base_sd.get(k)
                if (
                    not isinstance(t, torch.Tensor)
                    or t.shape != ref.shape
                    or not t.is_floating_point()
                    or not torch.equal(t, ref)
                ):
                    engram_identical = False
                    break

    if method == "ties":
        sign_sums = {
            k: torch.zeros_like(base_sd[k], dtype=torch.float32) for k in backbone_keys
        }
        # Pass 1: linear accumulation for non-backbone keys; weighted trimmed task
        # vector sign sums for backbone matrices.
        for idx in range(n):
            if idx == 0:
                sd, path = base_sd, paths[0]
            else:
                sd, meta = _load_checkpoint_payload(paths[idx])
                metas.append(meta)
                path = paths[idx]
            _process_common(idx, sd, path)
            for k in float_keys:
                if k in dropped_optional or k in ema_steps_keys or k not in sd:
                    continue
                w = float(key_weights[k][idx])
                if w == 0.0:
                    continue
                if k in backbone_keys:
                    if idx == 0:
                        continue
                    delta = sd[k].to(dtype=torch.float32) - base_sd[k].to(dtype=torch.float32)
                    trimmed = _trim_task_vector(delta, float(ties_density))
                    sign_sums[k].add_(trimmed, alpha=w)
                else:
                    acc[k].add_(sd[k].to(dtype=torch.float32), alpha=w)
            if idx > 0:
                del sd
        validate_configs_compatible(metas, paths, policy=config_merge_policy)
        elected = {k: torch.sign(v) for k, v in sign_sums.items()}
        del sign_sums
        # Pass 2: reload each checkpoint and accumulate weighted trimmed task
        # vectors that agree with the elected sign.
        for idx in range(1, n):
            sd, _meta = _load_checkpoint_payload(paths[idx])
            for k in backbone_keys:
                if k in dropped_optional or k not in sd:
                    continue
                w = float(key_weights[k][idx])
                if w == 0.0:
                    continue
                delta = sd[k].to(dtype=torch.float32) - base_sd[k].to(dtype=torch.float32)
                trimmed = _trim_task_vector(delta, float(ties_density))
                sign_k = elected[k]
                agree = (torch.sign(trimmed) == sign_k) & (sign_k != 0) & (trimmed != 0)
                acc[k].add_(torch.where(agree, trimmed, torch.zeros_like(trimmed)), alpha=w)
            del sd
    else:
        if method == "dare" and dare_p > 0.0:
            for k in backbone_keys:
                acc[k].copy_(base_sd[k].to(dtype=torch.float32))
        for idx in range(n):
            if idx == 0:
                sd, path = base_sd, paths[0]
            else:
                sd, meta = _load_checkpoint_payload(paths[idx])
                metas.append(meta)
                path = paths[idx]
            _process_common(idx, sd, path)
            for k in float_keys:
                if k in dropped_optional or k in ema_steps_keys or k not in sd:
                    continue
                w = float(key_weights[k][idx])
                if w == 0.0:
                    continue
                if method == "linear" or dare_p <= 0.0 or k not in backbone_keys:
                    acc[k].add_(sd[k].to(dtype=torch.float32), alpha=w)
                else:
                    if idx == 0:
                        continue
                    delta = sd[k].to(dtype=torch.float32) - base_sd[k].to(dtype=torch.float32)
                    masked = _dare_masked_delta(
                        k, delta, float(dare_p), int(dare_seed), idx
                    )
                    acc[k].add_(masked, alpha=w)
            if idx > 0:
                del sd
        validate_configs_compatible(metas, paths, policy=config_merge_policy)

    if dropped_optional:
        warnings.warn(
            f"Dropping optional training-only aux key(s) absent from at least one "
            f"source checkpoint: {sorted(dropped_optional)}",
            RuntimeWarning,
            stacklevel=2,
        )

    merged_sd: dict[str, Any] = {}
    for k, ref in base_sd.items():
        if k in dropped_optional:
            continue
        if not isinstance(ref, torch.Tensor):
            merged_sd[k] = ref
        elif ref.is_floating_point():
            if k in ema_steps_keys:
                merged_sd[k] = ema_steps_max[k].to(dtype=dtypes[k])
                continue
            if method == "ties" and k in backbone_keys:
                val_f = base_sd[k].to(dtype=torch.float32) + acc[k]
            else:
                val_f = acc[k]
            merged_sd[k] = val_f.to(dtype=dtypes[k])
        else:
            val = nonfloat_info[k]["value"]
            merged_sd[k] = val if val is not None else ref.clone()

    engram_base = {k: base_sd[k] for k in probe_keys}
    return {
        "merged_sd": merged_sd,
        "metas": metas,
        "engram_base": engram_base,
        "engram_identical": engram_identical,
        "probe_keys": probe_keys,
        "dropped_optional_aux_keys": sorted(dropped_optional),
    }


def _load_engram_sources(
    paths: Sequence[Path], probe_keys: Sequence[str]
) -> list[dict[str, torch.Tensor]]:
    """Reload only floating Engram tensors for the retention probe (non-identical case)."""
    torch = _get_torch()
    out: list[dict[str, torch.Tensor]] = []
    for p in paths:
        sd, _meta = _load_checkpoint_payload(p)
        src = {}
        for k in probe_keys:
            t = sd.get(k)
            if isinstance(t, torch.Tensor) and t.is_floating_point():
                src[k] = t.detach()
        out.append(src)
        del sd
    return out


def merge_checkpoints(
    ckpt_paths: Sequence[str | Path],
    out_path: str | Path,
    *,
    weights: Optional[Sequence[float]] = None,
    alpha: Optional[float] = None,
    min_engram_retention: float = 0.80,
    engram_alpha: Optional[float] = None,
    engram_ple_alpha: Optional[float] = None,
    keep_engram_from: Optional[str | int] = None,
    retention_chunk_rows: int = 4096,
    component_alpha_map: Optional[Any] = None,
    component_group_alphas: Optional[Any] = None,
    adaptive_component_alpha: bool = False,
    merge_method: str = "linear",
    dare_p: float = 0.1,
    ties_density: float = 0.2,
    dare_seed: int = 0,
    config_merge_policy: Optional[Any] = None,
    structural_config_policy: Optional[Any] = None,
) -> dict[str, Any]:
    """Load N checkpoints, merge their `model_state_dict`, and atomically save to `out_path`.

    Engram safety controls:
      - `engram_alpha`: WiSE-FT only; Engram keys interpolate with this alpha
        instead of `alpha` (e.g. 1.0 keeps the fine-tuned Engram tables verbatim).
      - `engram_ple_alpha`: WiSE-FT only; EngramPLESite PLE-site tensors
        (gate_proj/out_proj/h_norm) interpolate with this alpha instead of
        `engram_alpha`, decoupling the PLE adapter from the engram tables. When
        unset, PLE keys follow `engram_alpha` when set, or the backbone `alpha`
        when `keep_engram_from` is used (only the frozen Engram tables keep the
        chosen source). Combinable with `engram_alpha` and with
        `keep_engram_from` (tables keep, PLE uses ple alpha).
      - `keep_engram_from`: 'base' | 'ft' | index; Engram keys (float params AND
        non-float buffers) are copied verbatim from that source for the frozen
        Engram tables, exempting them from averaging entirely; PLE adapters still
        interpolate at `alpha` unless `engram_ple_alpha` is explicitly set.
        Mutually exclusive with `engram_alpha`.
      - `min_engram_retention`: after merging, `engram_exclusive_retention` probes
        the fraction of source-exclusive **EngramTable** rows the merged checkpoint
        retains (PLE gate/out/norm tensors excluded); below this gate (default 0.80;
        0.0 disables) a `RetentionGateError` is raised and NO output file is written.
        One-hot ft copies (`--keep-engram-from ft`, `--engram-alpha 1.0`) are exempt.
      - `component_group_alphas`: named component-group alphas (`head`, `backbone`,
        `loop_ctrl`, `engram_ple`, `engram_table`) from JSON/mapping/`group=alpha`.
      - `config_merge_policy`: explicit structural config merge policy (see
        `parse_config_merge_policy`); e.g. `v31` lets conformal_decay_floor /
        engram_pre_coda_loop_decay adopt ft values and normalizes use_eot_doc_mask.

    Memory hygiene: heavy non-model payload keys (optimizer/scaler/data/rng
    state) are dropped immediately after each load, and the retention probe
    processes rows in chunks of `retention_chunk_rows`, so peak CPU RAM stays
    bounded by the model weights themselves rather than full training payloads.
    For N-checkpoint soups with K>=4 the merge streams one checkpoint at a time
    into fp32 accumulators instead of holding all N state dicts in RAM.
    Non-finite (NaN/Inf) weights in any source or in the merged result raise
    `RetentionGateError` immediately.
    """
    torch = _get_torch()
    paths = [Path(p) for p in ckpt_paths]
    if not paths:
        raise ValueError("ckpt_paths must be non-empty")

    if alpha is not None:
        if len(paths) != 2:
            raise ValueError(f"WiSE-FT --alpha requires exactly 2 checkpoints, got {len(paths)}")
        a = float(alpha)
        if not math.isfinite(a) or not (0.0 <= a <= 1.0):
            raise ValueError(f"alpha must be finite and in [0, 1], got {a}")
        norm_w = [1.0 - a, a]
        mode = "wise_ft"
    else:
        norm_w = normalize_weights(weights if weights is not None else [1.0] * len(paths), len(paths))
        mode = "soup"

    if not math.isfinite(min_engram_retention) or not (0.0 <= min_engram_retention <= 1.0):
        raise ValueError(
            f"min_engram_retention must be finite and in [0, 1], got {min_engram_retention}"
        )
    method = str(merge_method).lower()
    if method not in _MERGE_METHODS:
        raise ValueError(f"merge_method must be one of {_MERGE_METHODS}, got {merge_method!r}")
    if method == "slerp" and len(paths) != 2:
        raise ValueError(f"merge_method='slerp' requires exactly 2 checkpoints, got {len(paths)}")
    if not math.isfinite(float(dare_p)) or float(dare_p) < 0.0:
        raise ValueError(f"dare_p must be finite and >= 0, got {dare_p}")
    if float(dare_p) > 0.5:
        warnings.warn(
            f"dare_p={dare_p} > 0.5 has high variance p/(1-p); clamping to 0.5.",
            RuntimeWarning,
            stacklevel=2,
        )
    effective_dare_p = min(float(dare_p), 0.5)
    if not math.isfinite(float(ties_density)) or not (0.0 < float(ties_density) <= 1.0):
        raise ValueError(f"ties_density must be finite and in (0, 1], got {ties_density}")
    if engram_alpha is not None and keep_engram_from is not None:
        raise ValueError("engram_alpha and keep_engram_from are mutually exclusive")
    if engram_alpha is not None:
        if mode != "wise_ft":
            raise ValueError("engram_alpha requires WiSE-FT mode (exactly 2 checkpoints + alpha)")
        ea = float(engram_alpha)
        if not math.isfinite(ea) or not (0.0 <= ea <= 1.0):
            raise ValueError(f"engram_alpha must be finite and in [0, 1], got {ea}")
        engram_w: Optional[list[float]] = [1.0 - ea, ea]
        keep_idx: Optional[int] = None
    elif keep_engram_from is not None:
        keep_idx = _resolve_keep_engram_index(keep_engram_from, len(paths))
        engram_w = [1.0 if i == keep_idx else 0.0 for i in range(len(paths))]
    else:
        engram_w = None
        keep_idx = None

    # PLE gate alpha: decouples EngramPLESite gate_proj params from the tables.
    ple_w: Optional[list[float]] = None
    if engram_ple_alpha is not None:
        if mode != "wise_ft":
            raise ValueError(
                "engram_ple_alpha requires WiSE-FT mode (exactly 2 checkpoints + alpha)"
            )
        pa = float(engram_ple_alpha)
        if not math.isfinite(pa) or not (0.0 <= pa <= 1.0):
            raise ValueError(f"engram_ple_alpha must be finite and in [0, 1], got {pa}")
        ple_w = [1.0 - pa, pa]

    component_rules = parse_component_alpha_map(component_alpha_map) if component_alpha_map else []
    group_rules = parse_component_group_alphas(component_group_alphas) if component_group_alphas else []
    if (component_rules or group_rules or adaptive_component_alpha) and mode != "wise_ft":
        raise ValueError(
            "component_alpha_map / component_group_alphas / adaptive_component_alpha require WiSE-FT mode "
            "(exactly 2 checkpoints + alpha)"
        )
    if config_merge_policy is not None and structural_config_policy is not None:
        raise ValueError(
            "Pass only one of config_merge_policy / structural_config_policy"
        )
    merged_config_policy = (
        config_merge_policy
        if config_merge_policy is not None
        else structural_config_policy
    )
    parsed_config_policy = parse_config_merge_policy(merged_config_policy)

    adaptive_cache: dict[str, Any] = {"median": None, "alphas": {}}

    def _adaptive_median() -> float:
        if adaptive_cache["median"] is not None:
            return float(adaptive_cache["median"])
        if not adaptive_component_alpha:
            adaptive_cache["median"] = 0.0
            return 0.0
        if not state_dicts:
            raise ValueError("adaptive_component_alpha requires loaded checkpoints")
        base_sd, ft_sd = state_dicts[0], state_dicts[1]
        drifts: list[float] = []
        for k, ref in base_sd.items():
            if not isinstance(ref, torch.Tensor) or not ref.is_floating_point():
                continue
            other = ft_sd.get(k)
            if not isinstance(other, torch.Tensor) or other.shape != ref.shape:
                continue
            b = ref.detach().to(dtype=torch.float32)
            d = other.detach().to(dtype=torch.float32) - b
            bn = float(b.norm().item())
            dn = float(d.norm().item())
            if not (math.isfinite(bn) and math.isfinite(dn)):
                continue
            s = (dn / bn) if bn > 1e-12 else dn
            if math.isfinite(s) and s > 0.0:
                drifts.append(s)
        if not drifts:
            adaptive_cache["median"] = 0.0
            return 0.0
        drifts.sort()
        med = drifts[len(drifts) // 2]
        adaptive_cache["median"] = float(med)
        return float(med)

    def _adaptive_weights(key: str) -> Optional[Sequence[float]]:
        if not adaptive_component_alpha:
            return None
        cache = adaptive_cache["alphas"]
        if key in cache:
            return cache[key]
        if not state_dicts or len(state_dicts) != 2:
            return None
        base_t = state_dicts[0].get(key)
        ft_t = state_dicts[1].get(key)
        if (
            not isinstance(base_t, torch.Tensor)
            or not isinstance(ft_t, torch.Tensor)
            or not base_t.is_floating_point()
            or base_t.shape != ft_t.shape
        ):
            return None
        b = base_t.detach().to(dtype=torch.float32)
        d = ft_t.detach().to(dtype=torch.float32) - b
        bn = float(b.norm().item())
        dn = float(d.norm().item())
        s = (dn / bn) if bn > 1e-12 else dn
        if not math.isfinite(s):
            alpha_c = 0.0
        elif s <= 1e-12:
            alpha_c = float(alpha)
        else:
            med = _adaptive_median()
            if med <= 0.0 or not math.isfinite(med):
                alpha_c = float(alpha)
            else:
                alpha_c = max(0.0, min(1.0, float(alpha) * med / s))
        w = [1.0 - alpha_c, alpha_c]
        cache[key] = w
        return w

    def key_weight_fn(key: str, tensor: Any = None) -> Optional[Sequence[float]]:
        if tensor is None and state_dicts:
            tensor = state_dicts[0].get(key)
        # P1-12: allow explicit regex component_rules (non-group patterns) to
        # override engram_uni cleanly even when --keep-engram-from / --engram-alpha
        # protects engram_hash.
        if is_engram_uni_key(key) and component_rules:
            for _pat_str, pat, a_val in component_rules:
                if not isinstance(pat, _NamedGroupPattern) and pat.search(key):
                    return [1.0 - a_val, a_val]
        if is_engram_table_key(key):
            if engram_w is not None:
                return engram_w
        if is_engram_key(key):
            # PLE adapter params get their own alpha when set (decoupled from
            # tables). Otherwise, in WiSE-FT mode with --keep-engram-from, PLE
            # tensors interpolate at the backbone alpha while only the frozen
            # Engram tables keep the chosen source verbatim.
            if is_engram_ple_key(key):
                if ple_w is not None:
                    return ple_w
                if keep_idx is not None and mode == "wise_ft":
                    return norm_w
            if keep_idx is not None:
                return engram_w
            if engram_w is not None:
                return engram_w
        group = classify_component_group(key, tensor)
        for g_name, g_alpha in group_rules:
            if group == g_name:
                return [1.0 - g_alpha, g_alpha]
        for _pat_str, pat, a_val in component_rules:
            matched = (
                pat.search(key, tensor)
                if isinstance(pat, _NamedGroupPattern)
                else pat.search(key)
            )
            if matched:
                return [1.0 - a_val, a_val]
        aw = _adaptive_weights(key)
        if aw is not None:
            return aw
        return None

    # Load one checkpoint at a time and drop heavy non-model payload keys
    # (optimizer/scaler/data/rng state) immediately so peak RAM stays bounded
    # by the model weights instead of full training payloads.
    metas: list[dict[str, Any]] = []
    state_dicts: list[dict[str, torch.Tensor]] = []
    engram_probe_sources: list[dict[str, torch.Tensor]] = []
    probe_keys: list[str] = []
    dropped_optional_aux_keys: list[str] = []
    use_streaming = mode == "soup" and len(paths) >= 4
    if use_streaming:
        stream_res = _stream_soup_state_dicts(
            paths,
            norm_w,
            key_weight_fn,
            merge_method=method,
            dare_p=effective_dare_p,
            ties_density=float(ties_density),
            dare_seed=int(dare_seed),
            config_merge_policy=parsed_config_policy,
        )
        merged_sd = stream_res["merged_sd"]
        metas = stream_res["metas"]
        probe_keys = stream_res["probe_keys"]
        dropped_optional_aux_keys = list(stream_res.get("dropped_optional_aux_keys", []))
        if probe_keys:
            if stream_res["engram_identical"]:
                # All source Engram tensors are identical: repeat the base dict
                # so the probe's identity fast-path runs in O(1) without copies.
                engram_probe_sources = [stream_res["engram_base"]] * len(paths)
            else:
                engram_probe_sources = _load_engram_sources(paths, probe_keys)
        else:
            engram_probe_sources = [{} for _ in paths]
    else:
        for p in paths:
            sd, meta = _load_checkpoint_payload(p)
            state_dicts.append(sd)
            metas.append(meta)
            del sd
        validate_configs_compatible(metas, paths, policy=parsed_config_policy)
        # Non-finite weights must fail immediately, never merge silently.
        for p, sd in zip(paths, state_dicts):
            bad = _find_nonfinite_keys(sd)
            if bad:
                raise RetentionGateError(
                    f"non-finite (NaN/Inf) values in {p} tensors {bad[:5]}; refusing to merge "
                    f"corrupted weights"
                )
        merged_sd = merge_state_dicts(
            state_dicts,
            norm_w,
            key_weight_fn=key_weight_fn,
            merge_method=method,
            dare_p=effective_dare_p,
            ties_density=float(ties_density),
            dare_seed=int(dare_seed),
            dropped_aux_keys_out=dropped_optional_aux_keys,
        )
        engram_probe_sources = state_dicts
        probe_keys = [
            k
            for k, v in state_dicts[0].items()
            if is_engram_table_key(k)
            and not is_engram_ema_key(k)
            and isinstance(v, torch.Tensor)
            and v.is_floating_point()
        ]

    bad_merged = _find_nonfinite_keys(merged_sd)
    if bad_merged:
        raise RetentionGateError(
            f"non-finite (NaN/Inf) values produced in merged tensors {bad_merged[:5]}; "
            f"refusing to write {out_path}"
        )

    # Exclusive-fact retention gate (arXiv:2612.30467): probe BEFORE writing
    # anything so a rejected merge leaves no artifact behind.
    # When --keep-engram-from ft (or an explicit soup source) is set, Engram keys
    # are copied verbatim from that source (zero cross-source averaging), so exempt
    # those keys from self-rejection under the cross-source retention gate (e.g. when
    # SFT weight decay slightly lowers ft norms below base norms). Keeping "base" in
    # WiSE-FT still checks against discarding ft-exclusive facts unless
    # --min-engram-retention 0 is passed explicitly.
    retention_probe: Optional[dict[str, Any]] = None
    if min_engram_retention > 0.0 or bool(probe_keys):
        rep_key = next(
            (k for k in probe_keys if not is_engram_ple_gate_key(k)),
            probe_keys[0] if probe_keys else "",
        )
        rep_tensor = (
            engram_probe_sources[0].get(rep_key)
            if rep_key and engram_probe_sources
            else None
        )
        kw_rep = _call_key_weight_fn(key_weight_fn, rep_key, rep_tensor) if rep_key else None
        probe_weights = (
            normalize_weights(kw_rep, len(paths)) if kw_rep is not None else norm_w
        )
        retention_probe = engram_exclusive_retention(
            engram_probe_sources,
            merged_sd,
            probe_weights,
            key_weight_fn=key_weight_fn,
            chunk_rows=retention_chunk_rows,
        )
        exempt_keep = keep_idx is not None and not (mode == "wise_ft" and keep_idx == 0)
        if exempt_keep:
            retention_probe["gate_exempt"] = True
            retention_probe["keep_engram_from"] = str(keep_engram_from)
            retention_probe["gate_passed"] = True
        else:
            retention_probe["gate_exempt"] = False
            gate_passed = (
                min_engram_retention <= 0.0
                or retention_probe["retention"] >= min_engram_retention
            )
            retention_probe["gate_passed"] = gate_passed
            if not gate_passed:
                if keep_idx is not None:
                    guidance = (
                        f"--keep-engram-from {keep_engram_from!r} discarded fine-tuned Engram rows. "
                        f"Pass --keep-engram-from ft to preserve fine-tuned Engram weights verbatim, "
                        f"or pass --min-engram-retention 0 to explicitly discard them."
                    )
                elif engram_alpha is not None:
                    guidance = (
                        f"Adjust --engram-alpha (currently {engram_alpha}) closer to 1.0, "
                        f"pass --keep-engram-from ft to copy fine-tuned Engram weights verbatim "
                        f"(exempting them from the averaging retention gate), or "
                        f"pass --min-engram-retention 0 to disable the gate."
                    )
                else:
                    guidance = (
                        "Pass --keep-engram-from ft to copy fine-tuned Engram weights verbatim "
                        "(exempting them from the averaging retention gate), adjust "
                        "--engram-alpha, or pass --min-engram-retention 0 to disable the gate."
                    )
                raise RetentionGateError(
                    f"engram exclusive-fact retention {retention_probe['retention']:.4f} "
                    f"< required {min_engram_retention:.4f} "
                    f"({retention_probe['retained_rows']}/{retention_probe['contested_rows']} "
                    f"exclusive rows retained); refusing to write {out_path}. {guidance}"
                )


    # Preserve metadata from the first (base) checkpoint (heavy keys already dropped).
    base_pl = metas[0]
    out_payload: dict[str, Any] = {}
    for k, v in base_pl.items():
        out_payload[k] = dict(v) if k == "config" and isinstance(v, dict) else v
    if parsed_config_policy and isinstance(out_payload.get("config"), dict):
        _apply_config_merge_policy(out_payload["config"], metas, parsed_config_policy)

    # Propagate effective max trained loops across merged checkpoints: an unset
    # max_trained_loops means the source's default_num_loops, so an unset R=8 base
    # merged with an explicit R=4 ft keeps R=8 instead of silently clamping to 4.
    if isinstance(out_payload.get("config"), dict):
        effective_mtls: list[int] = []
        explicit_any = False
        for pl in metas:
            cfg_d = pl.get("config")
            if not isinstance(cfg_d, dict):
                continue
            mtl = int(cfg_d.get("max_trained_loops") or 0)
            if mtl > 0:
                explicit_any = True
                effective_mtls.append(mtl)
            else:
                dnl = int(cfg_d.get("default_num_loops") or 0)
                if dnl > 0:
                    effective_mtls.append(dnl)
        if explicit_any and effective_mtls:
            max_mtl = max(effective_mtls)
            max_loops_cap = int(out_payload["config"].get("max_loops") or 0)
            if max_loops_cap > 0:
                max_mtl = min(max_mtl, max_loops_cap)
            out_payload["config"]["max_trained_loops"] = max_mtl

    # P1-12: Post-merge FP32 Output Embedding Centering (arXiv:2601.02031) when
    # use_oec=True so SLERP/TIES/DARE or BF16 rounding never leaves column-mean drift.
    oec_recentered = False
    if (
        isinstance(out_payload.get("config"), dict)
        and bool(out_payload["config"].get("use_oec", False))
        and "tok_emb.weight" in merged_sd
        and isinstance(merged_sd["tok_emb.weight"], torch.Tensor)
        and merged_sd["tok_emb.weight"].is_floating_point()
        and merged_sd["tok_emb.weight"].ndim == 2
    ):
        w_tok = merged_sd["tok_emb.weight"]
        w_f = w_tok.to(dtype=torch.float32)
        delta = w_f.mean(dim=0, keepdim=True)
        if w_tok.dtype == torch.float32:
            merged_sd["tok_emb.weight"] = w_f - delta
        else:
            merged_sd["tok_emb.weight"] = (w_f - delta).to(dtype=w_tok.dtype)
        oec_recentered = True

    if (
        "loop_mtp_proj.weight" in dropped_optional_aux_keys
        and isinstance(out_payload.get("config"), dict)
        and float(out_payload["config"].get("loop_mtp_weight") or 0.0) != 0.0
    ):
        # Keep merged config loadable with strict=True when training-only
        # loop_mtp_proj.weight was dropped from the merged state_dict (P0-01).
        out_payload["config"]["loop_mtp_weight"] = 0.0

    out_payload["model_state_dict"] = merged_sd
    out_payload["merge_meta"] = {
        "mode": mode,
        "sources": [str(p) for p in paths],
        "weights": norm_w,
        "alpha": float(alpha) if alpha is not None else None,
        "engram_alpha": float(engram_alpha) if engram_alpha is not None else None,
        "engram_ple_alpha": float(engram_ple_alpha) if engram_ple_alpha is not None else None,
        "engram_ple_alpha_effective": (
            float(engram_ple_alpha)
            if engram_ple_alpha is not None
            else (
                float(alpha)
                if (keep_idx is not None and mode == "wise_ft" and alpha is not None)
                else None
            )
        ),
        "keep_engram_from": (keep_idx if keep_engram_from is not None else None),
        "min_engram_retention": float(min_engram_retention),
        "engram_retention": retention_probe,
        "merge_method": method,
        "dare_p": effective_dare_p if method == "dare" else None,
        "dare_seed": int(dare_seed) if method == "dare" else None,
        "ties_density": float(ties_density) if method == "ties" else None,
        "component_alpha_map": (
            [{"pattern": p, "alpha": a} for p, _c, a in component_rules]
            if component_rules
            else None
        ),
        "component_group_alphas": (
            [{"group": g, "alpha": a} for g, a in group_rules]
            if group_rules
            else None
        ),
        "config_merge_policy": parsed_config_policy or None,
        "adaptive_component_alpha": bool(adaptive_component_alpha),
        "adaptive_median_drift": (
            adaptive_cache["median"] if adaptive_component_alpha else None
        ),
        "streamed_soup": bool(use_streaming),
        "dropped_optional_aux_keys": list(dropped_optional_aux_keys),
        "oec_recentered": bool(oec_recentered),
        "source_steps": [pl.get("step") for pl in metas],
        "source_tokens_seen": [pl.get("tokens_seen") for pl in metas],
        "max_trained_loops": (
            out_payload["config"].get("max_trained_loops")
            if isinstance(out_payload.get("config"), dict)
            else None
        ),
    }

    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + f".{os.getpid()}.tmp")
    try:
        torch.save(out_payload, tmp)
        os.replace(tmp, dst)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return out_payload


# ---------------------------------------------------------------------------
# Eval gate: promote a merged checkpoint only when it matches the baseline
# ---------------------------------------------------------------------------


def extract_eval_metric(summary: dict[str, Any]) -> tuple[Optional[str], Optional[float]]:
    """Extract the headline metric from an eval summary JSON dict.

    Supports the eval_mc.py --out-json shape (top-level `mean_acc_norm` /
    `mean_acc`) and the eval_reasoning.py --output shape (`runs[*].mean_acc`).
    Returns (metric_name, value) or (None, None) when no metric is present.
    """
    if not isinstance(summary, dict):
        return None, None
    for key in ("mean_acc_norm", "mean_acc"):
        val = summary.get(key)
        # P2-9: bool is an int subclass — never accept it as a metric.
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
            return key, float(val)
    runs = summary.get("runs")
    if isinstance(runs, list) and runs:
        vals = [
            float(r["mean_acc"])
            for r in runs
            if isinstance(r, dict)
            and isinstance(r.get("mean_acc"), (int, float))
            and not isinstance(r.get("mean_acc"), bool)
            and math.isfinite(float(r["mean_acc"]))
        ]
        if vals:
            return "reasoning_mean_acc", sum(vals) / len(vals)
    return None, None


def extract_eval_metric_from_json(
    json_path: Any,
) -> tuple[Optional[str], Optional[float]]:
    """Torch-free metric extraction from an eval summary JSON file (P2-21).

    This helper does not import torch, so shell runners can read one scalar from
    eval_mc.py / eval_reasoning.py output JSONs without loading torch on shared
    CPU RAM. Accepts a path or an already-loaded dict.
    """
    if isinstance(json_path, dict):
        return extract_eval_metric(json_path)
    with open(json_path, "r", encoding="utf-8") as f:
        summary = json.load(f)
    return extract_eval_metric(summary)


def extract_loop_accs(summary: dict[str, Any]) -> dict[int, float]:
    """Map num_loops -> mean acc from multi-loop eval summary JSONs (P1-4, P2-9).

    Supports:
      - eval_reasoning.py --num-loops 4,6,8 output: runs[*].num_loops / mean_acc.
      - eval_mc.py --loop-ensemble 4,6,8 output: tasks[*].ensemble.per_loop[*]
        (num_loops / acc_norm with acc fallback), averaged over tasks.
    Bool values are rejected (bool is an int subclass). Non-finite accs are
    KEPT as NaN/Inf entries (P2-9) so the eval gate fails on them cleanly
    instead of silently dropping the loop. Returns {} when no multi-loop
    results are present.
    """
    per_loop: dict[int, list[float]] = {}
    if not isinstance(summary, dict):
        return {}

    def _add(nl: Any, acc: Any) -> None:
        if isinstance(nl, bool) or isinstance(acc, bool):
            return
        if isinstance(nl, (int, float)) and isinstance(acc, (int, float)):
            if math.isfinite(float(nl)) and int(nl) >= 1:
                per_loop.setdefault(int(nl), []).append(float(acc))

    runs = summary.get("runs")
    if isinstance(runs, list):
        for r in runs:
            if isinstance(r, dict):
                _add(r.get("num_loops"), r.get("mean_acc"))
    tasks = summary.get("tasks")
    if isinstance(tasks, list):
        for t in tasks:
            if not isinstance(t, dict):
                continue
            ens = t.get("ensemble")
            if not isinstance(ens, dict):
                continue
            per = ens.get("per_loop")
            if isinstance(per, list):
                for pl in per:
                    if not isinstance(pl, dict):
                        continue
                    # P2-9/P2-7: prefer acc_norm (matches the eval_mc headline
                    # metric), fall back to acc. A NaN/Inf acc_norm with no
                    # finite acc fallback must PROPAGATE the NaN (kept by _add)
                    # so the gate fails closed instead of dropping the loop.
                    acc_val = pl.get("acc_norm")
                    if isinstance(acc_val, bool) or not isinstance(acc_val, (int, float)):
                        acc_val = pl.get("acc")
                    elif not math.isfinite(float(acc_val)):
                        alt = pl.get("acc")
                        if (
                            isinstance(alt, (int, float))
                            and not isinstance(alt, bool)
                            and math.isfinite(float(alt))
                        ):
                            acc_val = alt
                        # else: keep the NaN/Inf so the gate fails closed.
                    _add(pl.get("num_loops"), acc_val)
    return {k: sum(v) / len(v) for k, v in per_loop.items() if v}


def eval_gate_decision(
    candidate: dict[str, Any],
    baseline: dict[str, Any],
    *,
    tol: float = 0.0,
    loop_tol: Optional[float] = None,
    loop_pair: Optional[tuple[int, int]] = None,
    reasoning_candidate: Optional[dict[str, Any]] = None,
    reasoning_baseline: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Decide whether a merged candidate eval matches the unmerged baseline.

    PROMOTE when both summaries yield a metric and
    candidate >= baseline - tol. Any missing/unparseable metric REJECTS (safe
    default: fall back to the unmerged checkpoint).

    P1-4/P1-6 loop monotonicity: when the BASELINE has multi-loop results
    (>= 2 distinct loop counts), the r_lo -> r_hi pair is auto-detected as
    (min, max) of the baseline loop counts (or taken from an explicit
    `loop_pair`), and the candidate MUST have finite results for both: a
    missing or non-finite candidate loop result FAILS the gate
    (never silently skips the check). When both sides have the pair, the
    candidate's r_hi acc must not regress vs the baseline's r_hi acc and must
    not drop below its own r_lo acc, each within `loop_tol` (default: `tol`).
    Single-loop baselines skip the check entirely (legacy behavior).
    """
    if reasoning_candidate is not None or reasoning_baseline is not None:
        if reasoning_candidate is None or reasoning_baseline is None:
            return {
                "promote": False,
                "reason": "reasoning_eval_missing",
                "tol": float(tol),
            }
        primary = eval_gate_decision(
            candidate, baseline, tol=tol, loop_tol=loop_tol, loop_pair=loop_pair
        )
        reasoning = eval_gate_decision(
            reasoning_candidate,
            reasoning_baseline,
            tol=tol,
            loop_tol=loop_tol,
            loop_pair=None,
        )
        combined = dict(primary)
        combined["evals"] = {"mc": primary, "reasoning": reasoning}
        combined["promote"] = bool(primary["promote"] and reasoning["promote"])
        if combined["promote"]:
            combined["reason"] = "ok"
        elif not primary["promote"]:
            combined["reason"] = primary.get("reason", "rejected")
        else:
            combined["reason"] = f"reasoning:{reasoning.get('reason', 'rejected')}"
        return combined
    cand_name, cand_val = extract_eval_metric(candidate)
    base_name, base_val = extract_eval_metric(baseline)
    decision: dict[str, Any] = {
        "candidate_metric": cand_name,
        "candidate_value": cand_val,
        "baseline_metric": base_name,
        "baseline_value": base_val,
        "tol": float(tol),
    }
    if cand_val is None or base_val is None:
        decision["promote"] = False
        decision["reason"] = "metric_missing"
        return decision
    if cand_name != base_name:
        decision["promote"] = False
        decision["reason"] = f"metric_mismatch:{cand_name}!={base_name}"
        return decision
    promote = bool(cand_val >= base_val - float(tol))
    decision["promote"] = promote
    decision["reason"] = "ok" if promote else "below_baseline"
    decision["delta"] = round(cand_val - base_val, 6)

    # P1-6: loop monotonicity check. Trigger: baseline has multi-loop results
    # (or an explicit loop_pair was requested).
    eff_loop_tol = float(tol) if loop_tol is None else float(loop_tol)
    cand_loops = extract_loop_accs(candidate)
    base_loops = extract_loop_accs(baseline)
    pair: Optional[tuple[int, int]] = None
    if loop_pair is not None and len(loop_pair) == 2:
        pair = (int(loop_pair[0]), int(loop_pair[1]))
    elif len(base_loops) >= 2:
        keys = sorted(base_loops)
        pair = (keys[0], keys[-1])
    if pair is not None:
        lo_r, hi_r = pair
        loop_check: dict[str, Any] = {
            "r_lo": lo_r,
            "r_hi": hi_r,
            "loop_tol": eff_loop_tol,
            "baseline_loops": sorted(base_loops),
            "candidate_loops": sorted(cand_loops),
        }
        def _finite(loops: dict[int, float], key: int) -> bool:
            return key in loops and math.isfinite(loops[key])

        missing = [
            side
            for side, loops in (("baseline", base_loops), ("candidate", cand_loops))
            if not _finite(loops, lo_r) or not _finite(loops, hi_r)
        ]
        if missing:
            # P1-6: missing (or non-finite) loop results on either side MUST
            # fail the gate, never silently skip.
            loop_check["ok"] = False
            loop_check["missing"] = missing
            decision["loop_check"] = loop_check
            decision["promote"] = False
            decision["reason"] = "loop_metric_missing:" + "+".join(missing)
            return decision
        # P2-9: any OTHER expected loop that is NaN/Inf also fails the gate
        # cleanly (extract_loop_accs keeps non-finite entries precisely so they
        # cannot be dropped silently).
        nonfinite: list[str] = []
        for side, loops in (("baseline", base_loops), ("candidate", cand_loops)):
            for k, v in loops.items():
                if math.isfinite(v):
                    continue
                if side == "baseline" or k in base_loops:
                    nonfinite.append(side)
                    break
        if nonfinite:
            loop_check["ok"] = False
            loop_check["nonfinite"] = nonfinite
            decision["loop_check"] = loop_check
            decision["promote"] = False
            decision["reason"] = "loop_metric_nonfinite:" + "+".join(nonfinite)
            return decision
        loop_check.update(
            {
                "candidate_r_lo": cand_loops[lo_r],
                "candidate_r_hi": cand_loops[hi_r],
                "baseline_r_lo": base_loops[lo_r],
                "baseline_r_hi": base_loops[hi_r],
                "candidate_r_hi_minus_r_lo": round(cand_loops[hi_r] - cand_loops[lo_r], 6),
                "baseline_r_hi_minus_r_lo": round(base_loops[hi_r] - base_loops[lo_r], 6),
                "candidate_r_hi_minus_baseline_r_hi": round(
                    cand_loops[hi_r] - base_loops[hi_r], 6
                ),
                "candidate_r_lo_minus_baseline_r_lo": round(
                    cand_loops[lo_r] - base_loops[lo_r], 6
                ),
            }
        )
        mono_ok = bool(cand_loops[hi_r] >= cand_loops[lo_r] - eff_loop_tol)
        hi_nonreg_ok = bool(cand_loops[hi_r] >= base_loops[hi_r] - eff_loop_tol)
        lo_nonreg_ok = bool(cand_loops[lo_r] >= base_loops[lo_r] - eff_loop_tol)
        # A merged candidate that strictly beats the baseline on EVERY evaluated
        # loop is a clear win even if r_hi < r_lo (e.g. small r8-r4 noise).
        # Do not reject that clear win on monotonicity alone.
        all_loops_win = bool(
            base_loops
            and all(
                k in cand_loops
                and math.isfinite(cand_loops[k])
                and cand_loops[k] > base_loops[k]
                for k in base_loops
            )
        )
        loop_check["monotonic_ok"] = mono_ok
        loop_check["all_loops_win"] = all_loops_win
        loop_check["hi_non_regression_ok"] = hi_nonreg_ok
        loop_check["r_lo_non_regression_ok"] = lo_nonreg_ok
        loop_check["non_regression_ok"] = hi_nonreg_ok and lo_nonreg_ok
        loop_check["ok"] = mono_ok and hi_nonreg_ok and lo_nonreg_ok
        decision["loop_check"] = loop_check
        if promote and not loop_check["ok"]:
            if (
                not mono_ok
                and hi_nonreg_ok
                and lo_nonreg_ok
                and all_loops_win
            ):
                loop_check["monotonicity_waived"] = True
                loop_check["monotonicity_waived_reason"] = "candidate_beats_baseline_all_loops"
                loop_check["ok"] = True
            else:
                decision["promote"] = False
                if not mono_ok:
                    decision["reason"] = "loop_monotonicity"
                elif not hi_nonreg_ok:
                    decision["reason"] = "loop_r8_below_baseline"
                else:
                    decision["reason"] = f"loop_r{lo_r}_below_baseline"
    return decision


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="WiSE-FT 2-checkpoint interpolation & N-checkpoint Model Souping"
    )
    p.add_argument("--base-ckpt", type=str, default="", help="Base checkpoint for WiSE-FT (weight 1 - alpha)")
    p.add_argument("--ft-ckpt", type=str, default="", help="Fine-tuned checkpoint for WiSE-FT (weight alpha)")
    p.add_argument(
        "--alpha",
        type=float,
        default=None,
        help="WiSE-FT interpolation factor in [0, 1]: (1 - alpha) * base + alpha * ft",
    )
    p.add_argument(
        "--ckpts",
        type=str,
        nargs="+",
        default=None,
        help="List of checkpoints for N-checkpoint Model Souping",
    )
    p.add_argument(
        "--weights",
        type=float,
        nargs="+",
        default=None,
        help="Optional weights for --ckpts (normalized to sum to 1.0; default: uniform)",
    )
    p.add_argument("--out", type=str, default="", help="Output merged checkpoint path (.pt)")
    # Engram safety controls
    p.add_argument(
        "--engram-alpha",
        type=float,
        default=None,
        help="WiSE-FT only: interpolation factor for Engram keys instead of --alpha "
        "(e.g. 1.0 keeps the fine-tuned Engram tables verbatim). Mutually exclusive "
        "with --keep-engram-from.",
    )
    p.add_argument(
        "--engram-ple-alpha",
        type=float,
        default=None,
        help="WiSE-FT only: interpolation factor for EngramPLESite PLE-site tensors "
        "(gate_proj/out_proj/h_norm) instead of --engram-alpha, decoupling the PLE "
        "adapter from the engram tables. When unset, PLE keys follow --engram-alpha. "
        "With --keep-engram-from and no --engram-alpha, PLE keys interpolate at "
        "the backbone --alpha while only frozen Engram tables keep. Combinable with "
        "--engram-alpha and --keep-engram-from (tables keep).",
    )
    p.add_argument(
        "--keep-engram-from",
        type=str,
        default=None,
        help="Exempt Engram keys from averaging: copy them verbatim from 'base', 'ft', "
        "or a checkpoint index. Mutually exclusive with --engram-alpha.",
    )
    p.add_argument(
        "--min-engram-retention",
        type=float,
        default=0.80,
        help="Exclusive-fact retention gate: reject the merge (no output written, "
        "exit 3) when the merged checkpoint retains less than this fraction of "
        "source-exclusive Engram rows (default 0.80; 0.0 disables).",
    )
    p.add_argument(
        "--retention-chunk-rows",
        type=int,
        default=4096,
        help="Row chunk size for the fp32 retention probe (bounds peak CPU RAM; "
        "default 4096).",
    )
    p.add_argument(
        "--component-alpha-map",
        type=str,
        default="",
        help="WiSE-FT only: component-wise alpha overrides matching state-dict keys. "
        "Accepts a JSON object {'regex'|'group': alpha, ...} or comma-separated "
        "regex=alpha entries. Named groups: head, backbone, loop_ctrl, engram_ple, "
        "engram_table.",
    )
    p.add_argument(
        "--component-group-alphas",
        "--group-alpha-map",
        dest="component_group_alphas",
        type=str,
        default="",
        help="WiSE-FT only: named component-group alphas (JSON/mapping or "
        "group=alpha). Groups: head, backbone, loop_ctrl, engram_ple, engram_table.",
    )
    p.add_argument(
        "--config-merge-policy",
        "--structural-config-policy",
        "--config-policy",
        dest="config_merge_policy",
        type=str,
        default="",
        help="Structural config merge policy: strict (default), v31/forward_from_ft "
        "(allow conformal_decay_floor / engram_pre_coda_loop_decay to adopt ft values "
        "and normalize use_eot_doc_mask), or JSON/key=action entries "
        "(key=strict|ft|base|normalize).",
    )
    p.add_argument(
        "--allow-forward-config-from-ft",
        action="store_true",
        help="Alias for --config-merge-policy v31.",
    )
    p.add_argument(
        "--adaptive-component-alpha",
        action="store_true",
        help="WiSE-FT only: scale each component's alpha by median(s)/s_c where "
        "s_c = ||theta_ft,c - theta_base,c|| / ||theta_base,c|| (clipped to [0, 1]).",
    )
    p.add_argument(
        "--merge-method",
        type=str,
        default="linear",
        choices=list(_MERGE_METHODS),
        help="Merge method for 2D backbone matrices (norms/engram/embeddings/loop "
        "controls always use component linear rules). default: linear",
    )
    p.add_argument(
        "--dare-p",
        type=float,
        default=0.1,
        help="DARE drop probability (clamped to <= 0.5; default 0.1).",
    )
    p.add_argument(
        "--ties-density",
        type=float,
        default=0.2,
        help="TIES top-k density fraction per task vector in (0, 1] (default 0.2).",
    )
    p.add_argument(
        "--dare-seed",
        type=int,
        default=0,
        help="Deterministic seed for DARE drop masks (default 0).",
    )
    # Eval gate mode
    p.add_argument(
        "--eval-gate",
        action="store_true",
        help="Compare two eval summary JSONs instead of merging: exit 0 = PROMOTE "
        "(candidate >= baseline - --eval-tol), exit 4 = REJECT.",
    )
    p.add_argument("--candidate-eval-json", type=str, default="", help="Eval summary JSON of the merged candidate")
    p.add_argument("--baseline-eval-json", type=str, default="", help="Eval summary JSON of the unmerged baseline")
    p.add_argument(
        "--eval-tol",
        type=float,
        default=0.0,
        help="Tolerance for --eval-gate: candidate metric may drop by at most this much",
    )
    p.add_argument(
        "--eval-loop-tol",
        type=float,
        default=None,
        help=(
            "Tolerance for the loop monotonicity check in --eval-gate when "
            "multi-loop results exist (default: same as --eval-tol). The "
            "candidate's r_hi acc must not regress vs the baseline's r_hi acc "
            "and must not drop below its own r_lo acc beyond this tolerance."
        ),
    )
    p.add_argument(
        "--eval-loop-pair",
        type=str,
        default="",
        help=(
            "Explicit 'LO,HI' loop pair for the --eval-gate monotonicity check "
            "(e.g. '4,8' or '2,4'). Default: auto-detect (min, max) from the "
            "baseline's multi-loop results. When the baseline has multi-loop "
            "results, a missing/non-finite candidate loop result REJECTS."
        ),
    )
    p.add_argument(
        "--reasoning-candidate-eval-json",
        "--candidate-reasoning-eval-json",
        dest="reasoning_candidate_eval_json",
        type=str,
        default="",
        help="Optional second (reasoning) candidate eval JSON for dual-eval gating; "
        "requires --reasoning-baseline-eval-json.",
    )
    p.add_argument(
        "--reasoning-baseline-eval-json",
        "--baseline-reasoning-eval-json",
        dest="reasoning_baseline_eval_json",
        type=str,
        default="",
        help="Optional second (reasoning) baseline eval JSON for dual-eval gating.",
    )
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)

    if args.eval_gate:
        if not args.candidate_eval_json or not args.baseline_eval_json:
            print("error: --eval-gate requires --candidate-eval-json and --baseline-eval-json", file=sys.stderr)
            return 2
        loop_pair: Optional[tuple[int, int]] = None
        if args.eval_loop_pair.strip():
            parts = [p.strip() for p in args.eval_loop_pair.split(",") if p.strip()]
            if len(parts) != 2:
                print(
                    f"error: --eval-loop-pair must be 'LO,HI', got {args.eval_loop_pair!r}",
                    file=sys.stderr,
                )
                return 2
            try:
                loop_pair = (int(parts[0]), int(parts[1]))
            except ValueError:
                print(
                    f"error: --eval-loop-pair must be integers, got {args.eval_loop_pair!r}",
                    file=sys.stderr,
                )
                return 2
            if not (0 < loop_pair[0] < loop_pair[1]):
                print(
                    f"error: --eval-loop-pair must satisfy 0 < LO < HI, got {args.eval_loop_pair!r}",
                    file=sys.stderr,
                )
                return 2
        have_reas_cand = bool(getattr(args, "reasoning_candidate_eval_json", "").strip())
        have_reas_base = bool(getattr(args, "reasoning_baseline_eval_json", "").strip())
        if have_reas_cand != have_reas_base:
            print(
                "error: --reasoning-candidate-eval-json and "
                "--reasoning-baseline-eval-json must be provided together",
                file=sys.stderr,
            )
            return 2
        try:
            with open(args.candidate_eval_json, "r", encoding="utf-8") as f:
                cand = json.load(f)
            with open(args.baseline_eval_json, "r", encoding="utf-8") as f:
                base = json.load(f)
            reas_cand = None
            reas_base = None
            if have_reas_cand:
                with open(args.reasoning_candidate_eval_json, "r", encoding="utf-8") as f:
                    reas_cand = json.load(f)
                with open(args.reasoning_baseline_eval_json, "r", encoding="utf-8") as f:
                    reas_base = json.load(f)
        except (OSError, json.JSONDecodeError) as exc:
            print(f"error: failed to read eval JSON: {exc}", file=sys.stderr)
            return 1
        decision = eval_gate_decision(
            cand,
            base,
            tol=args.eval_tol,
            loop_tol=args.eval_loop_tol,
            loop_pair=loop_pair,
            reasoning_candidate=reas_cand,
            reasoning_baseline=reas_base,
        )
        print(json.dumps(decision, indent=2), flush=True)
        loop_tag = ""
        if "loop_check" in decision:
            lc = decision["loop_check"]
            r_lo, r_hi = lc.get("r_lo"), lc.get("r_hi")
            if all(
                k in lc
                for k in ("candidate_r_lo", "candidate_r_hi", "baseline_r_lo", "baseline_r_hi")
            ):
                loop_tag = (
                    f" loop[r{r_lo}->{r_hi}]: "
                    f"cand={lc['candidate_r_lo']:.4f}->{lc['candidate_r_hi']:.4f} "
                    f"base={lc['baseline_r_lo']:.4f}->{lc['baseline_r_hi']:.4f} "
                    f"mono_ok={lc.get('monotonic_ok')} nonreg_ok={lc.get('non_regression_ok')}"
                )
            else:
                # P1-3: missing/non-finite loop results must exit cleanly with
                # REJECT (code 4), never crash with a KeyError.
                loop_tag = (
                    f" loop[r{r_lo}->{r_hi}]: INCOMPLETE missing={lc.get('missing')} "
                    f"nonfinite={lc.get('nonfinite')} ok={lc.get('ok')}"
                )
        if "evals" in decision:
            reas_dec = decision["evals"]["reasoning"]
            reas_tag = (
                f" reasoning: {'PROMOTE' if reas_dec.get('promote') else 'REJECT'}"
                f" {reas_dec.get('reason')} "
                f"(candidate={reas_dec.get('candidate_value')} "
                f"baseline={reas_dec.get('baseline_value')})"
            )
        else:
            reas_tag = ""
        print(
            f"[eval-gate] {'PROMOTE' if decision['promote'] else 'REJECT'}: "
            f"{decision['reason']} "
            f"(candidate={decision.get('candidate_value')} "
            f"baseline={decision.get('baseline_value')} "
            f"tol={decision['tol']}){loop_tag}{reas_tag}",
            flush=True,
        )
        return 0 if decision["promote"] else 4

    if not args.out:
        print("error: --out is required for merge mode", file=sys.stderr)
        return 2
    try:
        cfg_policy = args.config_merge_policy or (
            "v31" if bool(getattr(args, "allow_forward_config_from_ft", False)) else None
        )
        if args.base_ckpt or args.ft_ckpt:
            if not (args.base_ckpt and args.ft_ckpt):
                raise ValueError("Both --base-ckpt and --ft-ckpt are required for WiSE-FT mode")
            alpha = 0.5 if args.alpha is None else args.alpha
            res = merge_checkpoints(
                [args.base_ckpt, args.ft_ckpt],
                args.out,
                alpha=alpha,
                min_engram_retention=args.min_engram_retention,
                retention_chunk_rows=args.retention_chunk_rows,
                engram_alpha=args.engram_alpha,
                engram_ple_alpha=args.engram_ple_alpha,
                keep_engram_from=args.keep_engram_from,
                component_alpha_map=(args.component_alpha_map or None),
                component_group_alphas=(args.component_group_alphas or None),
                adaptive_component_alpha=bool(args.adaptive_component_alpha),
                merge_method=args.merge_method,
                dare_p=args.dare_p,
                ties_density=args.ties_density,
                dare_seed=args.dare_seed,
                config_merge_policy=cfg_policy,
            )
        elif args.ckpts:
            if args.weights is not None and args.alpha is not None:
                raise ValueError("Pass either --weights or --alpha for --ckpts, not both")
            res = merge_checkpoints(
                args.ckpts,
                args.out,
                weights=args.weights,
                alpha=args.alpha,
                min_engram_retention=args.min_engram_retention,
                retention_chunk_rows=args.retention_chunk_rows,
                engram_alpha=args.engram_alpha,
                engram_ple_alpha=args.engram_ple_alpha,
                keep_engram_from=args.keep_engram_from,
                component_alpha_map=(args.component_alpha_map or None),
                component_group_alphas=(args.component_group_alphas or None),
                adaptive_component_alpha=bool(args.adaptive_component_alpha),
                merge_method=args.merge_method,
                dare_p=args.dare_p,
                ties_density=args.ties_density,
                dare_seed=args.dare_seed,
                config_merge_policy=cfg_policy,
            )
        else:
            raise ValueError("Provide either (--base-ckpt and --ft-ckpt) or --ckpts")
    except RetentionGateError as exc:
        print(f"[merge][REJECT] {exc}", file=sys.stderr, flush=True)
        return 3
    except (ValueError, KeyError, TypeError) as exc:
        print(f"[merge][CONFIG-ERROR] {exc}", file=sys.stderr, flush=True)
        return 2
    except Exception as exc:  # IO / runtime / corrupted checkpoint
        print(
            f"[merge][ERROR] {type(exc).__name__}: {exc}",
            file=sys.stderr,
            flush=True,
        )
        return 1

    meta = res["merge_meta"]
    retention = meta.get("engram_retention")
    retention_str = (
        f" engram_retention={retention['retention']:.4f}"
        f" ({retention['retained_rows']}/{retention['contested_rows']} exclusive rows)"
        if retention
        else ""
    )
    print(
        f"[merge] mode={meta['mode']} n={len(meta['sources'])} "
        f"weights={[round(w, 4) for w in meta['weights']]}"
        f"{retention_str} -> {args.out}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
