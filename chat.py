#!/usr/bin/env python3
"""Interactive terminal REPL and minimal web UI for chatting with Kairo-50M checkpoints.

Supports SFT, GRPO, KD, and Stage 1 checkpoints saved by this repo (`ckpt_final.pt`,
`ckpt_step_*.pt`, etc.), auto-detecting `ModelConfig`, handling bf16/fp16/fp32 and
CUDA/CPU placement, and optionally offloading Engram lookup tables to CPU when VRAM
is tight.

Uses `LoopedKVCache` for fast token-by-token autoregressive streaming with temperature,
top-p, top-k, repetition penalty, stop tokens (`<|im_end|>`, `<|endoftext|>`, EOS),
and live `<think>...</think>` styling or collapsible web blocks.
"""

from __future__ import annotations

import argparse
import functools
import inspect
import json
import os
import pickle
import re
import signal
import sys
import threading
import time
import warnings
from contextlib import nullcontext
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Iterator, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import (
    ModelConfig,
    QWEN_EOT_TOKEN_ID,
    QWEN_IM_END_TOKEN_ID,
    QWEN_IM_START_TOKEN_ID,
)
import eval_probes
import model as model_mod
from model import (
    CUDAGraphDecodeRunner,
    LoopedKVCache,
    ModelOutput,
    apply_loopcd_logits,
    build_model,
    count_parameters,
)
from tokenizer_utils import load_qwen_tokenizer


ANSI_RESET = "\033[0m"
ANSI_DIM = "\033[2m"
ANSI_CYAN = "\033[36m"
ANSI_GREEN = "\033[32m"
ANSI_YELLOW = "\033[33m"
ANSI_RED = "\033[31m"
ANSI_BOLD = "\033[1m"
ANSI_THINK = "\033[2;3m"  # dim + italic


# ---------------------------------------------------------------------------
# Checkpoint loading & placement
# ---------------------------------------------------------------------------


def _safe_torch_load(path: Path | str, map_location: Any = "cpu") -> Any:
    """Load a PyTorch checkpoint preferring weights_only=True with legacy fallback."""
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except (pickle.UnpicklingError, RuntimeError) as exc:
        warnings.warn(
            f"weights_only=True torch.load failed for {path} ({exc}); "
            "falling back to weights_only=False for legacy checkpoint compatibility.",
            RuntimeWarning,
            stacklevel=2,
        )
        return torch.load(path, map_location=map_location, weights_only=False)


def _strip_state_dict_prefixes(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Strip common DataParallel/torch.compile wrapper prefixes from state dict keys."""
    cleaned: dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        nk = k
        while nk.startswith(("_orig_mod.", "module.")):
            if nk.startswith("_orig_mod."):
                nk = nk[len("_orig_mod.") :]
            else:
                nk = nk[len("module.") :]
        cleaned[nk] = v
    return cleaned


def resolve_device(device_arg: str = "auto") -> torch.device:
    arg = (device_arg or "auto").strip().lower()
    if arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if arg.startswith("cuda") and not torch.cuda.is_available():
        warnings.warn("CUDA requested but not available; falling back to CPU.", RuntimeWarning)
        return torch.device("cpu")
    return torch.device(arg)


def resolve_dtype(dtype_arg: str, device: torch.device) -> torch.dtype:
    arg = (dtype_arg or "auto").strip().lower()
    if arg == "auto":
        if device.type == "cuda":
            if torch.cuda.is_bf16_supported():
                return torch.bfloat16
            return torch.float16
        return torch.float32
    mapping = {
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }
    if arg not in mapping:
        raise ValueError(f"Unsupported --dtype {dtype_arg!r}. Use auto, bf16, fp16, or fp32.")
    dt = mapping[arg]
    if device.type == "cpu" and dt == torch.float16:
        warnings.warn("fp16 on CPU is slow/unsupported for some ops; using fp32.", RuntimeWarning)
        return torch.float32
    return dt


def _is_unbounded_stationary_loops(cfg: ModelConfig) -> bool:
    """True when cfg supports unbounded loop extrapolation R > cfg.max_loops
    (fourier_film or stationary Conformal-G2; parity with model.py:resolve_loop_range)."""
    step_cond_type = getattr(cfg, "step_cond_type", "discrete")
    return bool(
        cfg.is_looped
        and (
            step_cond_type == "fourier_film"
            or (
                step_cond_type == "conformal_g2"
                and bool(getattr(cfg, "conformal_g2_stationary", False))
            )
        )
    )


def _estimate_engram_table_bytes(model: nn.Module) -> int:
    eng = getattr(model, "engram_table", None)
    if eng is None:
        return 0
    total = 0
    for p in eng.parameters():
        total += p.numel() * p.element_size()
    for b in eng.buffers():
        total += b.numel() * b.element_size()
    return total


def _engram_table_device(table: nn.Module) -> torch.device:
    """Return the resident device of any Engram table (v1/v2 `table` or v4 `engram_uni`/`engram_hash`)."""
    for attr in ("table", "engram_uni", "engram_hash"):
        sub = getattr(table, attr, None)
        if sub is not None and getattr(sub, "weight", None) is not None:
            return sub.weight.device
    for p in table.parameters():
        return p.device
    for b in table.buffers():
        return b.device
    return torch.device("cpu")


def _install_engram_cpu_offload_hook() -> None:
    """Wrap model._engram_table_forward_with_cache once so CPU-resident Engram tables work with CUDA inputs."""
    if getattr(model_mod, "_chat_engram_offload_wrapped", False):
        return
    orig_fn = model_mod._engram_table_forward_with_cache

    def _wrapped(
        table,
        input_ids: torch.Tensor,
        cache=None,
        eot_token_id=None,
        valid_mask=None,
        eot_token_ids=None,
    ):
        tbl_dev = _engram_table_device(table)
        inp_dev = input_ids.device
        if tbl_dev == inp_dev:
            return orig_fn(
                table,
                input_ids,
                cache=cache,
                eot_token_id=eot_token_id,
                valid_mask=valid_mask,
                eot_token_ids=eot_token_ids,
            )
        # Keep hash buffers & canon_table on CPU alongside table weights; move only small token IDs.
        ids_cpu = input_ids.to(device=tbl_dev, non_blocking=False)
        vm_cpu = valid_mask.to(device=tbl_dev, non_blocking=False) if valid_mask is not None else None
        if cache is not None and cache.engram_canon_history is not None:
            if cache.engram_canon_history.device != tbl_dev:
                cache.engram_canon_history = cache.engram_canon_history.to(device=tbl_dev)
        out_cpu = orig_fn(
            table,
            ids_cpu,
            cache=cache,
            eot_token_id=eot_token_id,
            valid_mask=vm_cpu,
            eot_token_ids=eot_token_ids,
        )
        return out_cpu.to(device=inp_dev, non_blocking=False)

    model_mod._engram_table_forward_with_cache = _wrapped
    model_mod._chat_engram_offload_wrapped = True


def _backbone_device(model: nn.Module) -> torch.device:
    """Return the device of the model backbone (skipping an offloaded engram_table)."""
    eng = getattr(model, "engram_table", None)
    eng_param_ids = {id(p) for p in eng.parameters()} if eng is not None else set()
    for p in model.parameters():
        if id(p) not in eng_param_ids:
            return p.device
    for p in model.parameters():
        return p.device
    return torch.device("cpu")


def _cast_model_for_inference_dtype(
    model: nn.Module,
    dtype: torch.dtype,
    *,
    cast_engram_embeddings: bool = True,
) -> nn.Module:
    """Selectively cast inference matrix weights to bf16/fp16 while keeping FP32 precision-sensitive params/buffers.

    Casts ONLY 2D `nn.Linear.weight` (excluding FP32 step conditioners such as
    `FourierStepConditioner`) and large 2D embedding lookup tables (`tok_emb`
    and optionally GPU-resident `engram_table` embeddings).

    Strictly preserves FP32 on ALL norms, `rope.inv_freq`/`cos_cached`/`sin_cached`,
    `ConformalG2StepConditioner`, `FourierStepConditioner`, `loop_step_emb`,
    `spelling_bee_emb` (keeps `_sb_pos_cos`/`_sb_pos_sin` RoPE in FP32),
    `_hadasmooth_blk`, `ema_mean_*`/`ema_steps`, `ssmax_s`, `sink_logit`,
    `da_bias`, `x0r_beta`, `delta_erasure_logit`, `delta_loop_scale`,
    `quad_c_det`, `vocab_bias`, `attn_gate_bias`, `dw_conv`, all biases, and
    all scalar / 1D parameters and buffers.
    """
    if dtype not in (torch.bfloat16, torch.float16):
        return model

    eng_mod = getattr(model, "engram_table", None)
    eng_submodules: set[int] = (
        {id(m) for m in eng_mod.modules()} if eng_mod is not None else set()
    )
    fp32_step_types = tuple(
        t
        for t in (
            getattr(model_mod, "FourierStepConditioner", None),
            getattr(model_mod, "ConformalG2StepConditioner", None),
        )
        if isinstance(t, type)
    )
    fp32_submodules: set[int] = set()
    if fp32_step_types:
        for mod in model.modules():
            if isinstance(mod, fp32_step_types):
                for sub in mod.modules():
                    fp32_submodules.add(id(sub))

    tok_emb_cast = False
    with torch.no_grad():
        for name, mod in model.named_modules():
            if id(mod) in fp32_submodules:
                continue
            if isinstance(mod, nn.Linear):
                w = getattr(mod, "weight", None)
                if (
                    isinstance(w, nn.Parameter)
                    and w.ndim == 2
                    and w.is_floating_point()
                    and w.dtype != dtype
                ):
                    mod.weight = nn.Parameter(
                        w.detach().to(dtype=dtype), requires_grad=w.requires_grad
                    )
            elif isinstance(mod, nn.Embedding):
                if (
                    name in ("loop_step_emb", "spelling_bee_emb")
                    or name.endswith((".loop_step_emb", ".spelling_bee_emb"))
                ):
                    continue
                if (not cast_engram_embeddings) and (id(mod) in eng_submodules):
                    continue
                w = getattr(mod, "weight", None)
                if (
                    isinstance(w, nn.Parameter)
                    and w.ndim == 2
                    and w.is_floating_point()
                    and w.dtype != dtype
                ):
                    mod.weight = nn.Parameter(
                        w.detach().to(dtype=dtype), requires_grad=w.requires_grad
                    )
                    if name == "tok_emb" or name.endswith(".tok_emb"):
                        tok_emb_cast = True

    if tok_emb_cast and getattr(model, "_quad_w_h2_cache", None) is not None:
        model._quad_w_h2_cache = None
    return model


def _move_model_with_engram_placement(
    model: nn.Module,
    device: torch.device,
    dtype: torch.dtype,
    engram_device_arg: str = "auto",
) -> str:
    """Place backbone on `device` and Engram table on GPU or CPU, using selective
    bf16/fp16 weight casting on CUDA.

    Returns the effective engram placement string (`"gpu"`, `"cpu"`, or `"none"`).

    On CUDA with bf16/fp16, moves the model in fp32 first so all precision-sensitive
    buffers/scalars/norms stay fp32, then selectively casts ONLY 2D `nn.Linear.weight`
    and embedding lookup tables via `_cast_model_for_inference_dtype` (eliminating
    both the fp32-master autocast weight-cast storm on bf16 and fp16 buffer/scalar
    truncation). On CPU (where autocast is disabled), keeps fp32 master weights and
    buffers so mixed weight/bias ops never mismatch.
    """
    eng = getattr(model, "engram_table", None)
    if eng is None:
        model.to(device=device, dtype=torch.float32)
        if dtype in (torch.bfloat16, torch.float16) and _backbone_device(model).type == "cuda":
            _cast_model_for_inference_dtype(model, dtype, cast_engram_embeddings=False)
        return "none"

    mode = (engram_device_arg or "auto").strip().lower()
    if device.type == "cpu":
        model.to(device=device, dtype=torch.float32)
        return "cpu"

    if mode == "auto":
        # Estimate GPU-resident Engram size under target inference dtype.
        eng_elem_bytes = dtype.itemsize if dtype in (torch.bfloat16, torch.float16) else 4
        eng_bytes = sum(p.numel() * eng_elem_bytes for p in eng.parameters())
        try:
            free_bytes, _ = torch.cuda.mem_get_info(device)
        except Exception:
            free_bytes = 0
        # Keep >= 1.5 GiB headroom for KV cache, activations, and CUDA context.
        keep_on_gpu = free_bytes >= eng_bytes + int(1.5 * (1024**3))
        eff_eng = "gpu" if keep_on_gpu else "cpu"
    elif mode in ("gpu", "cuda"):
        eff_eng = "gpu"
    elif mode == "cpu":
        eff_eng = "cpu"
    else:
        raise ValueError(f"Unsupported --engram-device {engram_device_arg!r}. Use auto, gpu, or cpu.")

    if eff_eng == "gpu":
        model.to(device=device, dtype=torch.float32)
        if dtype in (torch.bfloat16, torch.float16) and _backbone_device(model).type == "cuda":
            _cast_model_for_inference_dtype(model, dtype, cast_engram_embeddings=True)
        return "gpu"

    # Offload only EngramTable to CPU; move backbone + gates to GPU.
    model.to(device=device, dtype=torch.float32)
    eng.to(device=torch.device("cpu"))
    # Keep table weights in fp32 on CPU for fast/accurate embedding gather on x86.
    for attr in ("table", "table_1gram", "engram_uni", "engram_hash"):
        sub = getattr(eng, attr, None)
        if (
            sub is not None
            and getattr(sub, "weight", None) is not None
            and sub.weight.dtype in (torch.float16, torch.bfloat16)
        ):
            sub.to(dtype=torch.float32)
    if dtype in (torch.bfloat16, torch.float16) and _backbone_device(model).type == "cuda":
        _cast_model_for_inference_dtype(model, dtype, cast_engram_embeddings=False)
    _install_engram_cpu_offload_hook()
    return "cpu"


def load_checkpoint(
    ckpt_path: Path | str,
    device_arg: str = "auto",
    dtype_arg: str = "auto",
    engram_device_arg: str = "auto",
    *,
    strict: bool = True,
) -> tuple[nn.Module, ModelConfig, dict[str, Any]]:
    """Load a Kairo-50M checkpoint (SFT/GRPO/KD/Stage1) and return (model, cfg, info)."""
    path = Path(ckpt_path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    device = resolve_device(device_arg)
    dtype = resolve_dtype(dtype_arg, device)

    payload = _safe_torch_load(path, map_location="cpu")
    if not isinstance(payload, dict) or "config" not in payload:
        raise ValueError(
            f"Checkpoint {path} is missing a 'config' dictionary required to rebuild the model."
        )
    if "model_state_dict" not in payload:
        raise ValueError(f"Checkpoint {path} is missing 'model_state_dict'.")

    cfg = ModelConfig.from_dict(payload["config"])
    model = build_model(cfg, load_canon_from_tokenizer=False)
    state_dict = _strip_state_dict_prefixes(payload["model_state_dict"])
    model.load_state_dict(state_dict, strict=strict)

    # Fold HadaSmooth offline once in FP32 before inference dtype casting/placement
    # (idempotent; only mutates the freshly loaded inference model, never training ckpts).
    if getattr(cfg, "use_hadasmooth", False) and callable(
        getattr(model, "fold_hadasmooth_offline", None)
    ):
        model.fold_hadasmooth_offline()

    # Disable training-only Engram replay masking and EMA updates on inference loads.
    eng_tbl = getattr(model, "engram_table", None)
    if eng_tbl is not None:
        if callable(getattr(eng_tbl, "set_freq_mask_active", None)):
            eng_tbl.set_freq_mask_active(False)
        if callable(getattr(eng_tbl, "set_ema_update_active", None)):
            eng_tbl.set_ema_update_active(False)

    engram_placement = _move_model_with_engram_placement(
        model, device=device, dtype=dtype, engram_device_arg=engram_device_arg
    )
    model.eval()
    # Inference-only load: freeze params so decode runs under no_grad hit the
    # cached quad-RBF w_h2 path instead of rebuilding the [V, D] Hermite-2
    # weight every token, and no autograd graph is retained per step.
    model.requires_grad_(False)

    param_counts = count_parameters(model)
    step = payload.get("step")
    info = {
        "checkpoint": str(path),
        "variant": cfg.variant,
        "step": step,
        "device": str(device),
        "dtype": str(dtype).replace("torch.", ""),
        "engram_device": engram_placement,
        "engram_table_mb": round(_estimate_engram_table_bytes(model) / (1024**2), 1),
        "is_looped": bool(cfg.is_looped),
        "default_loops": int(cfg.default_num_loops) if cfg.is_looped else 1,
        "max_loops": int(cfg.max_loops) if cfg.is_looped else 1,
        "unbounded_loops": _is_unbounded_stationary_loops(cfg),
        "max_seq_len": int(cfg.max_seq_len),
        "vocab_size": int(cfg.vocab_size),
        "params": param_counts,
    }
    return model, cfg, info


# ---------------------------------------------------------------------------
# Prompt formatting & special tokens
# ---------------------------------------------------------------------------


def resolve_special_id(tokenizer, token_str: str, fallback: int) -> int:
    tid = tokenizer.convert_tokens_to_ids(token_str)
    unk_id = getattr(tokenizer, "unk_token_id", None)
    if isinstance(tid, int) and tid >= 0 and (unk_id is None or tid != unk_id):
        return int(tid)
    return int(fallback)


def get_stop_token_ids(tokenizer, raw: bool = False) -> set[int]:
    stops: set[int] = set()
    eos = getattr(tokenizer, "eos_token_id", None)
    if eos is not None:
        if isinstance(eos, int):
            stops.add(int(eos))
        else:
            stops.update(int(x) for x in eos)
    if not raw:
        stops.add(resolve_special_id(tokenizer, "<|im_end|>", QWEN_IM_END_TOKEN_ID))
        stops.add(resolve_special_id(tokenizer, "<|endoftext|>", QWEN_EOT_TOKEN_ID))
    return stops


def strip_think_for_history(text: str) -> str:
    """Remove <think>...</think> blocks from assistant history before re-encoding.

    Handles nested tags and an unclosed final block (drops from the unmatched open
    to the end) so multi-turn prompts never condition on prior scratchpads.
    """
    if not text:
        return ""
    out: list[str] = []
    depth = 0
    pos = 0
    for m in re.finditer(r"<think>|</think>", text, flags=re.IGNORECASE):
        if m.group(0).lower() == "<think>":
            if depth == 0:
                out.append(text[pos : m.start()])
            depth += 1
        else:
            if depth > 0:
                depth -= 1
                if depth == 0:
                    pos = m.end()
            else:
                # stray close at depth 0: drop the tag itself
                out.append(text[pos : m.start()])
                pos = m.end()
    if depth == 0:
        out.append(text[pos:])
    cleaned = "".join(out)
    cleaned = re.sub(r"</?think>", "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()


def format_chat_prompt_ids(
    tokenizer,
    messages: list[dict[str, str]],
    *,
    raw: bool = False,
    system_prompt: Optional[str] = None,
    max_prompt_len: Optional[int] = None,
) -> list[int]:
    """Format conversation history into exact Qwen ChatML token IDs matching `train_sft.py`.

    In ChatML mode (`raw=False`):
      `<|im_start|>role\\ncontent<|im_end|>\\n...<|im_start|>assistant\\n`
    In raw mode (`raw=True`):
      Encodes the latest user message directly with no ChatML wrappers.

    When `max_prompt_len` is given and exceeded, drops oldest non-system turn pairs
    first, then middle-truncates the remaining user body while keeping ChatML headers.
    """
    if raw:
        if not messages:
            return []
        last_user = ""
        for msg in reversed(messages):
            if msg.get("role") == "user":
                last_user = str(msg.get("content", ""))
                break
        if not last_user:
            last_user = str(messages[-1].get("content", ""))
        ids = tokenizer.encode(last_user, add_special_tokens=False)
        if max_prompt_len is not None and len(ids) > max_prompt_len:
            ids = ids[-max_prompt_len:]
        return ids

    im_start = resolve_special_id(tokenizer, "<|im_start|>", QWEN_IM_START_TOKEN_ID)
    im_end = resolve_special_id(tokenizer, "<|im_end|>", QWEN_IM_END_TOKEN_ID)
    nl_ids = tokenizer.encode("\n", add_special_tokens=False)

    conv: list[dict[str, str]] = []
    if system_prompt and system_prompt.strip():
        if not messages or messages[0].get("role") != "system":
            conv.append({"role": "system", "content": system_prompt.strip()})
    for m in messages:
        role = str(m.get("role", "user")).strip().lower().replace("\n", " ")
        content = str(m.get("content", ""))
        if role == "assistant":
            content = strip_think_for_history(content)
        if role:
            conv.append({"role": role, "content": content})

    def _encode_turn(role: str, content: str) -> list[int]:
        header = [im_start] + tokenizer.encode(f"{role}\n", add_special_tokens=False)
        body = tokenizer.encode(content, add_special_tokens=False)
        # Prevent special-token injection inside user/assistant text from splitting turns.
        if im_start in body or im_end in body:
            body = [t for t in body if t != im_start and t != im_end]
        return header + body + [im_end] + nl_ids

    assistant_prefix = [im_start] + tokenizer.encode("assistant\n", add_special_tokens=False)

    if max_prompt_len is None:
        ids: list[int] = []
        for m in conv:
            ids.extend(_encode_turn(m["role"], m["content"]))
        ids.extend(assistant_prefix)
        return ids

    # Build with oldest non-system history dropped first when over budget. Group
    # messages into user-anchored turn units so trimming drops whole user+assistant
    # pairs and never leaves an orphan assistant message as the first turn.
    has_sys = bool(conv and conv[0]["role"] == "system")
    sys_turn = _encode_turn(conv[0]["role"], conv[0]["content"]) if has_sys else []
    rest = conv[1:] if has_sys else conv
    if not rest:
        full = sys_turn + assistant_prefix
        return full if len(full) <= max_prompt_len else full[-max_prompt_len:]

    units: list[list[dict[str, str]]] = []
    current: list[dict[str, str]] = []
    for m in rest:
        if m["role"] == "user":
            if current:
                units.append(current)
            current = [m]
        else:
            current.append(m)
    if current:
        units.append(current)
    # Leading non-user units are orphan assistant turns: discard them outright.
    while len(units) > 1 and units[0][0]["role"] != "user":
        units.pop(0)
    if not units:
        units = [[rest[-1]]]

    while len(units) > 1:
        encoded_all = [
            _encode_turn(m["role"], m["content"]) for unit in units for m in unit
        ]
        total = len(sys_turn) + sum(len(t) for t in encoded_all) + len(assistant_prefix)
        if total <= max_prompt_len:
            break
        units.pop(0)

    encoded_rest = [
        _encode_turn(m["role"], m["content"]) for unit in units for m in unit
    ]
    full = sys_turn + [tok for t in encoded_rest for tok in t] + assistant_prefix
    if len(full) <= max_prompt_len:
        return full

    # Even the single last turn exceeds budget: fit system (truncating it if it
    # alone blows the budget) + last-turn header/closing + middle-truncated body.
    last_role = rest[-1]["role"]
    header = [im_start] + tokenizer.encode(f"{last_role}\n", add_special_tokens=False)
    body = tokenizer.encode(rest[-1]["content"], add_special_tokens=False)
    if im_start in body or im_end in body:
        body = [t for t in body if t != im_start and t != im_end]
    closing = [im_end] + nl_ids + assistant_prefix
    base_budget = max_prompt_len - len(header) - len(closing)
    if base_budget < 0:
        return (header + closing)[-max_prompt_len:]

    chosen_sys: list[int] = []
    remaining = base_budget
    if sys_turn:
        if len(sys_turn) <= remaining:
            chosen_sys = sys_turn
            remaining -= len(sys_turn)
        else:
            reserve = min(len(body), max(1, remaining // 2)) if body else 0
            sys_budget = max(0, remaining - reserve)
            sys_header = [im_start] + tokenizer.encode("system\n", add_special_tokens=False)
            sys_closing = [im_end] + nl_ids
            avail = sys_budget - len(sys_header) - len(sys_closing)
            if avail > 0:
                sys_body = tokenizer.encode(conv[0]["content"], add_special_tokens=False)
                if im_start in sys_body or im_end in sys_body:
                    sys_body = [t for t in sys_body if t != im_start and t != im_end]
                chosen_sys = sys_header + sys_body[:avail] + sys_closing
                remaining = base_budget - len(chosen_sys)
    body_budget = max(0, remaining)
    if body_budget > 0:
        head_n = body_budget // 2
        tail_n = body_budget - head_n
        trunc_body = (body[:head_n] + body[-tail_n:]) if tail_n > 0 else body[:head_n]
    else:
        trunc_body = []
    out = chosen_sys + header + trunc_body + closing
    if len(out) <= max_prompt_len:
        return out
    return out[-max_prompt_len:]


# ---------------------------------------------------------------------------
# Sampling & streaming generation
# ---------------------------------------------------------------------------


@dataclass
class GenerationConfig:
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 50
    # Library-neutral defaults: direct constructions keep exact greedy/parity
    # semantics. Anti-repetition defaults are ON at every user-facing layer
    # (CLI flags, ReplState, web do_POST all default to min_p=0.05,
    # repetition_penalty=1.2, dry_multiplier=0.8, think_loop_breaker=True and
    # pass them here explicitly).
    min_p: float = 0.0
    repetition_penalty: float = 1.1
    dry_multiplier: float = 0.0
    dry_base: float = 1.75
    dry_allowed_length: int = 2
    dry_range: int = 256
    xtc_probability: float = 0.0
    xtc_threshold: float = 0.1
    max_new_tokens: int = 512
    max_think_tokens: int = 0  # 0 = disabled; force-close <think> after this many tokens
    num_loops: Optional[int] = None
    raw: bool = False
    stop_ids: set[int] = field(default_factory=set)
    loopcd_mode: str = "none"
    loopcd_early_loop: Any = 1  # 1-based int or "mid" (resolved to R//2 + 1)
    loopcd_alpha: float = 0.0
    loopcd_beta: float = 0.0
    loopcd_adaptive: bool = False
    loopcd_tau: float = 0.3
    loopcd_anchor: str = "auto"
    think_loop_breaker: bool = False
    think_loop_window: int = 24
    think_loop_threshold: float = 0.55
    think_loop_streak: int = 3
    cudagraph_decode: bool = True


@dataclass
class GenerationStats:
    tokens: int
    seconds: float
    tok_per_sec: float
    num_loops: int
    stop_reason: str


def apply_dry_penalty(
    scores: torch.Tensor,
    generated_ids: Sequence[int],
    *,
    multiplier: float = 0.8,
    base: float = 1.75,
    allowed_length: int = 2,
    range_limit: int = 256,
) -> torch.Tensor:
    """Apply DRY (Don't Repeat Yourself, arXiv:2608.22761) suffix-match logit penalty.

    For each candidate token `v` that immediately followed a previous occurrence of the
    trailing suffix of length `n >= allowed_length`, subtracts `multiplier * base^(n - L)`.

    Uses a linear-time Z-array over the reversed suffix window instead of the prior
    quadratic backward scan per earlier occurrence.
    """
    if multiplier <= 0.0 or not generated_ids:
        return scores
    seq = list(generated_ids[-max(1, int(range_limit)) :])
    n_seq = len(seq)
    if n_seq < 2:
        return scores
    min_len = max(1, int(allowed_length))
    rev = seq[::-1]
    z = [0] * n_seq
    left = right = 0
    for i in range(1, n_seq):
        if i < right:
            z[i] = min(right - i, z[i - left])
        while i + z[i] < n_seq and rev[z[i]] == rev[i + z[i]]:
            z[i] += 1
        if i + z[i] > right:
            left, right = i, i + z[i]
    max_match_by_tok: dict[int, int] = {}
    for i in range(0, n_seq - 1):
        match_len = z[n_seq - 1 - i]
        if match_len >= min_len:
            next_tok = seq[i + 1]
            prev = max_match_by_tok.get(next_tok, 0)
            if match_len > prev:
                max_match_by_tok[next_tok] = match_len
    if not max_match_by_tok:
        return scores
    vocab = scores.shape[-1]
    for tok, mlen in max_match_by_tok.items():
        if 0 <= tok < vocab:
            exp_pow = min(mlen - min_len, 20)
            scores[tok] = scores[tok] - float(multiplier) * (float(base) ** exp_pow)
    return scores


def apply_xtc_filter(
    scores: torch.Tensor,
    *,
    threshold: float = 0.1,
    probability: float = 0.5,
    in_think: bool = False,
) -> torch.Tensor:
    """Apply think-gated XTC (Exclude Top Choices, arXiv:2608.22758).

    Automatically disabled while inside `<think>...</think>` to protect reasoning chains.
    Removes all tokens above `threshold` probability except the least probable one above
    the threshold (so greedy clichés are suppressed while keeping plausible alternatives).
    """
    if in_think or probability <= 0.0 or threshold <= 0.0 or threshold >= 0.5:
        return scores
    if probability < 1.0 and float(torch.rand(()).item()) >= float(probability):
        return scores
    probs = F.softmax(scores, dim=-1)
    above = torch.nonzero(probs >= float(threshold), as_tuple=False).squeeze(-1)
    if above.numel() < 2:
        return scores
    above_probs = probs[above]
    order = torch.argsort(above_probs, descending=True)
    # Exclude all high-probability tokens except the lowest-probability one above threshold.
    drop_idx = above[order[:-1]]
    scores = scores.clone()
    scores[drop_idx] = float("-inf")
    return scores


class ThinkLoopBreaker:
    """Lightweight CUSUM / rolling n-gram repeat detector (arXiv:2601.05693, 2504.14218).

    Tracks rolling 1-gram uniqueness + exact suffix loop streaks inside `<think>` so
    generation can cleanly abort runaway reasoning loops before exhausting max_new_tokens.
    """

    def __init__(self, window: int = 24, repeat_threshold: float = 0.55, streak_limit: int = 3) -> None:
        self.window = max(8, int(window))
        self.repeat_threshold = float(repeat_threshold)
        self.streak_limit = max(1, int(streak_limit))
        self._buf: list[int] = []
        self._streak: int = 0

    def reset(self) -> None:
        self._buf.clear()
        self._streak = 0

    def update(self, token_id: int, *, in_think: bool = True) -> bool:
        """Push one token and return True if a runaway `<think>` loop is detected."""
        if not in_think:
            self.reset()
            return False
        self._buf.append(int(token_id))
        if len(self._buf) < self.window:
            return False
        tail = self._buf[-self.window :]
        repeat_score = 1.0 - (len(set(tail)) / float(self.window))
        # Detect exact periodic repetition for ANY period p with a meaningful
        # overlap in the window (previously capped at window//2, missing e.g.
        # period-13 loops at the default window=24).
        periodic = False
        min_overlap = max(4, self.window // 4)
        for p in range(1, self.window - min_overlap + 1):
            if tail[:-p] == tail[p:]:
                periodic = True
                break
        if repeat_score >= self.repeat_threshold or periodic:
            self._streak += 1
        else:
            self._streak = max(0, self._streak - 1)
        return self._streak >= self.streak_limit


_REP_SEEN_CACHE: dict[int, tuple[Any, int, set[int], torch.Tensor, int]] = {}
_REP_SEEN_CACHE_MAX = 128


def _seen_ids_tensor(
    generated_ids: Sequence[int], device: torch.device, vocab_size: int
) -> torch.Tensor:
    """Incrementally cached unique generated-id tensor (no per-token sorted(set()) rebuild).

    The cache entry keeps a growable device buffer (doubling capacity) updated by
    scalar writes for only the newly appended ids, so repeated per-token calls do
    not allocate or sort a fresh full tensor each step.
    """
    key = id(generated_ids)
    entry = _REP_SEEN_CACHE.get(key)
    if (
        entry is not None
        and entry[0] is generated_ids
        and entry[1] <= len(generated_ids)
        and entry[3].device == device
    ):
        _, last_len, seen_set, buffer, count = entry
        if last_len < len(generated_ids):
            new_ids: list[int] = []
            for raw_tid in generated_ids[last_len:]:
                tid = int(raw_tid)
                if 0 <= tid < vocab_size and tid not in seen_set:
                    seen_set.add(tid)
                    new_ids.append(tid)
            if new_ids:
                needed = count + len(new_ids)
                if needed > int(buffer.shape[0]):
                    new_cap = max(16, needed * 2)
                    new_buffer = torch.empty(new_cap, dtype=torch.long, device=device)
                    if count > 0:
                        new_buffer[:count] = buffer[:count]
                    buffer = new_buffer
                for tid in new_ids:
                    buffer[count] = tid
                    count += 1
            _REP_SEEN_CACHE[key] = (generated_ids, len(generated_ids), seen_set, buffer, count)
        return buffer[:count]
    seen_set = set()
    unique_ids: list[int] = []
    for raw_tid in generated_ids:
        tid = int(raw_tid)
        if 0 <= tid < vocab_size and tid not in seen_set:
            seen_set.add(tid)
            unique_ids.append(tid)
    cap = max(16, len(unique_ids) * 2)
    buffer = torch.empty(cap, dtype=torch.long, device=device)
    for pos, tid in enumerate(unique_ids):
        buffer[pos] = tid
    count = len(unique_ids)
    _REP_SEEN_CACHE[key] = (generated_ids, len(generated_ids), seen_set, buffer, count)
    if len(_REP_SEEN_CACHE) > _REP_SEEN_CACHE_MAX:
        for stale_key in list(_REP_SEEN_CACHE.keys())[
            : len(_REP_SEEN_CACHE) - _REP_SEEN_CACHE_MAX
        ]:
            _REP_SEEN_CACHE.pop(stale_key, None)
    return buffer[:count]


def _apply_repetition_penalty_(
    scores: torch.Tensor,
    generated_ids: Sequence[int],
    repetition_penalty: Optional[float],
) -> torch.Tensor:
    if (
        repetition_penalty is None
        or repetition_penalty == 1.0
        or not generated_ids
    ):
        return scores
    seen = _seen_ids_tensor(generated_ids, scores.device, scores.shape[-1])
    if seen.numel() > 0:
        vals = scores[seen]
        scores[seen] = torch.where(
            vals > 0, vals / repetition_penalty, vals * repetition_penalty
        )
    return scores


def _apply_sampling_filters(
    scores: torch.Tensor,
    *,
    top_k: Optional[int],
    top_p: Optional[float],
    min_p: Optional[float],
) -> torch.Tensor:
    """Apply min-p, top-k and top-p along the last dim without a full-vocab sort when
    top_k > 0. With top-k active the top-p/min-p filters are localized to the
    top-k slice (one full logsumexp is used for exact min-p probabilities)."""
    vocab = int(scores.shape[-1])
    k = int(top_k) if top_k is not None and 0 < int(top_k) < vocab else 0
    use_min_p = min_p is not None and 0.0 < float(min_p) < 1.0
    use_top_p = top_p is not None and 0.0 < float(top_p) < 1.0
    if k > 0:
        top_vals, top_idx = torch.topk(scores, k, dim=-1)
        if use_min_p:
            lse = torch.logsumexp(scores, dim=-1, keepdim=True)
            safe_lse = torch.where(torch.isfinite(lse), lse, torch.zeros_like(lse))
            probs_top = torch.exp(top_vals - safe_lse)
            max_p = probs_top.max(dim=-1, keepdim=True).values
            closed = probs_top < (float(min_p) * max_p)
            top_vals = top_vals.masked_fill(closed, float("-inf"))
        if use_top_p:
            sorted_vals, sorted_order = torch.sort(top_vals, dim=-1, descending=True)
            probs = F.softmax(sorted_vals, dim=-1)
            cum = torch.cumsum(probs, dim=-1)
            remove = cum > float(top_p)
            remove[..., 1:] = remove[..., :-1].clone()
            remove[..., 0] = False
            sorted_vals = sorted_vals.masked_fill(remove, float("-inf"))
            filtered = torch.full_like(top_vals, float("-inf"))
            filtered.scatter_(-1, sorted_order, sorted_vals)
            top_vals = filtered
        out = torch.full_like(scores, float("-inf"))
        out.scatter_(-1, top_idx, top_vals)
        return out
    if use_min_p:
        probs_mp = F.softmax(scores, dim=-1)
        max_p = probs_mp.max(dim=-1, keepdim=True).values
        scores = scores.masked_fill(
            probs_mp < (float(min_p) * max_p), float("-inf")
        )
    if use_top_p:
        sorted_scores, sorted_idx = torch.sort(scores, dim=-1, descending=True)
        probs = F.softmax(sorted_scores, dim=-1)
        cum = torch.cumsum(probs, dim=-1)
        remove = cum > float(top_p)
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        sorted_scores = sorted_scores.masked_fill(remove, float("-inf"))
        masked = torch.full_like(scores, float("-inf"))
        masked.scatter_(-1, sorted_idx, sorted_scores)
        return masked
    return scores


def sample_next_token(
    logits: torch.Tensor,
    *,
    generated_ids: Optional[list[int]] = None,
    temperature: float = 0.7,
    top_p: float = 0.9,
    top_k: int = 50,
    min_p: float = 0.0,
    repetition_penalty: float = 1.0,
    dry_multiplier: float = 0.0,
    dry_base: float = 1.75,
    dry_allowed_length: int = 2,
    dry_range: int = 256,
    xtc_probability: float = 0.0,
    xtc_threshold: float = 0.1,
    in_think: bool = False,
) -> int:
    """Sample a single token ID from 1D logits with DRY, rep-penalty, Min-P, XTC, top-k, and top-p."""
    scores = logits.float().clone()
    if dry_multiplier > 0.0 and generated_ids:
        scores = apply_dry_penalty(
            scores,
            generated_ids,
            multiplier=dry_multiplier,
            base=dry_base,
            allowed_length=dry_allowed_length,
            range_limit=dry_range,
        )
    if repetition_penalty is not None and repetition_penalty != 1.0 and generated_ids:
        scores = _apply_repetition_penalty_(scores, generated_ids, repetition_penalty)

    if temperature is None or temperature <= 0.0:
        return int(torch.argmax(scores).item())

    scores = scores / float(temperature)

    if xtc_probability > 0.0:
        scores = apply_xtc_filter(
            scores,
            threshold=xtc_threshold,
            probability=xtc_probability,
            in_think=in_think,
        )

    scores = _apply_sampling_filters(
        scores, top_k=top_k, top_p=top_p, min_p=min_p
    )
    probs = F.softmax(scores, dim=-1)
    if not torch.isfinite(probs).any() or probs.sum() <= 0:
        return int(torch.argmax(logits).item())
    return int(torch.multinomial(probs, num_samples=1).item())


def sample_next_token_batch(
    logits_batch: torch.Tensor,
    *,
    generated_ids_batch: Optional[list[list[int]]] = None,
    temperature: float = 0.7,
    top_p: float = 0.9,
    top_k: int = 50,
    min_p: float = 0.0,
    repetition_penalty: float = 1.0,
    dry_multiplier: float = 0.0,
    dry_base: float = 1.75,
    dry_allowed_length: int = 2,
    dry_range: int = 256,
    xtc_probability: float = 0.0,
    xtc_threshold: float = 0.1,
    in_think_batch: Optional[list[bool]] = None,
    generator: Optional[torch.Generator] = None,
) -> list[int]:
    """Batched variant of `sample_next_token` with ONE device-to-host sync per call.

    Applies the same per-row filters (DRY, repetition penalty, XTC, min-p, top-k,
    top-p) on-device row by row, then samples the whole batch with a single
    multinomial and a single `.tolist()`. For `temperature <= 0` the result is
    exactly the per-row argmax (bit-identical to calling `sample_next_token` per
    row); for `temperature > 0` the RNG stream differs from per-row calls
    (statistically equivalent sampling, not bit-identical). Degenerate rows
    (all -inf after filtering) fall back to the raw-logit argmax on-device,
    matching `sample_next_token`'s per-row fallback.
    """
    if logits_batch.dim() == 1:
        logits_batch = logits_batch.unsqueeze(0)
    bsz = int(logits_batch.shape[0])
    generated_ids_batch = generated_ids_batch or [[] for _ in range(bsz)]
    in_think_batch = in_think_batch or [False] * bsz
    if len(generated_ids_batch) != bsz or len(in_think_batch) != bsz:
        raise ValueError("generated_ids_batch/in_think_batch must match logits_batch rows")

    scores_rows: list[torch.Tensor] = []
    for i in range(bsz):
        scores = logits_batch[i].float().clone()
        gen_ids = generated_ids_batch[i]
        if dry_multiplier > 0.0 and gen_ids:
            scores = apply_dry_penalty(
                scores,
                gen_ids,
                multiplier=dry_multiplier,
                base=dry_base,
                allowed_length=dry_allowed_length,
                range_limit=dry_range,
            )
        if repetition_penalty is not None and repetition_penalty != 1.0 and gen_ids:
            scores = _apply_repetition_penalty_(scores, gen_ids, repetition_penalty)
        scores_rows.append(scores)

    if temperature is None or temperature <= 0.0:
        # Exact per-row argmax parity with sample_next_token, one sync total.
        stacked = torch.stack(scores_rows)
        return [int(t) for t in stacked.argmax(dim=-1).tolist()]

    scores = torch.stack(scores_rows) / float(temperature)
    if xtc_probability > 0.0:
        for i in range(bsz):
            scores[i] = apply_xtc_filter(
                scores[i],
                threshold=xtc_threshold,
                probability=xtc_probability,
                in_think=in_think_batch[i],
            )
    scores = _apply_sampling_filters(
        scores, top_k=top_k, top_p=top_p, min_p=min_p
    )

    probs_batch = F.softmax(scores, dim=-1)
    bad = (~torch.isfinite(probs_batch).any(dim=-1)) | (probs_batch.sum(dim=-1) <= 0)
    raw_argmax = logits_batch.float().argmax(dim=-1)
    onehot = F.one_hot(raw_argmax, num_classes=probs_batch.shape[-1]).to(probs_batch.dtype)
    probs_batch = torch.where(bad.unsqueeze(-1), onehot, probs_batch)
    sampled = torch.multinomial(probs_batch, num_samples=1, generator=generator)
    return [int(t) for t in sampled.squeeze(-1).tolist()]


def _make_autocast_ctx(device: torch.device, dtype: torch.dtype):
    if device.type == "cuda" and dtype in (torch.bfloat16, torch.float16):
        return functools.partial(torch.amp.autocast, device_type="cuda", dtype=dtype)
    return nullcontext


class IncrementalDecoder:
    """Decode BPE token IDs incrementally in O(1) amortized time per token without
    splitting multi-byte UTF-8 sequences."""

    _MAX_WINDOW_TOKENS = 32
    _ANCHOR_TOKENS = 2

    def __init__(self, tokenizer) -> None:
        self.tokenizer = tokenizer
        self.ids: list[int] = []
        self.emitted: str = ""
        self._window_ids: list[int] = []
        self._window_emitted: str = ""

    def push(self, token_id: int) -> str:
        tid = int(token_id)
        self.ids.append(tid)
        self._window_ids.append(tid)
        decoded = self.tokenizer.decode(self._window_ids, skip_special_tokens=False)
        # Hold back trailing replacement char while a multi-byte UTF-8 sequence completes.
        if decoded.endswith("\ufffd"):
            return ""
        if decoded.startswith(self._window_emitted):
            delta = decoded[len(self._window_emitted) :]
        else:
            delta = decoded[min(len(self._window_emitted), len(decoded)) :]
        self._window_emitted = decoded
        self.emitted += delta
        # Compact the decode window once it grows past _MAX_WINDOW_TOKENS, keeping
        # a small trailing anchor so BPE/SentencePiece spacing context stays intact.
        if len(self._window_ids) >= self._MAX_WINDOW_TOKENS:
            self._window_ids = self._window_ids[-self._ANCHOR_TOKENS :]
            self._window_emitted = self.tokenizer.decode(
                self._window_ids, skip_special_tokens=False
            )
        return delta

    def flush(self) -> str:
        decoded = self.tokenizer.decode(self._window_ids, skip_special_tokens=False)
        if len(decoded) > len(self._window_emitted):
            delta = decoded[len(self._window_emitted) :]
            self._window_emitted = decoded
            self.emitted += delta
            return delta
        return ""


class ThinkStreamParser:
    """Split a live text stream into `("think", text)` and `("text", text)` chunks."""

    OPEN_TAG = "<think>"
    CLOSE_TAG = "</think>"

    def __init__(self) -> None:
        self.in_think: bool = False
        self.buf: str = ""

    def _longest_partial_tag_suffix(self, text: str, tag: str) -> int:
        low = text.lower()
        max_len = min(len(tag) - 1, len(low))
        for n in range(max_len, 0, -1):
            if tag.startswith(low[-n:]):
                return n
        return 0

    def push(self, chunk: str) -> list[tuple[str, str]]:
        if not chunk:
            return []
        self.buf += chunk
        out: list[tuple[str, str]] = []
        while self.buf:
            tag = self.CLOSE_TAG if self.in_think else self.OPEN_TAG
            low = self.buf.lower()
            idx = low.find(tag)
            if idx != -1:
                if idx > 0:
                    out.append(("think" if self.in_think else "text", self.buf[:idx]))
                self.buf = self.buf[idx + len(tag) :]
                self.in_think = not self.in_think
                continue
            hold = self._longest_partial_tag_suffix(self.buf, tag)
            emit_len = len(self.buf) - hold
            if emit_len > 0:
                out.append(("think" if self.in_think else "text", self.buf[:emit_len]))
                self.buf = self.buf[emit_len:]
            break
        return out

    def flush(self) -> list[tuple[str, str]]:
        if not self.buf:
            return []
        kind = "think" if self.in_think else "text"
        text = self.buf
        self.buf = ""
        return [(kind, text)]


@torch.no_grad()
def _supports_quad_projection(model) -> bool:
    """True when model._project_logits_from_emb accepts a q_emb argument.

    Quad-RBF models must project with the quad hidden state (the c_det * <q, w^2>
    term); a quad model whose projection lacks q_emb cannot use the hidden path
    (plain projection would drop the quad term) and stays on the logits branches.
    """
    proj = getattr(model, "_project_logits_from_emb", None)
    if not callable(proj):
        return False
    try:
        return "q_emb" in inspect.signature(proj).parameters
    except (TypeError, ValueError):
        return False


def _supports_normed_projection(model) -> bool:
    """True when model._project_logits_from_emb accepts a normed_h keyword argument."""
    proj = getattr(model, "_project_logits_from_emb", None)
    if not callable(proj):
        return False
    try:
        return "normed_h" in inspect.signature(proj).parameters
    except (TypeError, ValueError):
        return False


def stream_generate(
    model: nn.Module,
    tokenizer,
    prompt_ids: list[int],
    gen_cfg: GenerationConfig,
    cfg: ModelConfig,
    device: torch.device,
    dtype: torch.dtype,
    *,
    cancel_event: Optional[threading.Event] = None,
    on_stats: Optional[Callable[[GenerationStats], None]] = None,
    decode_runner: Optional[CUDAGraphDecodeRunner] = None,
) -> Iterator[str]:
    """Stream generated text deltas token-by-token using `LoopedKVCache`.

    Calls `on_stats(GenerationStats)` once generation finishes (normal stop, max tokens,
    or cancel).

    The whole iteration runs under `torch.no_grad()`: decorating a generator function
    would only cover the call that creates the generator, not the per-`next()` execution
    where the model forward actually runs, so the context wraps `yield from` here.
    """
    with torch.no_grad():
        yield from _stream_generate_impl(
            model,
            tokenizer,
            prompt_ids,
            gen_cfg,
            cfg,
            device,
            dtype,
            cancel_event=cancel_event,
            on_stats=on_stats,
            decode_runner=decode_runner,
        )


def _stream_generate_impl(
    model: nn.Module,
    tokenizer,
    prompt_ids: list[int],
    gen_cfg: GenerationConfig,
    cfg: ModelConfig,
    device: torch.device,
    dtype: torch.dtype,
    *,
    cancel_event: Optional[threading.Event] = None,
    on_stats: Optional[Callable[[GenerationStats], None]] = None,
    decode_runner: Optional[CUDAGraphDecodeRunner] = None,
) -> Iterator[str]:
    """Stream generated text deltas token-by-token using `LoopedKVCache`.

    Calls `on_stats(GenerationStats)` once generation finishes (normal stop, max tokens,
    or cancel).
    """
    if not prompt_ids:
        raise ValueError("prompt_ids must be non-empty")

    max_seq_len = int(cfg.max_seq_len)
    if len(prompt_ids) >= max_seq_len:
        prompt_ids = prompt_ids[-(max_seq_len - 1) :]
    avail = max(1, max_seq_len - len(prompt_ids))
    max_steps = min(max(1, int(gen_cfg.max_new_tokens)), avail)

    stop_ids = set(gen_cfg.stop_ids) if gen_cfg.stop_ids else get_stop_token_ids(
        tokenizer, raw=gen_cfg.raw
    )
    eff_loops = (
        int(gen_cfg.num_loops)
        if gen_cfg.num_loops is not None and cfg.is_looped
        else (int(cfg.default_num_loops) if cfg.is_looped else 1)
    )
    call_loops: Optional[int] = eff_loops if cfg.is_looped else None

    fwd_params = inspect.signature(model.forward).parameters
    supports_kv_cache = ("use_cache" in fwd_params) and ("past_key_values" in fwd_params)
    # Quad-RBF models are included when their projection accepts q_emb:
    # final_quad_hidden is then threaded into _project_logits_from_emb below.
    quad_head = bool(getattr(model, "use_quad_rbf_head", False))
    quad_proj_ok = _supports_quad_projection(model)
    has_shortlist = getattr(model, "head_shortlist", None) is not None
    _proj_fn = getattr(model, "_project_logits_from_emb", None)
    _shortlist_proj_ok = (
        (not has_shortlist)
        or (
            "final_normed_hidden" in getattr(ModelOutput, "__dataclass_fields__", {})
            and _supports_normed_projection(model)
            and gen_cfg.loopcd_mode == "none"
            and not gen_cfg.loopcd_adaptive
        )
    )
    supports_final_hidden = (
        ("return_logits" in fwd_params)
        and ("return_final_hidden" in fwd_params)
        and callable(_proj_fn)
        and ((not quad_head) or quad_proj_ok)
        and _shortlist_proj_ok
    )
    supports_loopcd = ("loopcd_mode" in fwd_params) and cfg.is_looped
    if gen_cfg.loopcd_adaptive and gen_cfg.loopcd_mode != "logits":
        raise ValueError(
            "loopcd_adaptive requires loopcd_mode='logits' for cosine-gated "
            "generation-time logits contrast"
        )
    anchor = gen_cfg.loopcd_anchor
    if anchor == "auto":
        anchor = "mid" if gen_cfg.loopcd_adaptive else "fixed"
    early_loop_eff = eval_probes.resolve_early_loop(
        gen_cfg.loopcd_early_loop, call_loops, anchor
    )
    loopcd_kwargs: dict[str, Any] = {}
    if supports_loopcd and gen_cfg.loopcd_mode != "none":
        loopcd_kwargs = {
            "loopcd_mode": gen_cfg.loopcd_mode,
            "loopcd_early_loop": int(early_loop_eff),
            "loopcd_alpha": float(gen_cfg.loopcd_alpha),
            "loopcd_beta": float(gen_cfg.loopcd_beta),
            # generation path: plausibility truncation to -inf is safe here
            "loopcd_mask_plausibility": True,
        }

    active_runner: Optional[CUDAGraphDecodeRunner] = None
    if supports_kv_cache and supports_final_hidden and gen_cfg.cudagraph_decode:
        if decode_runner is not None and decode_runner.compatible:
            active_runner = decode_runner
        elif (
            decode_runner is None
            and device.type == "cuda"
            and CUDAGraphDecodeRunner.is_model_compatible(model)
        ):
            active_runner = CUDAGraphDecodeRunner(
                model,
                enabled=True,
                dtype=dtype,
                device=device,
                max_seq_len=max_seq_len,
            )

    past_key_values = (
        LoopedKVCache(max_seq_len=max_seq_len)
        if (supports_kv_cache and active_runner is None)
        else None
    )
    step_input = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    full_seq = step_input

    autocast_ctx = _make_autocast_ctx(device, dtype)
    decoder = IncrementalDecoder(tokenizer)
    think_tracker = ThinkStreamParser()
    loop_breaker = (
        ThinkLoopBreaker(
            window=gen_cfg.think_loop_window,
            repeat_threshold=gen_cfg.think_loop_threshold,
            streak_limit=gen_cfg.think_loop_streak,
        )
        if gen_cfg.think_loop_breaker
        else None
    )
    think_close_ids = (
        tokenizer.encode("</think>\n", add_special_tokens=False)
        if (loop_breaker is not None or int(gen_cfg.max_think_tokens) > 0)
        else []
    )
    pending_force: list[int] = []
    generated_ids: list[int] = []
    think_tokens = 0
    stop_reason = "length"
    t0 = time.perf_counter()

    loop_autocast = autocast_ctx() if active_runner is None else nullcontext()
    with loop_autocast:
        for step_idx in range(max_steps):
            if cancel_event is not None and cancel_event.is_set():
                stop_reason = "cancelled"
                break

            if active_runner is not None:
                if step_idx == 0:
                    step_out = active_runner.prefill(
                        step_input,
                        max_new_tokens=max_steps,
                        num_loops=call_loops,
                        dtype=dtype,
                        loopcd_mode=(gen_cfg.loopcd_mode if supports_loopcd else "none"),
                        loopcd_early_loop=int(early_loop_eff),
                        loopcd_alpha=float(gen_cfg.loopcd_alpha),
                        loopcd_beta=float(gen_cfg.loopcd_beta),
                        loopcd_mask_plausibility=True,
                        return_loopcd_early=bool(
                            gen_cfg.loopcd_adaptive and gen_cfg.loopcd_mode == "logits"
                        ),
                    )
                else:
                    step_out = active_runner.decode_step(step_input)
                next_logits = step_out.logits[0]
                if (
                    gen_cfg.loopcd_adaptive
                    and step_out.early_logits is not None
                    and step_out.final_hidden is not None
                    and step_out.early_hidden is not None
                ):
                    next_logits = eval_probes.apply_loopcd_logits_gated(
                        next_logits.unsqueeze(0),
                        step_out.early_logits,
                        step_out.final_hidden,
                        step_out.early_hidden,
                        alpha0=gen_cfg.loopcd_alpha,
                        tau=gen_cfg.loopcd_tau,
                        beta=gen_cfg.loopcd_beta,
                        for_sampling=True,
                    ).squeeze(0)
            else:
                if supports_kv_cache and supports_final_hidden:
                    out = model(
                        step_input,
                        num_loops=call_loops,
                        return_logits=False,
                        return_final_hidden=True,
                        past_key_values=past_key_values,
                        use_cache=True,
                        **loopcd_kwargs,
                    )
                    past_key_values = getattr(out, "past_key_values", past_key_values)
                    quad_last = getattr(out, "final_quad_hidden", None)
                    if quad_last is not None and not quad_proj_ok:
                        quad_last = None
                    normed_last = getattr(out, "final_normed_hidden", None) if has_shortlist else None
                    if has_shortlist and normed_last is None:
                        raise RuntimeError(
                            "TieredQuadHead (head_shortlist) requires ModelOutput.final_normed_hidden"
                        )
                    next_logits = model._project_logits_from_emb(
                        out.final_hidden[:, -1:, :],
                        quad_last[:, -1:, :] if quad_last is not None else None,
                        **({"normed_h": normed_last[:, -1:, :]} if normed_last is not None else {}),
                    ).squeeze(0).squeeze(0)
                    early_hidden = getattr(out, "loopcd_early_hidden", None)
                    if early_hidden is not None:
                        early_quad = getattr(out, "loopcd_early_quad", None)
                        if early_quad is not None and not quad_proj_ok:
                            early_quad = None
                        early_logits = model._project_logits_from_emb(
                            early_hidden[:, -1:, :],
                            early_quad[:, -1:, :] if early_quad is not None else None,
                        ).squeeze(0).squeeze(0)
                        if gen_cfg.loopcd_adaptive:
                            next_logits = eval_probes.apply_loopcd_logits_gated(
                                next_logits.unsqueeze(0).unsqueeze(0),
                                early_logits.unsqueeze(0).unsqueeze(0),
                                out.final_hidden[:, -1:, :],
                                early_hidden[:, -1:, :],
                                alpha0=gen_cfg.loopcd_alpha,
                                tau=gen_cfg.loopcd_tau,
                                beta=gen_cfg.loopcd_beta,
                                for_sampling=True,
                            ).squeeze(0).squeeze(0)
                        else:
                            next_logits = apply_loopcd_logits(
                                next_logits,
                                early_logits,
                                alpha=gen_cfg.loopcd_alpha,
                                beta=gen_cfg.loopcd_beta,
                                for_sampling=True,
                            )
                elif supports_kv_cache:
                    out = model(
                        step_input,
                        num_loops=call_loops,
                        past_key_values=past_key_values,
                        use_cache=True,
                        **loopcd_kwargs,
                    )
                    past_key_values = getattr(out, "past_key_values", past_key_values)
                    next_logits = out.logits[0, -1, :]
                elif supports_final_hidden:
                    out = model(
                        full_seq,
                        num_loops=call_loops,
                        return_logits=False,
                        return_final_hidden=True,
                        **loopcd_kwargs,
                    )
                    quad_last = getattr(out, "final_quad_hidden", None)
                    if quad_last is not None and not quad_proj_ok:
                        quad_last = None
                    normed_last = getattr(out, "final_normed_hidden", None) if has_shortlist else None
                    if has_shortlist and normed_last is None:
                        raise RuntimeError(
                            "TieredQuadHead (head_shortlist) requires ModelOutput.final_normed_hidden"
                        )
                    next_logits = model._project_logits_from_emb(
                        out.final_hidden[:, -1:, :],
                        quad_last[:, -1:, :] if quad_last is not None else None,
                        **({"normed_h": normed_last[:, -1:, :]} if normed_last is not None else {}),
                    ).squeeze(0).squeeze(0)
                    early_hidden = getattr(out, "loopcd_early_hidden", None)
                    if early_hidden is not None:
                        early_quad = getattr(out, "loopcd_early_quad", None)
                        if early_quad is not None and not quad_proj_ok:
                            early_quad = None
                        early_logits = model._project_logits_from_emb(
                            early_hidden[:, -1:, :],
                            early_quad[:, -1:, :] if early_quad is not None else None,
                        ).squeeze(0).squeeze(0)
                        if gen_cfg.loopcd_adaptive:
                            next_logits = eval_probes.apply_loopcd_logits_gated(
                                next_logits.unsqueeze(0).unsqueeze(0),
                                early_logits.unsqueeze(0).unsqueeze(0),
                                out.final_hidden[:, -1:, :],
                                early_hidden[:, -1:, :],
                                alpha0=gen_cfg.loopcd_alpha,
                                tau=gen_cfg.loopcd_tau,
                                beta=gen_cfg.loopcd_beta,
                                for_sampling=True,
                            ).squeeze(0).squeeze(0)
                        else:
                            next_logits = apply_loopcd_logits(
                                next_logits,
                                early_logits,
                                alpha=gen_cfg.loopcd_alpha,
                                beta=gen_cfg.loopcd_beta,
                                for_sampling=True,
                            )
                else:
                    out = model(full_seq, num_loops=call_loops, **loopcd_kwargs)
                    next_logits = out.logits[0, -1, :]

            from_pending = bool(pending_force)
            if from_pending:
                tok = pending_force.pop(0)
            else:
                tok = sample_next_token(
                    next_logits,
                    generated_ids=generated_ids,
                    temperature=gen_cfg.temperature,
                    top_p=gen_cfg.top_p,
                    top_k=gen_cfg.top_k,
                    min_p=gen_cfg.min_p,
                    repetition_penalty=gen_cfg.repetition_penalty,
                    dry_multiplier=gen_cfg.dry_multiplier,
                    dry_base=gen_cfg.dry_base,
                    dry_allowed_length=gen_cfg.dry_allowed_length,
                    dry_range=gen_cfg.dry_range,
                    xtc_probability=gen_cfg.xtc_probability,
                    xtc_threshold=gen_cfg.xtc_threshold,
                    in_think=think_tracker.in_think,
                )

            if tok in stop_ids:
                stop_reason = "stop"
                break

            generated_ids.append(tok)
            delta = decoder.push(tok)
            prev_in_think = think_tracker.in_think
            if delta:
                think_tracker.push(delta)
                yield delta
            now_in_think = think_tracker.in_think

            force_close = False
            force_reason = "think_loop_breaker"
            # Transition accounting runs even for pending force-close tokens so the
            # think token budget resets as soon as a block closes.
            if now_in_think and not prev_in_think:
                think_tokens = 0
            elif now_in_think and prev_in_think:
                think_tokens += 1
            elif prev_in_think and not now_in_think:
                think_tokens = 0
            if not from_pending:
                max_think = int(gen_cfg.max_think_tokens)
                if max_think > 0 and now_in_think and think_tokens >= max_think:
                    force_close = True
                    force_reason = "max_think_tokens"
                    if loop_breaker is not None:
                        loop_breaker.reset()
                if (
                    loop_breaker is not None
                    and loop_breaker.update(tok, in_think=now_in_think)
                ):
                    loop_breaker.reset()
                    force_close = True
                    force_reason = "think_loop_breaker"
            if force_close:
                if think_close_ids:
                    pending_force.extend(think_close_ids)
                else:
                    stop_reason = force_reason
                    break

            next_tok_t = torch.tensor([[tok]], dtype=torch.long, device=device)
            if active_runner is not None or (supports_kv_cache and past_key_values is not None):
                step_input = next_tok_t
            else:
                full_seq = torch.cat([full_seq, next_tok_t], dim=1)
                step_input = full_seq

    tail = decoder.flush()
    if tail:
        yield tail

    dt = max(1e-6, time.perf_counter() - t0)
    n_tok = len(generated_ids)
    stats = GenerationStats(
        tokens=n_tok,
        seconds=round(dt, 3),
        tok_per_sec=round(n_tok / dt, 1),
        num_loops=eff_loops,
        stop_reason=stop_reason,
    )
    if on_stats is not None:
        on_stats(stats)


# ---------------------------------------------------------------------------
# Terminal REPL
# ---------------------------------------------------------------------------


@dataclass
class ReplState:
    messages: list[dict[str, str]] = field(default_factory=list)
    loops: int = 4
    max_loops: int = 8
    is_looped: bool = True
    unbounded_loops: bool = False
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 50
    # Anti-repetition defaults ON (sane chat decoding out of the box).
    min_p: float = 0.05
    rep_penalty: float = 1.2
    dry_multiplier: float = 0.8
    dry_base: float = 1.75
    dry_allowed_length: int = 2
    dry_range: int = 256
    xtc_probability: float = 0.0
    xtc_threshold: float = 0.1
    max_new_tokens: int = 512
    max_think_tokens: int = 0
    show_think: bool = True
    raw: bool = False
    system_prompt: Optional[str] = None
    loopcd_mode: str = "none"
    loopcd_early_loop: Any = 1
    loopcd_alpha: float = 0.0
    loopcd_beta: float = 0.0
    loopcd_adaptive: bool = False
    loopcd_tau: float = 0.3
    loopcd_anchor: str = "auto"
    think_loop_breaker: bool = True
    think_loop_window: int = 24
    think_loop_threshold: float = 0.55
    think_loop_streak: int = 3
    cudagraph_decode: bool = True


def handle_slash_command(line: str, state: ReplState) -> tuple[bool, str, bool]:
    """Process a REPL slash command.

    Returns `(handled, message, should_quit)`.
    """
    stripped = line.strip()
    if not stripped.startswith("/"):
        return False, "", False

    parts = stripped.split(maxsplit=1)
    cmd = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if cmd in ("/quit", "/exit"):
        return True, "bye.", True

    if cmd == "/reset":
        state.messages.clear()
        return True, "history cleared.", False

    if cmd == "/loops":
        if not arg:
            cap_str = "unbounded" if state.unbounded_loops else f"max {state.max_loops}"
            return True, f"loops={state.loops} ({cap_str})", False
        if not state.is_looped:
            return True, "model is not looped; /loops has no effect.", False
        try:
            n = int(arg)
        except ValueError:
            rng_str = ">= 1" if state.unbounded_loops else f"1..{state.max_loops}"
            return True, f"invalid loop count: {arg!r} (expected integer {rng_str})", False
        if n < 1 or ((not state.unbounded_loops) and n > state.max_loops):
            rng_str = ">= 1" if state.unbounded_loops else f"1..{state.max_loops}"
            return True, f"loop count {n} out of range {rng_str}", False
        state.loops = n
        return True, f"loops set to {n}", False

    if cmd == "/temp":
        if not arg:
            return True, f"temp={state.temperature}", False
        try:
            val = float(arg)
        except ValueError:
            return True, f"invalid temperature: {arg!r} (expected float >= 0)", False
        if val < 0.0:
            return True, "temperature must be >= 0 (0 = greedy).", False
        state.temperature = val
        return True, f"temperature set to {val}", False

    if cmd == "/think":
        low = arg.lower()
        if not low:
            return True, f"think={'on' if state.show_think else 'off'}", False
        if low in ("on", "true", "1", "show"):
            state.show_think = True
            return True, "think display on", False
        if low in ("off", "false", "0", "hide"):
            state.show_think = False
            return True, "think display off", False
        return True, f"invalid /think value: {arg!r} (use on|off)", False

    if cmd == "/raw":
        low = arg.lower()
        if not low:
            return True, f"raw={'on' if state.raw else 'off'}", False
        if low in ("on", "true", "1"):
            state.raw = True
            return True, "raw prompt mode on", False
        if low in ("off", "false", "0"):
            state.raw = False
            return True, "raw prompt mode off", False
        return True, f"invalid /raw value: {arg!r} (use on|off)", False

    if cmd == "/help":
        return (
            True,
            "commands: /reset, /loops N, /temp X, /think on|off, /raw on|off, /quit",
            False,
        )

    return True, f"unknown command: {cmd} (try /help)", False


def _color(text: str, code: str, use_color: bool) -> str:
    return f"{code}{text}{ANSI_RESET}" if use_color else text


def run_repl(
    model: nn.Module,
    tokenizer,
    cfg: ModelConfig,
    info: dict[str, Any],
    state: ReplState,
    *,
    use_color: bool = True,
) -> None:
    device = torch.device(info["device"])
    dtype = getattr(torch, info["dtype"])
    p_total = info["params"]["total_params"] / 1e6
    p_bb = info["params"]["backbone_params"] / 1e6
    step_str = f" step={info['step']}" if info.get("step") is not None else ""
    banner = (
        f"kairo-50m chat | {info['variant']}{step_str} | "
        f"{p_bb:.1f}M backbone ({p_total:.1f}M total) | "
        f"{info['device']} {info['dtype']} engram={info['engram_device']} | "
        f"loops={state.loops}/{state.max_loops} temp={state.temperature}"
    )
    print(_color(banner, ANSI_BOLD, use_color))
    print(_color("type /help for commands, /quit to exit.", ANSI_DIM, use_color))
    repl_decode_runner: Optional[CUDAGraphDecodeRunner] = (
        CUDAGraphDecodeRunner(
            model,
            enabled=state.cudagraph_decode,
            dtype=dtype,
            device=device,
            max_seq_len=cfg.max_seq_len,
        )
        if (state.cudagraph_decode and device.type == "cuda" and CUDAGraphDecodeRunner.is_model_compatible(model))
        else None
    )

    while True:
        try:
            prompt_label = _color("\nyou> ", ANSI_GREEN + ANSI_BOLD, use_color)
            user_text = input(prompt_label)
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not user_text.strip():
            continue

        handled, msg, should_quit = handle_slash_command(user_text, state)
        if handled:
            if msg:
                print(_color(msg, ANSI_YELLOW, use_color))
            if should_quit:
                break
            continue

        state.messages.append({"role": "user", "content": user_text})
        max_prompt_len = max(1, cfg.max_seq_len - min(state.max_new_tokens, cfg.max_seq_len // 2))
        prompt_ids = format_chat_prompt_ids(
            tokenizer,
            state.messages,
            raw=state.raw,
            system_prompt=state.system_prompt,
            max_prompt_len=max_prompt_len,
        )
        gen_cfg = GenerationConfig(
            temperature=state.temperature,
            top_p=state.top_p,
            top_k=state.top_k,
            min_p=state.min_p,
            repetition_penalty=state.rep_penalty,
            dry_multiplier=state.dry_multiplier,
            dry_base=state.dry_base,
            dry_allowed_length=state.dry_allowed_length,
            dry_range=state.dry_range,
            xtc_probability=state.xtc_probability,
            xtc_threshold=state.xtc_threshold,
            max_new_tokens=state.max_new_tokens,
            max_think_tokens=state.max_think_tokens,
            num_loops=state.loops if state.is_looped else None,
            raw=state.raw,
            stop_ids=get_stop_token_ids(tokenizer, raw=state.raw),
            loopcd_mode=state.loopcd_mode,
            loopcd_early_loop=state.loopcd_early_loop,
            loopcd_alpha=state.loopcd_alpha,
            loopcd_beta=state.loopcd_beta,
            loopcd_adaptive=state.loopcd_adaptive,
            loopcd_tau=state.loopcd_tau,
            loopcd_anchor=state.loopcd_anchor,
            think_loop_breaker=state.think_loop_breaker,
            think_loop_window=state.think_loop_window,
            think_loop_threshold=state.think_loop_threshold,
            think_loop_streak=state.think_loop_streak,
            cudagraph_decode=state.cudagraph_decode,
        )

        cancel_event = threading.Event()
        prev_sigint = signal.getsignal(signal.SIGINT)

        def _on_sigint(_sig, _frame):
            cancel_event.set()

        signal.signal(signal.SIGINT, _on_sigint)
        print(_color("kairo> ", ANSI_CYAN + ANSI_BOLD, use_color), end="", flush=True)

        full_reply_parts: list[str] = []
        parser = ThinkStreamParser()
        stats_holder: list[GenerationStats] = []
        suppressed_think_notice = False

        try:
            for chunk in stream_generate(
                model,
                tokenizer,
                prompt_ids,
                gen_cfg,
                cfg,
                device,
                dtype,
                cancel_event=cancel_event,
                on_stats=stats_holder.append,
                decode_runner=repl_decode_runner,
            ):
                full_reply_parts.append(chunk)
                for kind, seg in parser.push(chunk):
                    if kind == "think":
                        if state.show_think:
                            print(_color(seg, ANSI_THINK, use_color), end="", flush=True)
                        elif not suppressed_think_notice:
                            print(_color("[thinking hidden] ", ANSI_DIM, use_color), end="", flush=True)
                            suppressed_think_notice = True
                    else:
                        print(seg, end="", flush=True)

            for kind, seg in parser.flush():
                if kind == "think":
                    if state.show_think:
                        print(_color(seg, ANSI_THINK, use_color), end="", flush=True)
                else:
                    print(seg, end="", flush=True)
        finally:
            signal.signal(signal.SIGINT, prev_sigint)

        print()
        reply_text = "".join(full_reply_parts)
        if not state.raw and reply_text:
            history_text = strip_think_for_history(reply_text)
            if history_text:
                state.messages.append({"role": "assistant", "content": history_text})
        elif state.raw:
            state.messages.clear()

        if stats_holder:
            st = stats_holder[0]
            stat_line = (
                f"[{st.tokens} tok | {st.seconds:.2f}s | {st.tok_per_sec:.1f} tok/s "
                f"| loops={st.num_loops} | {st.stop_reason}]"
            )
            print(_color(stat_line, ANSI_DIM, use_color))


# ---------------------------------------------------------------------------
# Minimal dark-mode SSE web server (stdlib only)
# ---------------------------------------------------------------------------


WEB_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Kairo-50M Chat</title>
<style>
  :root {
    color-scheme: dark;
    --bg: #0f1115;
    --panel: #161a22;
    --border: #262c38;
    --text: #e6e9ef;
    --muted: #8b93a7;
    --accent: #6ea8fe;
    --user-bg: #1f2a3d;
    --bot-bg: #161a22;
    --think-bg: #11151c;
  }
  * { box-sizing: border-box; }
  html, body { height: 100%; margin: 0; background: var(--bg); color: var(--text); font: 15px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
  body { display: flex; flex-direction: column; }
  header {
    display: flex; flex-wrap: wrap; gap: 10px 14px; align-items: center; justify-content: space-between;
    padding: 10px 16px; background: var(--panel); border-bottom: 1px solid var(--border);
  }
  .brand { font-weight: 600; font-size: 15px; }
  .meta { color: var(--muted); font-size: 12px; margin-left: 8px; }
  .controls { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; font-size: 13px; color: var(--muted); }
  .controls label { display: flex; align-items: center; gap: 5px; }
  .controls input[type="number"] {
    width: 64px; background: var(--bg); color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 3px 6px; font-size: 13px;
  }
  button {
    background: var(--bg); color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 5px 10px; font-size: 13px; cursor: pointer;
  }
  button:hover { border-color: var(--accent); }
  button.primary { background: #1e3a5f; border-color: #2f5e99; color: #dbeafe; }
  button:disabled { opacity: 0.5; cursor: not-allowed; }
  main { flex: 1; overflow-y: auto; padding: 18px 16px; display: flex; flex-direction: column; gap: 12px; max-width: 860px; width: 100%; margin: 0 auto; }
  .msg { padding: 10px 14px; border-radius: 10px; border: 1px solid var(--border); white-space: pre-wrap; word-wrap: break-word; }
  .msg.user { background: var(--user-bg); align-self: flex-end; max-width: 85%; }
  .msg.assistant { background: var(--bot-bg); align-self: flex-start; max-width: 92%; width: 100%; }
  details.think {
    margin-bottom: 8px; background: var(--think-bg); border: 1px solid var(--border);
    border-radius: 8px; padding: 6px 10px; color: var(--muted); font-size: 13px;
  }
  details.think summary { cursor: pointer; user-select: none; color: #9aa5b8; font-weight: 500; }
  details.think .think-body { margin-top: 6px; white-space: pre-wrap; font-style: italic; }
  .stats { margin-top: 6px; font-size: 11px; color: var(--muted); }
  footer {
    border-top: 1px solid var(--border); background: var(--panel); padding: 10px 16px;
  }
  form { max-width: 860px; margin: 0 auto; display: flex; gap: 8px; align-items: flex-end; }
  textarea {
    flex: 1; min-height: 44px; max-height: 180px; resize: vertical;
    background: var(--bg); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 10px 12px; font: inherit;
  }
  textarea:focus { outline: none; border-color: var(--accent); }
</style>
</head>
<body>
<header>
  <div>
    <span class="brand">Kairo-50M</span>
    <span class="meta" id="model-meta">loading...</span>
  </div>
  <div class="controls">
    <label>loops <input id="loops" type="number" min="1" max="8" value="4"></label>
    <label>temp <input id="temp" type="number" min="0" max="2" step="0.05" value="0.7"></label>
    <label>max <input id="max_tokens" type="number" min="16" max="2048" step="32" value="512"></label>
    <label><input id="raw" type="checkbox"> raw</label>
    <button id="stop-btn" type="button" disabled>stop</button>
    <button id="reset-btn" type="button">reset</button>
  </div>
</header>
<main id="chat"></main>
<footer>
  <form id="form">
    <textarea id="input" placeholder="message Kairo-50M (Enter to send, Shift+Enter for newline)"></textarea>
    <button id="send-btn" class="primary" type="submit">send</button>
  </form>
</footer>
<script>
const chatEl = document.getElementById('chat');
const formEl = document.getElementById('form');
const inputEl = document.getElementById('input');
const sendBtn = document.getElementById('send-btn');
const stopBtn = document.getElementById('stop-btn');
const resetBtn = document.getElementById('reset-btn');
const loopsEl = document.getElementById('loops');
const tempEl = document.getElementById('temp');
const maxEl = document.getElementById('max_tokens');
const rawEl = document.getElementById('raw');
const metaEl = document.getElementById('model-meta');

let history = [];
let controller = null;

async function loadInfo() {
  try {
    const r = await fetch('/api/info');
    const info = await r.json();
    metaEl.textContent = `${info.variant} · ${info.device} ${info.dtype} · engram=${info.engram_device}`;
    if (!info.unbounded_loops) { loopsEl.max = info.max_loops; } else { loopsEl.removeAttribute('max'); }
    loopsEl.value = info.default_loops;
    if (info.defaults) {
      tempEl.value = info.defaults.temperature;
      maxEl.value = info.defaults.max_new_tokens;
    }
  } catch (e) {
    metaEl.textContent = 'failed to load model info';
  }
}

function addUserMsg(text) {
  const el = document.createElement('div');
  el.className = 'msg user';
  el.textContent = text;
  chatEl.appendChild(el);
  chatEl.scrollTop = chatEl.scrollHeight;
}

function createAssistantMsg() {
  const el = document.createElement('div');
  el.className = 'msg assistant';
  const body = document.createElement('div');
  const stats = document.createElement('div');
  stats.className = 'stats';
  el.appendChild(body);
  el.appendChild(stats);
  chatEl.appendChild(el);
  chatEl.scrollTop = chatEl.scrollHeight;
  return { el, body, stats };
}

function renderAssistantContent(body, text) {
  const openTag = '<think>';
  const closeTag = '</think>';
  body.innerHTML = '';
  let pos = 0;
  while (pos < text.length) {
    const openIdx = text.toLowerCase().indexOf(openTag, pos);
    if (openIdx === -1) {
      const span = document.createElement('span');
      span.textContent = text.slice(pos);
      body.appendChild(span);
      break;
    }
    if (openIdx > pos) {
      const span = document.createElement('span');
      span.textContent = text.slice(pos, openIdx);
      body.appendChild(span);
    }
    const closeIdx = text.toLowerCase().indexOf(closeTag, openIdx + openTag.length);
    const details = document.createElement('details');
    details.className = 'think';
    const summary = document.createElement('summary');
    const tb = document.createElement('div');
    tb.className = 'think-body';
    if (closeIdx === -1) {
      summary.textContent = 'thinking...';
      details.open = true;
      tb.textContent = text.slice(openIdx + openTag.length);
      details.appendChild(summary);
      details.appendChild(tb);
      body.appendChild(details);
      break;
    } else {
      summary.textContent = 'thought';
      tb.textContent = text.slice(openIdx + openTag.length, closeIdx).trim();
      details.appendChild(summary);
      details.appendChild(tb);
      body.appendChild(details);
      pos = closeIdx + closeTag.length;
    }
  }
}

inputEl.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    formEl.requestSubmit();
  }
});

stopBtn.addEventListener('click', () => {
  if (controller) controller.abort();
});

resetBtn.addEventListener('click', async () => {
  if (controller) controller.abort();
  history = [];
  chatEl.innerHTML = '';
  await fetch('/api/reset', { method: 'POST' });
});

formEl.addEventListener('submit', async (e) => {
  e.preventDefault();
  const text = inputEl.value.trim();
  if (!text || controller) return;
  inputEl.value = '';
  addUserMsg(text);
  const raw = rawEl.checked;
  const reqMessages = raw ? [{ role: 'user', content: text }] : [...history, { role: 'user', content: text }];
  if (!raw) history.push({ role: 'user', content: text });

  const ui = createAssistantMsg();
  controller = new AbortController();
  sendBtn.disabled = true;
  stopBtn.disabled = false;
  let fullText = '';

  try {
    const resp = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      signal: controller.signal,
      body: JSON.stringify({
        messages: reqMessages,
        loops: parseInt(loopsEl.value, 10) || undefined,
        temperature: parseFloat(tempEl.value),
        max_new_tokens: parseInt(maxEl.value, 10) || 512,
        raw,
      }),
    });
    if (!resp.ok) {
      ui.body.textContent = `error: HTTP ${resp.status}`;
      return;
    }
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      const parts = buf.split('\n\n');
      buf = parts.pop() || '';
      for (const block of parts) {
        for (const line of block.split('\n')) {
          if (!line.startsWith('data: ')) continue;
          const ev = JSON.parse(line.slice(6));
          if (ev.type === 'token') {
            fullText += ev.text;
            renderAssistantContent(ui.body, fullText);
            chatEl.scrollTop = chatEl.scrollHeight;
          } else if (ev.type === 'stats') {
            ui.stats.textContent = `${ev.tokens} tok · ${ev.seconds.toFixed(2)}s · ${ev.tok_per_sec.toFixed(1)} tok/s · loops=${ev.num_loops} · ${ev.stop_reason}`;
          } else if (ev.type === 'error') {
            ui.stats.textContent = `error: ${ev.error}`;
          }
        }
      }
    }
    if (!raw && fullText) history.push({ role: 'assistant', content: fullText });
  } catch (err) {
    if (err.name === 'AbortError') {
      ui.stats.textContent = 'stopped';
    } else {
      ui.stats.textContent = `error: ${err.message}`;
    }
  } finally {
    controller = null;
    sendBtn.disabled = false;
    stopBtn.disabled = true;
    inputEl.focus();
  }
});

loadInfo();
</script>
</body>
</html>
"""


class ChatWebServer(ThreadingHTTPServer):
    """ThreadingHTTPServer holding model state and a generation lock."""

    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        model: nn.Module,
        tokenizer,
        cfg: ModelConfig,
        info: dict[str, Any],
        defaults: ReplState,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.cfg = cfg
        self.info = info
        self.defaults = defaults
        self.gen_lock = threading.Lock()
        device = torch.device(info["device"])
        dtype = getattr(torch, info["dtype"])
        self.decode_runner: Optional[CUDAGraphDecodeRunner] = (
            CUDAGraphDecodeRunner(
                model,
                enabled=defaults.cudagraph_decode,
                dtype=dtype,
                device=device,
                max_seq_len=cfg.max_seq_len,
            )
            if (defaults.cudagraph_decode and device.type == "cuda" and CUDAGraphDecodeRunner.is_model_compatible(model))
            else None
        )
        super().__init__(server_address, ChatRequestHandler)


class ChatRequestHandler(BaseHTTPRequestHandler):
    server: ChatWebServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_json(self, payload: dict[str, Any], status: int = HTTPStatus.OK) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _send_sse(self, event: dict[str, Any]) -> None:
        data = f"data: {json.dumps(event)}\n\n".encode("utf-8")
        self.wfile.write(data)
        self.wfile.flush()

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/" or self.path.startswith("/?"):
            raw = WEB_HTML.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        if self.path == "/api/info":
            payload = dict(self.server.info)
            payload["default_loops"] = self.server.defaults.loops
            payload["defaults"] = {
                "temperature": self.server.defaults.temperature,
                "top_p": self.server.defaults.top_p,
                "top_k": self.server.defaults.top_k,
                "repetition_penalty": self.server.defaults.rep_penalty,
                "max_new_tokens": self.server.defaults.max_new_tokens,
            }
            self._send_json(payload)
            return

        self._send_json({"error": "not found"}, status=HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:  # noqa: N802
        if self.path == "/api/reset":
            self._send_json({"ok": True})
            return

        if self.path != "/api/chat":
            self._send_json({"error": "not found"}, status=HTTPStatus.NOT_FOUND)
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
        except Exception as err:
            self._send_json({"error": f"invalid JSON: {err}"}, status=HTTPStatus.BAD_REQUEST)
            return

        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            self._send_json({"error": "messages must be a non-empty list"}, status=HTTPStatus.BAD_REQUEST)
            return

        raw_mode = bool(body.get("raw", self.server.defaults.raw))
        temp = float(body.get("temperature", self.server.defaults.temperature))
        top_p = float(body.get("top_p", self.server.defaults.top_p))
        top_k = int(body.get("top_k", self.server.defaults.top_k))
        min_p = float(body.get("min_p", self.server.defaults.min_p))
        rep_penalty = float(body.get("repetition_penalty", self.server.defaults.rep_penalty))
        dry_multiplier = float(body.get("dry_multiplier", self.server.defaults.dry_multiplier))
        dry_base = float(body.get("dry_base", self.server.defaults.dry_base))
        dry_allowed_length = int(body.get("dry_allowed_length", self.server.defaults.dry_allowed_length))
        dry_range = int(body.get("dry_range", self.server.defaults.dry_range))
        xtc_probability = float(body.get("xtc_probability", self.server.defaults.xtc_probability))
        xtc_threshold = float(body.get("xtc_threshold", self.server.defaults.xtc_threshold))
        think_loop_breaker = bool(body.get("think_loop_breaker", self.server.defaults.think_loop_breaker))
        think_loop_window = int(body.get("think_loop_window", self.server.defaults.think_loop_window))
        think_loop_threshold = float(body.get("think_loop_threshold", self.server.defaults.think_loop_threshold))
        think_loop_streak = int(body.get("think_loop_streak", self.server.defaults.think_loop_streak))
        max_new_tokens = int(body.get("max_new_tokens", self.server.defaults.max_new_tokens))
        max_think_tokens = int(
            body.get("max_think_tokens", self.server.defaults.max_think_tokens)
        )
        req_loops = body.get("loops", self.server.defaults.loops)
        loops: Optional[int] = None
        if self.server.cfg.is_looped and req_loops is not None:
            if _is_unbounded_stationary_loops(self.server.cfg):
                loops = max(1, int(req_loops))
            else:
                loops = max(1, min(int(req_loops), int(self.server.cfg.max_loops)))

        max_prompt_len = max(
            1, self.server.cfg.max_seq_len - min(max_new_tokens, self.server.cfg.max_seq_len // 2)
        )
        prompt_ids = format_chat_prompt_ids(
            self.server.tokenizer,
            messages,
            raw=raw_mode,
            system_prompt=self.server.defaults.system_prompt,
            max_prompt_len=max_prompt_len,
        )
        gen_cfg = GenerationConfig(
            temperature=max(0.0, temp),
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            repetition_penalty=rep_penalty,
            dry_multiplier=dry_multiplier,
            dry_base=dry_base,
            dry_allowed_length=dry_allowed_length,
            dry_range=dry_range,
            xtc_probability=xtc_probability,
            xtc_threshold=xtc_threshold,
            max_new_tokens=max(1, max_new_tokens),
            max_think_tokens=max(0, max_think_tokens),
            num_loops=loops,
            raw=raw_mode,
            stop_ids=get_stop_token_ids(self.server.tokenizer, raw=raw_mode),
            loopcd_mode=str(body.get("loopcd_mode", self.server.defaults.loopcd_mode)),
            loopcd_early_loop=body.get(
                "loopcd_early_loop", self.server.defaults.loopcd_early_loop
            ),
            loopcd_alpha=float(body.get("loopcd_alpha", self.server.defaults.loopcd_alpha)),
            loopcd_beta=float(body.get("loopcd_beta", self.server.defaults.loopcd_beta)),
            loopcd_adaptive=bool(
                body.get("loopcd_adaptive", self.server.defaults.loopcd_adaptive)
            ),
            loopcd_tau=float(body.get("loopcd_tau", self.server.defaults.loopcd_tau)),
            loopcd_anchor=str(
                body.get("loopcd_anchor", self.server.defaults.loopcd_anchor)
            ),
            think_loop_breaker=think_loop_breaker,
            think_loop_window=think_loop_window,
            think_loop_threshold=think_loop_threshold,
            think_loop_streak=think_loop_streak,
            cudagraph_decode=self.server.defaults.cudagraph_decode,
        )

        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

        device = torch.device(self.server.info["device"])
        dtype = getattr(torch, self.server.info["dtype"])
        cancel_event = threading.Event()
        stats_holder: list[GenerationStats] = []

        with self.server.gen_lock:
            try:
                for chunk in stream_generate(
                    self.server.model,
                    self.server.tokenizer,
                    prompt_ids,
                    gen_cfg,
                    self.server.cfg,
                    device,
                    dtype,
                    cancel_event=cancel_event,
                    on_stats=stats_holder.append,
                    decode_runner=self.server.decode_runner,
                ):
                    self._send_sse({"type": "token", "text": chunk})
                if stats_holder:
                    st = stats_holder[0]
                    self._send_sse(
                        {
                            "type": "stats",
                            "tokens": st.tokens,
                            "seconds": st.seconds,
                            "tok_per_sec": st.tok_per_sec,
                            "num_loops": st.num_loops,
                            "stop_reason": st.stop_reason,
                        }
                    )
                self._send_sse({"type": "done"})
            except (BrokenPipeError, ConnectionResetError):
                cancel_event.set()
            except Exception as err:
                try:
                    self._send_sse({"type": "error", "error": str(err)})
                except (BrokenPipeError, ConnectionResetError):
                    pass


def run_web(
    model: nn.Module,
    tokenizer,
    cfg: ModelConfig,
    info: dict[str, Any],
    state: ReplState,
    host: str = "127.0.0.1",
    port: int = 7860,
) -> None:
    server = ChatWebServer((host, port), model, tokenizer, cfg, info, state)
    print(f"kairo-50m web chat listening on http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nshutting down...")
    finally:
        server.server_close()


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Interactive chat CLI and minimal dark-mode web UI for Kairo-50M checkpoints."
    )
    p.add_argument(
        "--checkpoint",
        "-c",
        type=str,
        required=True,
        help="Path to checkpoint (.pt) from SFT, GRPO, KD, or Stage 1.",
    )
    p.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device to run backbone on: auto, cuda, or cpu (default: auto).",
    )
    p.add_argument(
        "--dtype",
        type=str,
        default="auto",
        help="Model dtype: auto, bf16, fp16, or fp32 (default: auto).",
    )
    p.add_argument(
        "--engram-device",
        type=str,
        default="auto",
        help="Engram table placement: auto, gpu, or cpu (default: auto).",
    )
    p.add_argument(
        "--loops",
        type=int,
        default=None,
        help="Loop count override (defaults to checkpoint default_num_loops).",
    )
    p.add_argument("--temp", "--temperature", dest="temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--min-p", type=float, default=0.05)
    p.add_argument("--rep-penalty", "--repetition-penalty", dest="rep_penalty", type=float, default=1.2)
    p.add_argument("--dry-multiplier", type=float, default=0.8)
    p.add_argument("--dry-base", type=float, default=1.75)
    p.add_argument("--dry-allowed-length", type=int, default=2)
    p.add_argument("--dry-range", type=int, default=256)
    p.add_argument("--xtc-probability", type=float, default=0.0)
    p.add_argument("--xtc-threshold", type=float, default=0.1)
    p.add_argument(
        "--think-loop-breaker",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Abort runaway <think> loops via ThinkLoopBreaker (default: on; "
        "--no-think-loop-breaker disables).",
    )
    p.add_argument("--think-loop-window", type=int, default=24)
    p.add_argument("--think-loop-threshold", type=float, default=0.55)
    p.add_argument("--think-loop-streak", type=int, default=3)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument(
        "--max-think-tokens",
        type=int,
        default=0,
        help="Force-close <think> after this many think tokens (0 = disabled; default: 0).",
    )
    p.add_argument(
        "--loopcd-mode",
        type=str,
        default="none",
        choices=["none", "logits", "hidden", "hidden_ortho"],
        help="Loop-wise Contrastive Decoding mode: none, logits, hidden, or hidden_ortho (default: none).",
    )
    p.add_argument(
        "--loopcd-early-loop",
        type=eval_probes.parse_early_loop_spec,
        default=1,
        help="1-indexed early reference loop b in [1, loops-1], or 'mid' for R//2 (default: 1).",
    )
    p.add_argument(
        "--loopcd-adaptive",
        action="store_true",
        help="Cosine-gated adaptive LoopCD alpha on generation logits (requires --loopcd-mode logits).",
    )
    p.add_argument("--loopcd-tau", type=float, default=0.3)
    p.add_argument(
        "--loopcd-anchor",
        type=str,
        default="auto",
        choices=["auto", "fixed", "mid", "supervised"],
        help="LoopCD early anchor: auto/fixed/mid/supervised (default: auto).",
    )
    p.add_argument(
        "--loopcd-alpha",
        type=float,
        default=0.0,
        help="LoopCD contrast strength alpha >= 0 (default: 0.0).",
    )
    p.add_argument(
        "--loopcd-beta",
        type=float,
        default=0.0,
        help="Optional adaptive plausibility cutoff beta in [0, 1] for LoopCD-Logits (default: 0.0).",
    )
    p.add_argument("--system", type=str, default=None, help="Optional system prompt.")
    p.add_argument("--raw", action="store_true", help="Disable ChatML wrapping.")
    p.add_argument("--no-think", action="store_true", help="Hide <think>...</think> blocks in terminal.")
    p.add_argument("--no-color", action="store_true", help="Disable ANSI colors in terminal.")
    p.add_argument(
        "--cudagraph-decode",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Enable static-capacity KV cache + torch.cuda.CUDAGraph T=1 decode capture on CUDA "
            "(default: on; --no-cudagraph-decode forces eager decode)."
        ),
    )
    p.add_argument("--web", action="store_true", help="Serve minimal dark-mode web UI via SSE.")
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=7860)
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    model, cfg, info = load_checkpoint(
        args.checkpoint,
        device_arg=args.device,
        dtype_arg=args.dtype,
        engram_device_arg=args.engram_device,
    )
    tokenizer = load_qwen_tokenizer(cfg.tokenizer_name)

    unbounded_loops = _is_unbounded_stationary_loops(cfg)
    if cfg.is_looped:
        if args.loops is not None:
            if args.loops < 1 or ((not unbounded_loops) and args.loops > cfg.max_loops):
                rng_str = ">= 1" if unbounded_loops else f"1..{cfg.max_loops}"
                raise ValueError(f"--loops {args.loops} out of range {rng_str}")
            eff_loops = args.loops
        else:
            eff_loops = int(cfg.default_num_loops)
        max_loops = int(cfg.max_loops)
    else:
        eff_loops = 1
        max_loops = 1

    state = ReplState(
        loops=eff_loops,
        max_loops=max_loops,
        is_looped=bool(cfg.is_looped),
        unbounded_loops=unbounded_loops,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        min_p=args.min_p,
        rep_penalty=args.rep_penalty,
        dry_multiplier=args.dry_multiplier,
        dry_base=args.dry_base,
        dry_allowed_length=args.dry_allowed_length,
        dry_range=args.dry_range,
        xtc_probability=args.xtc_probability,
        xtc_threshold=args.xtc_threshold,
        max_new_tokens=args.max_new_tokens,
        max_think_tokens=args.max_think_tokens,
        show_think=not args.no_think,
        raw=args.raw,
        system_prompt=args.system,
        loopcd_mode=args.loopcd_mode,
        loopcd_early_loop=args.loopcd_early_loop,
        loopcd_alpha=args.loopcd_alpha,
        loopcd_beta=args.loopcd_beta,
        loopcd_adaptive=args.loopcd_adaptive,
        loopcd_tau=args.loopcd_tau,
        loopcd_anchor=args.loopcd_anchor,
        think_loop_breaker=args.think_loop_breaker,
        think_loop_window=args.think_loop_window,
        think_loop_threshold=args.think_loop_threshold,
        think_loop_streak=args.think_loop_streak,
        cudagraph_decode=bool(args.cudagraph_decode),
    )

    if args.web:
        run_web(model, tokenizer, cfg, info, state, host=args.host, port=args.port)
    else:
        use_color = (not args.no_color) and sys.stdout.isatty()
        run_repl(model, tokenizer, cfg, info, state, use_color=use_color)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
