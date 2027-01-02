"""Stage 2 Online Logit Knowledge Distillation (KD) from Qwen4 / Qwen3.6 (or compatible teacher).

Features:
  - Loads pretrained student checkpoint + HF teacher (default: Qwen/Qwen4-35B-A3B-FP8).
  - Supports multimodal ForConditionalGeneration (AutoModelForImageTextToText) and CausalLM teachers.
  - Supports teacher dtypes: bf16, fp8 (native FP8 or torchao), int8 (bitsandbytes), fp32.
  - Chunked teacher top-K extraction (default K=64) and chunked student top-K KL + CE loss
    so [B*T, 248320] logits are never materialized in full on GPU.
  - Multi-exit KD and variable-loop (--min-loops / --max-loops) support for looped_50m / looped_engram_50m.
  - Reads pre-tokenized uint32 .bin shards (--data-path), HF streaming, or --synthetic.
  - Supports AdamW or Muon+AdamW, WSD/Cosine LR schedule, --resume auto, and backup hooks.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import http.client
import inspect
import json
import math
import os
import random
import time
import urllib.parse
import warnings
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import (
    ModelConfig,
    QWEN_EOT_TOKEN_ID,
    QWEN_IM_END_TOKEN_ID,
    QWEN_TOKENIZER_NAME,
    get_preset_config,
)
from data import BinShardStream, CUDAStreamPrefetcher, parse_source_weights
from fp8_utils import apply_fp8_training, recommend_fp8_recipe, refresh_fp8_weights
from logit_shards import (
    DEFAULT_INTERLEAVE_SHARDS,
    MAX_INTERLEAVE_SHARDS,
    InterleavedLogitShardStream,
    OfflineLogitShardDataset,
    _probe_manifest_logz_temperature,
    _probe_manifest_val_reserve_tokens,
    discover_logit_shards,
    read_logit_shard_header,
)
from losses import (
    chunked_linear_cross_entropy,
    chunked_quad_rbf_cross_entropy,
    chunked_topk_kd_loss,
    chunked_topk_kd_loss_multi,
    quad_rbf_weight_h2,
)
from model import ModelOutput, build_model, count_parameters, resolve_loop_range
from optim import (
    MuonAdamW,
    build_optimizer,
    combined_grad_norms,
    load_optimizer_state_compat,
    resolve_fp8_ce_flag,
)
from tokenizer_utils import load_qwen_tokenizer
from train_sft import PackedSFTStream
from train import (
    _ASYNC_BACKUP,
    _ASYNC_CKPT_WRITER,
    EmaShadow,
    FineWebEduStream,
    SyntheticTokenStream,
    _save_checkpoint_dispatch,
    backup_checkpoint,
    evaluate_val,
    find_resume_checkpoint,
    get_lr_multiplier,
    link_or_copy_checkpoint,
    resolve_fp8_dw_mode,
    rotate_step_checkpoints,
    save_checkpoint,
    set_seed,
    unwrap_model,
)

DEFAULT_KD_TEACHER = "Qwen/Qwen4-35B-A3B-FP8"

_MULTIMODAL_CONDGEN_MODEL_TYPES = frozenset(
    {
        "qwen4_moe",
        "qwen4",
        "qwen3_5",
        "qwen3_5_moe",
        "qwen3_6",
        "qwen3_6_moe",
    }
)


def _is_multimodal_condgen_config(cfg: Any) -> bool:
    """Return True if HF config represents a multimodal *ForConditionalGeneration model."""
    if cfg is None:
        return False
    archs = getattr(cfg, "architectures", None) or []
    if any("ForConditionalGeneration" in str(a) for a in archs):
        return True
    model_type = str(getattr(cfg, "model_type", "") or "").lower()
    return model_type in _MULTIMODAL_CONDGEN_MODEL_TYPES


def _is_native_fp8_config(cfg: Any, teacher_name: str) -> bool:
    """Return True if teacher repo or HF config specifies native FP8 quantization."""
    if "fp8" in teacher_name.lower():
        return True
    qcfg = getattr(cfg, "quantization_config", None) if cfg is not None else None
    if isinstance(qcfg, dict):
        return str(qcfg.get("quant_method", "")).lower() == "fp8"
    if qcfg is not None:
        return str(getattr(qcfg, "quant_method", "")).lower() == "fp8"
    return False


def _sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _compute_source_provenance(args: Any) -> dict[str, Any]:
    """Identity of the inputs that make a KD/GKD run resume-compatible.

    Embeds the student checkpoint content hash (not just its path), teacher
    identity, GKD prompt source and key recipe knobs. Checked on `--resume auto`
    so a stale partial run cannot be resumed from old weights or relabeled.
    """
    student_ckpt = str(getattr(args, "student_ckpt", "") or "").strip()
    student_real = ""
    student_sha = ""
    student_size = 0
    if student_ckpt:
        p = Path(student_ckpt)
        if p.is_file():
            student_real = str(p.resolve())
            student_size = int(p.stat().st_size)
            student_sha = _sha256_file(p)
        else:
            student_real = str(p)
    prov: dict[str, Any] = {
        "student_ckpt": student_real,
        "student_ckpt_sha256": student_sha,
        "student_ckpt_size": student_size,
        "variant": str(getattr(args, "variant", "")),
        "on_policy_gkd": bool(getattr(args, "on_policy_gkd", False)),
        "sft_data": str(getattr(args, "sft_data", "") or ""),
        "gkd_prompts": str(getattr(args, "gkd_prompts", "") or ""),
        "teacher": str(getattr(args, "teacher", "")),
        "teacher_dtype": str(getattr(args, "teacher_dtype", "")),
        "teacher_vllm_url": str(getattr(args, "teacher_vllm_url", "") or ""),
        "teacher_vllm_model": str(getattr(args, "teacher_vllm_model", "") or ""),
        "teacher_logits_dir": str(getattr(args, "teacher_logits_dir", "") or ""),
        "dataset": str(getattr(args, "dataset", "") or ""),
        "dataset_config": str(getattr(args, "dataset_config", "") or ""),
        "data_path": str(getattr(args, "data_path", "") or ""),
        "seed": int(getattr(args, "seed", 0)),
        "kl_mode": str(getattr(args, "kl_mode", "")),
        "alpha": float(getattr(args, "alpha", 0.0)),
        "temperature": getattr(args, "temperature", None),
        "top_k": int(getattr(args, "top_k", 0)),
        "gkd_max_new_tokens": int(getattr(args, "gkd_max_new_tokens", 0)),
        "gkd_temperature": float(getattr(args, "gkd_temperature", 0.0)),
        "gkd_top_p": float(getattr(args, "gkd_top_p", 0.0)),
        "gkd_on_policy_frac": float(getattr(args, "gkd_on_policy_frac", 0.0)),
    }
    return prov


def _validate_resume_provenance(
    resume_payload: dict[str, Any], args: Any, resume_path: Any
) -> None:
    """Fail closed when `--resume auto` finds an unmarked or mismatched run."""
    if str(getattr(args, "resume", "")).strip().lower() != "auto":
        return
    saved = resume_payload.get("source_provenance")
    if not isinstance(saved, dict):
        raise ValueError(
            f"unmarked pre-existing resume checkpoint {resume_path} (missing "
            "source_provenance); refusing --resume auto. Use a fresh --out-dir or "
            "pass an explicit --resume path only if you know its provenance."
        )
    current = _compute_source_provenance(args)
    # Compare source-identity keys; training-budget knobs (max_steps/lr/save_every)
    # are allowed to change on resume (e.g. extending a run).
    source_keys = (
        "student_ckpt",
        "student_ckpt_sha256",
        "student_ckpt_size",
        "variant",
        "on_policy_gkd",
        "sft_data",
        "gkd_prompts",
        "teacher",
        "teacher_dtype",
        "teacher_vllm_url",
        "teacher_vllm_model",
        "teacher_logits_dir",
        "dataset",
        "dataset_config",
        "data_path",
        "seed",
        "kl_mode",
        "alpha",
        "top_k",
        "gkd_max_new_tokens",
        "gkd_temperature",
        "gkd_top_p",
        "gkd_on_policy_frac",
    )
    diffs = []
    for key in source_keys:
        if saved.get(key) != current.get(key):
            diffs.append(f"{key}: saved={saved.get(key)!r} current={current.get(key)!r}")
    if diffs:
        raise ValueError(
            f"resume provenance mismatch for {resume_path}: " + "; ".join(diffs)
            + ". Refusing to resume a run whose student/teacher/data source changed."
        )


def _load_teacher_config(teacher_name: str, trust_remote_code: bool = False) -> tuple[Any, bool]:
    """Best-effort AutoConfig probe; returns (config_or_None, used_trust_remote_code)."""
    from transformers import AutoConfig

    try:
        cfg = AutoConfig.from_pretrained(teacher_name, trust_remote_code=trust_remote_code)
        return cfg, trust_remote_code
    except (KeyError, ValueError) as err:
        err_msg = str(err).lower()
        if not trust_remote_code and (
            "trust_remote_code" in err_msg
            or "does not recognize this architecture" in err_msg
            or "model type" in err_msg
            or "qwen4" in err_msg
        ):
            print(
                f"[kd] note: retrying AutoConfig for {teacher_name!r} with trust_remote_code=True",
                flush=True,
            )
            try:
                cfg = AutoConfig.from_pretrained(teacher_name, trust_remote_code=True)
                return cfg, True
            except Exception as retry_err:
                if "qwen4" in str(retry_err).lower() or "qwen4" in err_msg:
                    raise RuntimeError(
                        f"Installed transformers does not recognize teacher {teacher_name!r} "
                        f"({retry_err}). Upgrade transformers (`pip install -U transformers` or "
                        f"latest main) for qwen4_moe support."
                    ) from retry_err
                print(
                    f"[kd] warning: AutoConfig probe failed for {teacher_name!r}: {retry_err}",
                    flush=True,
                )
                return None, trust_remote_code
        return None, trust_remote_code
    except Exception as err:
        print(
            f"[kd] warning: AutoConfig probe skipped for {teacher_name!r}: {err}",
            flush=True,
        )
        return None, trust_remote_code


def load_teacher_model(
    teacher_name: str,
    teacher_dtype: str,
    device: torch.device,
    trust_remote_code: bool = False,
    attn_implementation: str = "sdpa",
) -> nn.Module:
    """Load a frozen HF teacher (ImageTextToText ForConditionalGeneration or CausalLM).

    Supports native FP8 checkpoints (e.g. Qwen/Qwen4-35B-A3B-FP8, Qwen/Qwen3.6-35B-A3B-FP8),
    bf16, auto, torchao fp8 (non-FP8 repos), int8 (bitsandbytes), and fp32.
    Passes `attn_implementation="sdpa"` by default so 35B teachers avoid slow/OOM eager attention
    at seq_len=2048, with automatic fallback if a teacher backend rejects it.
    Teacher stays eager (never torch.compile'd) because native FP8 quantized weights frequently
    break under Inductor tracing.
    """
    import transformers
    from transformers import AutoModelForCausalLM

    auto_img_text_cls = getattr(transformers, "AutoModelForImageTextToText", None)

    teacher_cfg, use_remote_code = _load_teacher_config(
        teacher_name, trust_remote_code=trust_remote_code
    )
    use_condgen = _is_multimodal_condgen_config(teacher_cfg)
    is_native_fp8_repo = _is_native_fp8_config(teacher_cfg, teacher_name)

    kwargs: dict[str, Any] = {"low_cpu_mem_usage": True}
    if use_remote_code:
        kwargs["trust_remote_code"] = True
    if attn_implementation and attn_implementation != "auto":
        kwargs["attn_implementation"] = attn_implementation

    single_cuda_gpu = device.type == "cuda" and torch.cuda.device_count() <= 1
    cuda_device_map: Any = {"": str(device)} if single_cuda_gpu else "auto"

    if teacher_dtype == "int8":
        try:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
            kwargs["torch_dtype"] = torch.bfloat16 if device.type == "cuda" else torch.float32
            kwargs["device_map"] = cuda_device_map if device.type == "cuda" else {"": "cpu"}
        except Exception as err:
            raise RuntimeError(
                f"teacher-dtype=int8 requires bitsandbytes: {err}"
            ) from err
    elif teacher_dtype == "fp8":
        if is_native_fp8_repo:
            kwargs["torch_dtype"] = "auto"
        else:
            print(
                f"[kd] warning: --teacher-dtype fp8 on non-FP8 repo {teacher_name!r} uses torchao "
                f"linear-only quantization (which skips 3D MoE expert tensors). "
                f"Prefer native FP8 repo {DEFAULT_KD_TEACHER!r} instead.",
                flush=True,
            )
            kwargs["torch_dtype"] = torch.bfloat16
        if device.type == "cuda":
            kwargs["device_map"] = cuda_device_map
    elif teacher_dtype == "auto":
        kwargs["torch_dtype"] = "auto"
        if device.type == "cuda":
            kwargs["device_map"] = cuda_device_map
    elif teacher_dtype == "bf16":
        if is_native_fp8_repo:
            print(
                f"[kd] note: {teacher_name!r} is a native FP8 repo; keeping torch_dtype='auto' "
                f"(ignoring --teacher-dtype bf16)",
                flush=True,
            )
            kwargs["torch_dtype"] = "auto"
        else:
            kwargs["torch_dtype"] = torch.bfloat16
        if device.type == "cuda":
            kwargs["device_map"] = cuda_device_map
    else:
        kwargs["torch_dtype"] = torch.float32
        if device.type == "cuda":
            kwargs["device_map"] = cuda_device_map

    def _from_pretrained_with_retry(auto_cls: Any) -> nn.Module:
        cur_kwargs = dict(kwargs)
        for _ in range(3):
            try:
                return auto_cls.from_pretrained(teacher_name, **cur_kwargs)
            except (ValueError, NotImplementedError, ImportError, RuntimeError) as err:
                err_l = str(err).lower()
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if not cur_kwargs.get("trust_remote_code") and "trust_remote_code" in err_l:
                    print(
                        f"[kd] note: retrying {auto_cls.__name__} for {teacher_name!r} with trust_remote_code=True",
                        flush=True,
                    )
                    cur_kwargs["trust_remote_code"] = True
                    continue
                if "attn_implementation" in cur_kwargs and (
                    "attn_implementation" in err_l
                    or "sdpa" in err_l
                    or "flash_attention" in err_l
                    or "flash attention" in err_l
                ):
                    bad_impl = cur_kwargs.pop("attn_implementation")
                    print(
                        f"[kd] note: teacher {teacher_name!r} rejected attn_implementation={bad_impl!r} "
                        f"({err}); retrying with HF default attention",
                        flush=True,
                    )
                    continue
                raise
        return auto_cls.from_pretrained(teacher_name, **cur_kwargs)

    teacher: nn.Module
    if use_condgen and auto_img_text_cls is not None:
        try:
            teacher = _from_pretrained_with_retry(auto_img_text_cls)
        except (ValueError, KeyError) as err:
            print(
                f"[kd] note: AutoModelForImageTextToText failed for {teacher_name!r} ({err}); "
                f"falling back to AutoModelForCausalLM",
                flush=True,
            )
            teacher = _from_pretrained_with_retry(AutoModelForCausalLM)
    else:
        try:
            teacher = _from_pretrained_with_retry(AutoModelForCausalLM)
        except (ValueError, KeyError) as err:
            if auto_img_text_cls is not None and (
                "forconditionalgeneration" in str(err).lower()
                or "unrecognized configuration" in str(err).lower()
            ):
                teacher = _from_pretrained_with_retry(auto_img_text_cls)
            else:
                raise

    if teacher_dtype == "fp8" and (not is_native_fp8_repo) and device.type == "cuda":
        try:
            from torchao.quantization import float8_weight_only, quantize_

            quantize_(teacher, float8_weight_only())
        except Exception as err:
            print(
                f"[kd] warning: torchao fp8 quantization unavailable ({err}); keeping bf16 teacher",
                flush=True,
            )

    if "device_map" not in kwargs or kwargs["device_map"] is None:
        teacher.to(device)

    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher


def _module_device(mod: nn.Module, fallback: torch.device) -> torch.device:
    """Return the device holding `mod`'s parameters/buffers (safe for quantized/meta modules)."""
    w = getattr(mod, "weight", None)
    if isinstance(w, torch.Tensor) and w.device.type != "meta":
        return w.device
    for p in mod.parameters():
        if p.device.type != "meta":
            return p.device
    for b in mod.buffers():
        if b.device.type != "meta":
            return b.device
    return fallback


def _resolve_teacher_backbone_and_head(
    teacher: nn.Module,
) -> Optional[tuple[nn.Module, nn.Module]]:
    """Return `(backbone, lm_head)` when safe to bypass full `[B, T, V]` logit materialization.

    Supports both standard HF CausalLM (`model` + `lm_head` / `get_output_embeddings()`) and
    multimodal `*ForConditionalGeneration` (e.g. `Qwen4MoeForConditionalGeneration` where
    `teacher.model.language_model` is the text backbone), including quantized output heads
    (FP8 / int8 / torchao) that are `nn.Module`s rather than `nn.Linear`.
    Returns None when the model applies post-`lm_head` logit softcapping or scaling so the caller
    falls back cleanly to `teacher(input_ids=..., use_cache=False).logits`.
    """
    cfg = getattr(teacher, "config", None)
    text_cfg = getattr(cfg, "text_config", cfg) if cfg is not None else None
    for c in (cfg, text_cfg):
        if c is None:
            continue
        if getattr(c, "final_logit_softcapping", None) is not None:
            return None
        logit_scale = getattr(c, "logit_scale", None)
        if logit_scale is not None and float(logit_scale) != 1.0:
            return None

    lm_head: Any = None
    get_out_emb = getattr(teacher, "get_output_embeddings", None)
    if callable(get_out_emb):
        try:
            lm_head = get_out_emb()
        except Exception:
            lm_head = None
    if lm_head is None:
        lm_head = getattr(teacher, "lm_head", None)
    if not isinstance(lm_head, nn.Module):
        return None

    backbone: Any = getattr(teacher, "model", None)
    if isinstance(backbone, nn.Module):
        # Multimodal *ForConditionalGeneration models (e.g. Qwen4/Qwen3.5/Qwen2.5-VL)
        # wrap the text backbone at `teacher.model.language_model`.
        nested_lm = getattr(backbone, "language_model", None)
        if isinstance(nested_lm, nn.Module):
            backbone = nested_lm
    if not isinstance(backbone, nn.Module):
        lm_attr = getattr(teacher, "language_model", None)
        if isinstance(lm_attr, nn.Module):
            backbone = getattr(lm_attr, "model", lm_attr)
    if not isinstance(backbone, nn.Module):
        backbone = getattr(teacher, "transformer", None)
    if not isinstance(backbone, nn.Module):
        get_dec = getattr(teacher, "get_decoder", None)
        if callable(get_dec):
            try:
                backbone = get_dec()
            except Exception:
                backbone = None
    if not isinstance(backbone, nn.Module) or backbone is teacher:
        return None

    return backbone, lm_head


def _build_teacher_autocast_ctx(
    teacher: nn.Module,
    teacher_dtype: str,
    use_cuda: bool,
):
    """Build a teacher-specific autocast context decoupled from the student's AMP dtype."""
    if not use_cuda:
        return nullcontext
    td = str(teacher_dtype).lower()
    if td == "fp32":
        return nullcontext
    param_dtypes = {
        p.dtype for p in teacher.parameters() if p.dtype in (torch.bfloat16, torch.float16, torch.float32)
    }
    if td == "auto":
        if torch.bfloat16 in param_dtypes:
            return lambda: torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        if torch.float16 in param_dtypes:
            return lambda: torch.amp.autocast(device_type="cuda", dtype=torch.float16)
        return nullcontext
    if td in ("bf16", "fp8", "int8"):
        if torch.float16 in param_dtypes and torch.bfloat16 not in param_dtypes:
            return lambda: torch.amp.autocast(device_type="cuda", dtype=torch.float16)
        return lambda: torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext


def extract_teacher_topk(
    teacher: nn.Module,
    input_ids: torch.Tensor,
    top_k: int,
    chunk_size: int = 1024,
    autocast_ctx=nullcontext,
    return_logsumexp: bool = False,
    logsumexp_temperature: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run frozen teacher (text-only) and return (topk_indices, topk_logits) of shape (B, T, K).

    When teacher exposes a clean backbone + output head (standard HF CausalLM and multimodal
    *ForConditionalGeneration such as Qwen4MoeForConditionalGeneration), extracts final hidden
    states and projects `lm_head` in token chunks inside `torch.inference_mode()`, keeping
    transient logit memory O(chunk_size * V) instead of O(B * T * V) and avoiding any full
    [B, T, V] fp32 upcast.

    When `return_logsumexp=True`, also returns exact per-token `logsumexp` of shape (B, T)
    computed in fp32 per chunk without materializing full logits. `logsumexp_temperature`
    scales the logits before the reduction: the returned value is
    `logsumexp(z / logsumexp_temperature)`, i.e. the teacher logZ at that temperature,
    so online KD at training temperature T != 1.0 can pass it as `teacher_logZ` and keep
    the exact residual tail bucket (at the default 1.0 the computation is bitwise
    identical to the historical T=1 logsumexp).
    """
    if logsumexp_temperature <= 0.0:
        raise ValueError(f"logsumexp_temperature must be > 0, got {logsumexp_temperature}")
    B, T = input_ids.shape
    out_dev = input_ids.device
    if B == 0 or T == 0:
        empty_idx = torch.empty((B, T, 0), dtype=torch.long, device=out_dev)
        empty_vals = torch.empty((B, T, 0), dtype=torch.float32, device=out_dev)
        if return_logsumexp:
            return empty_idx, empty_vals, torch.empty((B, T), dtype=torch.float32, device=out_dev)
        return empty_idx, empty_vals

    resolved = _resolve_teacher_backbone_and_head(teacher)

    topk_idx: Optional[torch.Tensor] = None
    topk_vals: Optional[torch.Tensor] = None
    lse_out: Optional[torch.Tensor] = None

    with torch.inference_mode(), autocast_ctx():
        if resolved is not None:
            backbone, lm_head = resolved
            try:
                base_out = backbone(input_ids=input_ids, use_cache=False)
            except TypeError:
                base_out = backbone(input_ids=input_ids)
            hidden = getattr(base_out, "last_hidden_state", None)
            if (
                hidden is None
                and isinstance(base_out, (tuple, list))
                and len(base_out) > 0
                and isinstance(base_out[0], torch.Tensor)
            ):
                hidden = base_out[0]
            if hidden is not None and hidden.ndim == 3 and hidden.shape[0] == B and hidden.shape[1] == T:
                lm_dev = _module_device(lm_head, hidden.device)
                flat_h = hidden.reshape(-1, hidden.shape[-1])
                N = flat_h.shape[0]
                cs = max(1, chunk_size if chunk_size > 0 else N)
                for start in range(0, N, cs):
                    end = min(start + cs, N)
                    h_c = flat_h[start:end]
                    if h_c.device != lm_dev:
                        h_c = h_c.to(lm_dev, non_blocking=True)
                    logits_c = lm_head(h_c)
                    k_eff = min(top_k, logits_c.shape[-1])
                    vals_c, idx_c = torch.topk(logits_c, k=k_eff, dim=-1)
                    if topk_idx is None:
                        topk_idx = torch.empty((N, k_eff), dtype=idx_c.dtype, device=out_dev)
                        topk_vals = torch.empty((N, k_eff), dtype=torch.float32, device=out_dev)
                        if return_logsumexp:
                            lse_out = torch.empty((N,), dtype=torch.float32, device=out_dev)
                    assert topk_vals is not None
                    topk_idx[start:end] = idx_c.to(out_dev, non_blocking=True)
                    topk_vals[start:end] = vals_c.float().to(out_dev, non_blocking=True)
                    if return_logsumexp:
                        assert lse_out is not None
                        if abs(float(logsumexp_temperature) - 1.0) <= 1e-12:
                            lse_c = torch.logsumexp(logits_c.float(), dim=-1)
                        else:
                            lse_c = torch.logsumexp(
                                logits_c.float() * (1.0 / float(logsumexp_temperature)), dim=-1
                            )
                        lse_out[start:end] = lse_c.to(out_dev, non_blocking=True)
                assert topk_idx is not None and topk_vals is not None
                topk_idx = topk_idx.view(B, T, -1)
                topk_vals = topk_vals.view(B, T, -1)
                if lse_out is not None:
                    lse_out = lse_out.view(B, T)

        if topk_idx is None or topk_vals is None:
            try:
                out = teacher(input_ids=input_ids, use_cache=False)
            except TypeError:
                out = teacher(input_ids)
            logits = out.logits if hasattr(out, "logits") else out
            k_eff = min(top_k, logits.shape[-1])
            vals_raw, idx_raw = torch.topk(logits, k=k_eff, dim=-1)
            topk_idx = idx_raw.to(out_dev)
            topk_vals = vals_raw.float().to(out_dev)
            if return_logsumexp:
                if abs(float(logsumexp_temperature) - 1.0) <= 1e-12:
                    lse_out = torch.logsumexp(logits.float(), dim=-1).to(out_dev)
                else:
                    lse_out = torch.logsumexp(
                        logits.float() * (1.0 / float(logsumexp_temperature)), dim=-1
                    ).to(out_dev)

    # Convert tiny (B, T, K) inference tensors to regular tensors so downstream autograd/checkpoint
    # can safely save them for backward.
    topk_idx = topk_idx.clone()
    topk_vals = topk_vals.clone()
    if return_logsumexp:
        assert lse_out is not None
        return topk_idx, topk_vals, lse_out.clone()
    return topk_idx, topk_vals


_VLLM_PAD_LOGPROB = -1e4


def _normalize_vllm_completions_url(url: str) -> str:
    """Normalize a base or endpoint URL to `<scheme>://<host>[:port]/v1/completions`."""
    cleaned = str(url).strip().rstrip("/")
    if not cleaned:
        raise ValueError("vLLM URL must not be empty")
    if "://" not in cleaned:
        cleaned = f"http://{cleaned}"
    if cleaned.endswith("/v1/completions"):
        return cleaned
    if cleaned.endswith("/v1"):
        return f"{cleaned}/completions"
    return f"{cleaned}/v1/completions"


def _parse_vllm_token_id(key: Any, val: Any) -> int:
    """Extract an integer token ID from a vLLM prompt_logprobs / top_logprobs entry."""
    if isinstance(key, int) and not isinstance(key, bool):
        return int(key)
    if isinstance(key, str):
        if key.startswith("token_id:"):
            return int(key[9:])
        if key.isdigit():
            return int(key)
    if isinstance(val, dict):
        if "token_id" in val and val["token_id"] is not None:
            return int(val["token_id"])
        decoded = val.get("decoded_token")
        if isinstance(decoded, str) and decoded.startswith("token_id:"):
            return int(decoded[9:])
    raise ValueError(
        f"Cannot parse integer token ID from vLLM logprob entry (key={key!r}, val={val!r}). "
        f"Ensure the vLLM server honors return_tokens_as_token_ids=True."
    )


def _parse_vllm_logprob_dict(
    pos_entry: Any,
    top_k: int,
    vocab_size: Optional[int] = None,
    pad_logprob: float = _VLLM_PAD_LOGPROB,
) -> tuple[list[int], list[float]]:
    """Parse one position's vLLM logprob dict into sorted (ids, logprobs) of exact length `top_k`.

    Because vLLM's `prompt_logprobs=K` may return `K + 1` entries when the actual prompt token
    falls outside the top-K, entries are sorted descending by logprob and truncated to `top_k`.
    If fewer than `top_k` valid entries are present, remaining slots are padded with
    `(token_id=0, logprob=pad_logprob)` so `softmax(pad_logprob / T) == 0`.
    """
    best_by_id: dict[int, float] = {}
    if isinstance(pos_entry, dict):
        for key, val in pos_entry.items():
            if val is None:
                continue
            tok_id = _parse_vllm_token_id(key, val)
            if tok_id < 0 or (vocab_size is not None and tok_id >= vocab_size):
                raise ValueError(
                    f"vLLM returned token_id={tok_id} outside student vocab_size={vocab_size}; "
                    f"teacher and student tokenizers must match."
                )
            raw_lp = val.get("logprob") if isinstance(val, dict) else val
            if raw_lp is None:
                continue
            lp = float(raw_lp)
            if math.isnan(lp):
                continue
            if lp == float("-inf"):
                lp = pad_logprob
            elif not math.isfinite(lp):
                continue
            prev = best_by_id.get(tok_id)
            if prev is None or lp > prev:
                best_by_id[tok_id] = lp

    ranked = sorted(best_by_id.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
    ids = [tid for tid, _ in ranked]
    vals = [lp for _, lp in ranked]
    if len(ids) < top_k:
        pad_n = top_k - len(ids)
        ids.extend([0] * pad_n)
        vals.extend([float(pad_logprob)] * pad_n)
    return ids, vals


class VLLMTeacherClient:
    """High-throughput local vLLM `/v1/completions` client for online top-K logit KD.

    Alignment guarantee (zero off-by-one):
      For an input batch `x` of shape `(B, T)` and optional targets `y` of shape `(B, T)`,
      each prompt is sent as `[x_0, ..., x_{T-1}, tail_tok]` of length `T + 1`, where
      `tail_tok = y[b, T-1]` if valid else `0`.
      In vLLM's `/v1/completions` response:
        - `prompt_logprobs[0]` is `None` (no prefix before `x_0`).
        - `prompt_logprobs[t + 1]` is the next-token log-probability distribution predicting
          position `t + 1` given prefix `[x_0, ..., x_t]`, for every `t in 0..T-1`.
      Because causal attention at position `T - 1` depends only on `[x_0, ..., x_{T-1}]`,
      the top-K distribution at `prompt_logprobs[T]` is independent of `tail_tok`.

    Mathematical equivalence of logprobs vs raw logits under temperature `T`:
      Since `log p(v) = z_v - log Z` and `-log Z / T` is constant across tokens `v`,
      `log_softmax(logprobs / T) == log_softmax(logits / T)` and
      `softmax(logprobs / T) == softmax(logits / T)` identically. Passing vLLM's top-K
      logprobs directly as `topk_logits` into `chunked_topk_kd_loss` is therefore exact.
    """

    def __init__(
        self,
        url: str,
        model: str,
        timeout: float = 120.0,
        vocab_size: Optional[int] = None,
        max_retries: int = 3,
    ) -> None:
        self.endpoint_url = _normalize_vllm_completions_url(url)
        parsed = urllib.parse.urlparse(self.endpoint_url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(f"Invalid vLLM URL: {url!r}")
        self._scheme = parsed.scheme
        self._host = parsed.hostname
        self._port = parsed.port or (443 if parsed.scheme == "https" else 80)
        self._path = parsed.path + (f"?{parsed.query}" if parsed.query else "")
        self.model = str(model)
        self.timeout = float(timeout)
        self.vocab_size = int(vocab_size) if vocab_size is not None else None
        self.max_retries = max(1, int(max_retries))
        self._conn: Optional[http.client.HTTPConnection] = None

    def _get_conn(self) -> http.client.HTTPConnection:
        if self._conn is None:
            if self._scheme == "https":
                self._conn = http.client.HTTPSConnection(
                    self._host, self._port, timeout=self.timeout
                )
            else:
                self._conn = http.client.HTTPConnection(
                    self._host, self._port, timeout=self.timeout
                )
        return self._conn

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    def _post_json(self, payload: dict[str, Any]) -> dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "Connection": "keep-alive",
        }
        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                conn = self._get_conn()
                conn.request("POST", self._path, body=body, headers=headers)
                resp = conn.getresponse()
                raw = resp.read()
                if resp.status in (502, 503, 504) and attempt + 1 < self.max_retries:
                    self.close()
                    time.sleep(0.5 * (attempt + 1))
                    continue
                if resp.status != 200:
                    snippet = raw[:512].decode("utf-8", errors="replace")
                    raise RuntimeError(
                        f"vLLM teacher request failed with HTTP {resp.status} at "
                        f"{self.endpoint_url}: {snippet}"
                    )
                return json.loads(raw.decode("utf-8"))
            except (http.client.HTTPException, OSError) as err:
                last_err = err
                self.close()
                if attempt + 1 < self.max_retries:
                    time.sleep(0.25 * (attempt + 1))
                    continue
                raise RuntimeError(
                    f"vLLM teacher request to {self.endpoint_url} failed after "
                    f"{self.max_retries} attempts: {err}"
                ) from err
        raise RuntimeError(f"vLLM teacher request failed: {last_err}")

    def extract_topk(
        self,
        input_ids: torch.Tensor,
        top_k: int,
        targets: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Query vLLM `/v1/completions` and return `(topk_ids, topk_logprobs)` of shape `(B, T, K)`."""
        B, T = input_ids.shape
        out_dev = input_ids.device
        if B == 0 or T == 0:
            return (
                torch.empty((B, T, 0), dtype=torch.long, device=out_dev),
                torch.empty((B, T, 0), dtype=torch.float32, device=out_dev),
            )

        x_rows = input_ids.detach().to("cpu", dtype=torch.long).tolist()
        y_rows = (
            targets.detach().to("cpu", dtype=torch.long).tolist()
            if targets is not None
            else None
        )
        prompts: list[list[int]] = []
        for b in range(B):
            tail_tok = 0
            if y_rows is not None and len(y_rows[b]) == T:
                cand = int(y_rows[b][-1])
                if cand >= 0 and (self.vocab_size is None or cand < self.vocab_size):
                    tail_tok = cand
            prompts.append(x_rows[b] + [tail_tok])

        payload = {
            "model": self.model,
            "prompt": prompts,
            "max_tokens": 1,
            "temperature": 0.0,
            "prompt_logprobs": int(top_k),
            "return_tokens_as_token_ids": True,
        }
        data = self._post_json(payload)
        choices = data.get("choices")
        if not isinstance(choices, list) or len(choices) != B:
            raise RuntimeError(
                f"vLLM teacher returned {len(choices) if isinstance(choices, list) else type(choices).__name__} "
                f"choices for batch size {B}"
            )

        ordered_choices: list[Optional[dict[str, Any]]] = [None] * B
        for i, ch in enumerate(choices):
            idx = int(ch.get("index", i))
            if not (0 <= idx < B):
                raise RuntimeError(f"vLLM choice index {idx} out of range for batch size {B}")
            ordered_choices[idx] = ch

        idx_rows: list[list[list[int]]] = []
        val_rows: list[list[list[float]]] = []
        for b in range(B):
            ch = ordered_choices[b]
            assert ch is not None
            plp = ch.get("prompt_logprobs")
            used_prompt_logprobs = plp is not None
            if plp is None:
                lp_obj = ch.get("logprobs")
                plp = lp_obj.get("top_logprobs") if isinstance(lp_obj, dict) else None
            if not isinstance(plp, list):
                raise RuntimeError(
                    f"vLLM choice {b} missing prompt_logprobs / logprobs.top_logprobs"
                )

            if len(plp) >= T + 1:
                positions = plp[1 : T + 1]
            elif len(plp) == T and used_prompt_logprobs:
                lp_obj = ch.get("logprobs")
                gen_top = lp_obj.get("top_logprobs") if isinstance(lp_obj, dict) else None
                if isinstance(gen_top, list) and len(gen_top) >= 1:
                    positions = list(plp[1:T]) + [gen_top[0]]
                else:
                    raise RuntimeError(
                        f"vLLM choice {b} returned prompt_logprobs of length {len(plp)} "
                        f"for prompt length {T + 1} without fallback logprobs.top_logprobs[0]"
                    )
            else:
                raise RuntimeError(
                    f"vLLM choice {b} returned prompt_logprobs of length {len(plp)}, "
                    f"expected at least {T + 1}"
                )

            b_ids: list[list[int]] = []
            b_vals: list[list[float]] = []
            for pos_entry in positions:
                p_ids, p_vals = _parse_vllm_logprob_dict(
                    pos_entry, top_k=top_k, vocab_size=self.vocab_size
                )
                b_ids.append(p_ids)
                b_vals.append(p_vals)
            idx_rows.append(b_ids)
            val_rows.append(b_vals)

        topk_idx = torch.tensor(idx_rows, dtype=torch.long, device=out_dev)
        topk_vals = torch.tensor(val_rows, dtype=torch.float32, device=out_dev)
        return topk_idx, topk_vals


def _format_gkd_chatml_prompt(messages: list[dict[str, Any]]) -> tuple[str, Optional[str]]:
    """Format ChatML prompt messages up to the assistant generation turn.

    If the trailing message has role 'assistant', it is separated as an optional
    off-policy reference completion (appending `<|im_end|>`).
    """
    msgs = [m for m in messages if isinstance(m, dict) and m.get("role") and m.get("content") is not None]
    ref_comp: Optional[str] = None
    if msgs and str(msgs[-1]["role"]).strip().lower() == "assistant":
        ref_comp = f"{msgs[-1]['content']}<|im_end|>"
        msgs = msgs[:-1]
    parts = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs]
    parts.append("<|im_start|>assistant\n")
    return "".join(parts), ref_comp


def _encode_gkd_row_shared(
    row: dict[str, Any], tokenizer: Any
) -> tuple[list[int], Optional[list[int]], Optional[str]]:
    """Encode a GKD JSONL row with SFT-parity ChatML / shared encode helpers.

    Returns ``(prompt_ids, completion_ids_or_None, skip_reason_or_None)``.
    Messages rows use train_sft.format_chatml_with_mask + normalize_messages so
    prompt formatting matches SFT exactly; a trailing assistant turn becomes the
    optional off-policy completion (content + <|im_end|>). Raw MC / raw text
    replay rows are supported deterministically and unsupported rows are returned
    with an explicit skip reason instead of disappearing silently.
    """
    if isinstance(row.get("messages"), list) and row["messages"]:
        if tokenizer is None:
            raise ValueError(
                "GKDPromptStream requires a tokenizer for text/messages JSONL rows"
            )
        from train_sft import format_chatml_with_mask, normalize_messages
        from config import QWEN_IM_START_TOKEN_ID, QWEN_IM_END_TOKEN_ID

        msgs = normalize_messages({"messages": row["messages"]})
        if not msgs:
            return [], None, "empty_messages"
        try:
            im_start = int(
                tokenizer.convert_tokens_to_ids("<|im_start|>")
            )
        except Exception:
            im_start = QWEN_IM_START_TOKEN_ID
        if im_start < 0:
            im_start = QWEN_IM_START_TOKEN_ID
        try:
            im_end = int(tokenizer.convert_tokens_to_ids("<|im_end|>"))
        except Exception:
            im_end = QWEN_IM_END_TOKEN_ID
        if im_end < 0:
            im_end = QWEN_IM_END_TOKEN_ID
        newline_ids = tokenizer.encode("\n", add_special_tokens=False)
        header = [im_start] + tokenizer.encode("assistant\n", add_special_tokens=False)
        trailing_asst = str(msgs[-1].get("role", "")).strip().lower() == "assistant"
        if trailing_asst:
            prefix = msgs[:-1]
            if prefix:
                p_ids, _ = format_chatml_with_mask(
                    prefix,
                    tokenizer,
                    im_start_id=im_start,
                    im_end_id=im_end,
                    newline_ids=newline_ids,
                    assistant_only=True,
                )
            else:
                p_ids = []
            prompt_ids = list(p_ids) + header
            content = "" if msgs[-1].get("content") is None else str(msgs[-1]["content"])
            c_ids = [
                int(t)
                for t in tokenizer.encode(content, add_special_tokens=False)
                if int(t) != im_start and int(t) != im_end
            ]
            comp_ids = c_ids + [im_end]
            return prompt_ids, (comp_ids if comp_ids else None), None
        ids, _ = format_chatml_with_mask(
            msgs,
            tokenizer,
            im_start_id=im_start,
            im_end_id=im_end,
            newline_ids=newline_ids,
            assistant_only=True,
        )
        return list(ids) + header, None, None

    if "raw_prompt" in row or "raw_completion" in row:
        if tokenizer is None:
            raise ValueError(
                "GKDPromptStream requires a tokenizer for raw_prompt/raw_completion rows"
            )
        p_txt = row.get("raw_prompt", "")
        p_txt = "" if p_txt is None else str(p_txt)
        prompt_ids = list(tokenizer.encode(p_txt, add_special_tokens=False)) if p_txt else []
        c_txt = row.get("raw_completion")
        comp_ids = (
            list(tokenizer.encode(str(c_txt), add_special_tokens=False))
            if c_txt is not None and str(c_txt)
            else None
        )
        if not prompt_ids:
            return [], comp_ids, "empty_raw_prompt"
        return prompt_ids, (comp_ids if comp_ids else None), None

    p_txt = row.get("prompt") if row.get("prompt") is not None else row.get("text")
    if isinstance(p_txt, str) and p_txt:
        if tokenizer is None:
            raise ValueError(
                "GKDPromptStream requires a tokenizer for prompt/text JSONL rows"
            )
        prompt_ids = list(tokenizer.encode(p_txt, add_special_tokens=False))
        c_txt = row.get("completion")
        comp_ids = (
            list(tokenizer.encode(str(c_txt), add_special_tokens=False))
            if isinstance(c_txt, str) and c_txt
            else None
        )
        if not prompt_ids:
            return [], comp_ids, "empty_prompt_text"
        return prompt_ids, comp_ids, None
    return [], None, "unsupported_or_empty_row"


class GKDPromptStream:
    """Seeded cyclic prompt stream for on-policy Generalized Knowledge Distillation (GKD).

    Accepts a JSONL file whose rows contain either:
      - pre-tokenized `prompt_ids` / `input_ids` (and optional `completion_ids`),
      - ChatML `messages` list, or
      - raw `prompt` / `text` string.
    """

    def __init__(
        self,
        jsonl_path: str,
        tokenizer: Any = None,
        seed: int = 42,
        vocab_size: Optional[int] = None,
    ) -> None:
        self.jsonl_path = str(jsonl_path)
        self.seed = int(seed)
        self.vocab_size = int(vocab_size) if vocab_size is not None else None
        self._items: list[tuple[list[int], Optional[list[int]]]] = []
        self.skipped_rows = 0
        self.skipped_reasons: dict[str, int] = {}

        path = Path(self.jsonl_path)
        if not path.is_file():
            raise FileNotFoundError(f"GKD prompts JSONL not found: {self.jsonl_path}")

        with path.open("r", encoding="utf-8") as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if not line:
                    continue
                row = json.loads(line)
                prompt_ids: Optional[list[int]] = None
                comp_ids: Optional[list[int]] = None
                skip_reason: Optional[str] = None
                if "prompt_ids" in row or "input_ids" in row:
                    raw_ids = row.get("prompt_ids", row.get("input_ids"))
                    if isinstance(raw_ids, list) and len(raw_ids) > 0:
                        prompt_ids = [int(t) for t in raw_ids]
                    raw_comp = row.get("completion_ids")
                    if isinstance(raw_comp, list) and len(raw_comp) > 0:
                        comp_ids = [int(t) for t in raw_comp]
                else:
                    prompt_ids, comp_ids, skip_reason = _encode_gkd_row_shared(
                        row, tokenizer
                    )

                if not prompt_ids:
                    reason = skip_reason or "empty_prompt_ids"
                    self.skipped_rows += 1
                    self.skipped_reasons[reason] = (
                        self.skipped_reasons.get(reason, 0) + 1
                    )
                    continue
                if self.vocab_size is not None:
                    if any(t < 0 or t >= self.vocab_size for t in prompt_ids):
                        raise ValueError(
                            f"GKD prompt token ID out of range [0, {self.vocab_size})"
                        )
                    if comp_ids and any(t < 0 or t >= self.vocab_size for t in comp_ids):
                        raise ValueError(
                            f"GKD completion token ID out of range [0, {self.vocab_size})"
                        )
                self._items.append((prompt_ids, comp_ids))

        if self.skipped_rows:
            print(
                f"[kd-gkd] skipped {self.skipped_rows} prompt row(s): "
                f"{self.skipped_reasons}",
                flush=True,
            )
        if not self._items:
            raise ValueError(f"No valid prompts found in GKD JSONL: {self.jsonl_path}")

        self._epoch = 0
        self._pos = 0
        self._order: list[int] = []
        self._reshuffle()

    def _reshuffle(self) -> None:
        self._order = list(range(len(self._items)))
        rng = random.Random(self.seed + self._epoch)
        rng.shuffle(self._order)
        self._pos = 0

    def next_prompt_batch(self, batch_size: int) -> list[tuple[list[int], Optional[list[int]]]]:
        out: list[tuple[list[int], Optional[list[int]]]] = []
        for _ in range(int(batch_size)):
            if self._pos >= len(self._order):
                self._epoch += 1
                self._reshuffle()
            out.append(self._items[self._order[self._pos]])
            self._pos += 1
        return out

    def state_dict(self) -> dict[str, Any]:
        return {"epoch": self._epoch, "pos": self._pos}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self._epoch = int(state.get("epoch", 0))
        self._reshuffle()
        self._pos = min(max(0, int(state.get("pos", 0))), len(self._order))


def _sample_gkd_next_token(
    logits: torch.Tensor,
    temperature: float = 0.7,
    top_p: float = 0.95,
) -> torch.Tensor:
    """Sample (B, 1) next tokens from (B, V) logits with optional temperature and top-p."""
    if temperature <= 0.0:
        return logits.argmax(dim=-1, keepdim=True)
    scaled = logits.float() / float(temperature)
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
        probs = F.softmax(sorted_logits, dim=-1)
        cum_probs = probs.cumsum(dim=-1)
        remove = cum_probs > float(top_p)
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        filtered_probs = F.softmax(sorted_logits, dim=-1)
        sampled_pos = torch.multinomial(filtered_probs, num_samples=1)
        return sorted_idx.gather(-1, sampled_pos)
    probs = F.softmax(scaled, dim=-1)
    return torch.multinomial(probs, num_samples=1)


def generate_on_policy_gkd_batch(
    student: nn.Module,
    prompt_batch: list[tuple[list[int], Optional[list[int]]]],
    *,
    seq_len: int,
    max_new_tokens: int,
    temperature: float = 0.7,
    top_p: float = 0.95,
    num_loops: Optional[int] = None,
    device: torch.device,
    pad_token_id: int = 0,
    eos_token_ids: Optional[set[int]] = None,
    autocast_ctx=nullcontext,
    on_policy: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate on-policy student rollouts and pack into right-padded `(x, y, kl_mask)`.

    Rollout generation uses left-padded batched KV-cached decode on `student`, then
    re-packs `[prompt_i + completion_i]` right-padded for teacher scoring and student
    gradient passes so causal attention never leaks padding into any real token.
    `kl_mask` is True exclusively on completion target positions, and `y` is masked
    to `-100` on prompt and right-pad positions.
    """
    B = len(prompt_batch)
    if B == 0:
        raise ValueError("prompt_batch must be non-empty")
    seq_cap = max(2, int(seq_len))
    max_new = max(1, min(int(max_new_tokens), seq_cap - 1))
    max_prompt_cap = max(1, seq_cap - max_new)
    eos_set = set(eos_token_ids or ())

    prompts: list[list[int]] = []
    completions: list[list[int]] = []
    use_off_policy = (not on_policy) and all(
        c is not None and len(c) > 0 for _, c in prompt_batch
    )

    for p_ids, c_ids in prompt_batch:
        p_trim = list(p_ids[-max_prompt_cap:]) if len(p_ids) > max_prompt_cap else list(p_ids)
        prompts.append(p_trim)
        if use_off_policy:
            assert c_ids is not None
            # Cap off-policy completions at max_new_tokens (SFT/on-policy parity)
            # in addition to the sequence-length budget.
            avail = min(max_new, max(1, seq_cap - len(p_trim)))
            completions.append(list(c_ids[:avail]))

    if not use_off_policy:
        max_p = max(len(p) for p in prompts)
        gen_steps = max(1, min(max_new, seq_cap - max_p))
        padded_prompts = torch.full((B, max_p), int(pad_token_id), dtype=torch.long, device=device)
        attn_mask = torch.zeros((B, max_p), dtype=torch.bool, device=device)
        for b, p_ids in enumerate(prompts):
            lp = len(p_ids)
            padded_prompts[b, max_p - lp :] = torch.tensor(p_ids, dtype=torch.long, device=device)
            attn_mask[b, max_p - lp :] = True

        was_training = student.training
        student.eval()
        gen_cols: list[list[int]] = [[] for _ in range(B)]
        finished = [False] * B
        raw_student = unwrap_model(student)
        has_shortlist = getattr(raw_student, "head_shortlist", None) is not None
        _supports_normed_h = "final_normed_hidden" in getattr(
            ModelOutput, "__dataclass_fields__", {}
        )
        supports_final_h = (
            "return_final_hidden" in inspect.signature(student.forward).parameters
            and hasattr(raw_student, "_project_logits_from_emb")
            and ((not has_shortlist) or _supports_normed_h)
        )
        try:
            with torch.no_grad(), autocast_ctx():
                if supports_final_h:
                    # Prefill optimization: project only the final prompt token
                    # hidden state instead of materializing (B, max_p, vocab_size)
                    # logits (2.0-7.6 GiB at vocab=248320). Quad-RBF models must
                    # also project the quad hidden state (q_emb), and TieredQuadHead
                    # models must thread final_normed_hidden into head_shortlist.
                    out = student(
                        padded_prompts,
                        num_loops=num_loops,
                        return_logits=False,
                        return_final_hidden=True,
                        use_cache=True,
                        attention_mask=attn_mask,
                    )
                    cache = out.past_key_values
                    q_last = getattr(out, "final_quad_hidden", None)
                    n_last = getattr(out, "final_normed_hidden", None)
                    if has_shortlist and n_last is None:
                        raise RuntimeError(
                            "TieredQuadHead (head_shortlist) requires ModelOutput.final_normed_hidden"
                        )
                    next_logits = raw_student._project_logits_from_emb(
                        out.final_hidden[:, -1, :],
                        q_last[:, -1, :] if q_last is not None else None,
                        normed_h=n_last[:, -1, :] if n_last is not None else None,
                    )
                else:
                    out = student(
                        padded_prompts,
                        num_loops=num_loops,
                        return_logits=True,
                        use_cache=True,
                        attention_mask=attn_mask,
                    )
                    cache = out.past_key_values
                    assert out.logits is not None
                    next_logits = out.logits[:, -1, :]
                for step_i in range(gen_steps):
                    next_tok = _sample_gkd_next_token(
                        next_logits, temperature=temperature, top_p=top_p
                    )
                    tok_list = next_tok.squeeze(-1).tolist()
                    all_done = True
                    for b, tid in enumerate(tok_list):
                        if not finished[b]:
                            gen_cols[b].append(int(tid))
                            if int(tid) in eos_set:
                                finished[b] = True
                        if not finished[b]:
                            all_done = False
                    if all_done or step_i + 1 >= gen_steps:
                        break
                    attn_mask = torch.cat(
                        (attn_mask, torch.ones((B, 1), dtype=torch.bool, device=device)),
                        dim=1,
                    )
                    # Decode steps are T=1: [B, 1, V] logits are small, keep the
                    # simple return_logits path for the incremental forward.
                    out = student(
                        next_tok,
                        num_loops=num_loops,
                        return_logits=True,
                        past_key_values=cache,
                        use_cache=True,
                        attention_mask=attn_mask,
                    )
                    cache = out.past_key_values
                    assert out.logits is not None
                    next_logits = out.logits[:, -1, :]
        finally:
            if was_training:
                student.train()
        completions = gen_cols

    seqs = [p + c for p, c in zip(prompts, completions)]
    max_total = max(len(s) for s in seqs)
    T = max(1, max_total - 1)
    full_t = torch.full((B, T + 1), int(pad_token_id), dtype=torch.long, device=device)
    kl_mask = torch.zeros((B, T), dtype=torch.bool, device=device)
    for b, (p_ids, c_ids) in enumerate(zip(prompts, completions)):
        s = p_ids + c_ids
        full_t[b, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
        start = max(0, len(p_ids) - 1)
        end = min(T, len(p_ids) + len(c_ids) - 1)
        if end > start:
            kl_mask[b, start:end] = True

    x = full_t[:, :-1].contiguous()
    y = full_t[:, 1:].contiguous().masked_fill(~kl_mask, -100)
    return x, y, kl_mask


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 2 Online Logit KD trainer")
    p.add_argument("--student-ckpt", type=str, default="", help="Pretrained student checkpoint .pt")
    p.add_argument(
        "--variant",
        type=str,
        default="looped_engram_50m",
        choices=[
            "plain_50m",
            "looped_50m",
            "looped_engram_50m",
            "looped_engram_50m_v15",
            "looped_engram_100m_v2b",
            "looped_engram_100m_v2c",
            "looped_engram_50m_v4",
            "looped_engram_100m_v4",
            "looped_engram_50m_v5",
            "looped_engram_50m_v5_iso576",
            "looped_engram_50m_v5_maxcap_49k",
            "looped_engram_50m_v5_maxcap_32k",
            "looped_engram_100m_v5",
        ],
        help="Used only if --student-ckpt is empty",
    )
    p.add_argument("--teacher", type=str, default=DEFAULT_KD_TEACHER)
    p.add_argument(
        "--teacher-dtype",
        type=str,
        default="bf16",
        choices=["bf16", "auto", "fp8", "int8", "fp32"],
    )
    p.add_argument(
        "--teacher-vllm-url",
        type=str,
        default="",
        help="Optional local vLLM server URL (e.g. http://127.0.0.1:8000); skips loading HF teacher weights",
    )
    p.add_argument(
        "--teacher-vllm-model",
        type=str,
        default="",
        help="Model name sent to vLLM /v1/completions (defaults to --teacher)",
    )
    p.add_argument(
        "--teacher-vllm-timeout",
        type=float,
        default=120.0,
        help="HTTP timeout in seconds for vLLM teacher requests (default: 120)",
    )
    p.add_argument(
        "--teacher-logits-dir",
        type=str,
        default="",
        help="Directory of pre-extracted .zst offline teacher logit shards; skips loading any teacher model (0 GiB teacher VRAM)",
    )
    p.add_argument("--out-dir", type=str, default="runs/kd")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=16)
    p.add_argument("--max-tokens", type=int, default=2_000_000_000)
    p.add_argument("--max-steps", type=int, default=0)

    # KD hyperparameters
    p.add_argument("--top-k", type=int, default=64)
    p.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="KD softmax temperature (defaults to 1.0 for --teacher-logits-dir offline shards, else 2.0)",
    )
    p.add_argument("--alpha", type=float, default=0.7, help="Weight on KL loss; (1-alpha) on CE")
    p.add_argument(
        "--z-loss-weight",
        type=float,
        default=None,
        help="Logit z-loss coefficient on the UNSCALED (T=1) student logits: adds "
        "z_w * mean_over_valid(logsumexp(z)^2) to the KD total at full weight (not "
        "blended by alpha). Default: the model config's z_loss_weight (1e-4 for the "
        "v2+ presets, so Stage 2 keeps Stage 1's logit bound); set 0.0 to disable.",
    )
    p.add_argument(
        "--alpha-end",
        type=float,
        default=-1.0,
        help="Optional end alpha for linear annealing across training (<0 disables annealing)",
    )
    p.add_argument(
        "--tail-bucket",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include exact residual tail bucket instead of renormalizing top-K at T=1.0 (default: True)",
    )
    p.add_argument(
        "--kl-mode",
        type=str,
        default="forward",
        choices=["forward", "skew", "reverse", "jsd", "abkd"],
        help="KD divergence: 'forward' (standard KL), 'skew' (DistiLLM alpha-skew KL), "
        "'reverse' (D_KL(q || p)), 'jsd' (Jensen-Shannon divergence), or 'abkd' "
        "(alpha-beta KD, chunked fallback; see --abkd-alpha/--abkd-beta)",
    )
    p.add_argument(
        "--abkd-alpha",
        type=float,
        default=0.7,
        help="ABKD alpha > 0 for --kl-mode abkd (default: 0.7; arXiv:2505.04560)",
    )
    p.add_argument(
        "--abkd-beta",
        type=float,
        default=0.3,
        help="ABKD beta > 0 for --kl-mode abkd (default: 0.3; arXiv:2505.04560)",
    )
    p.add_argument(
        "--skew-alpha",
        type=float,
        default=0.1,
        help="Lambda in [0, 1) for DistiLLM --kl-mode skew: D_KL(p_T || lambda*p_T + "
        "(1-lambda)*p_S) with p_T = teacher (arXiv:2402.03898 sec 3.1, lambda = the paper's "
        "alpha; gradient scales by (1-lambda), so larger lambda weakens KD toward 0 at "
        "lambda -> 1). Paper-recommended default 0.1; ablate {0.05, 0.1, 0.2, 0.35}. "
        "Note: doc ranges like [0.5, 0.9] use the complementary student-weight convention "
        "and map to lambda in [0.1, 0.5] here.",
    )
    p.add_argument(
        "--kd-backend",
        type=str,
        default="auto",
        choices=["auto", "triton", "chunked"],
        help="Linear-TopK-KD backend ('auto' uses fused Triton kernel on CUDA)",
    )
    p.add_argument(
        "--kd-uniform-tail-bwd",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="[B6/K1] Opt-in uniform-tail KD backward: keeps the exact forward and "
        "skips the dense vocab dx+dw pass on the residual tail (-9.5%% KD FLOPs at R=4). "
        "Approximate gradient on non-uniform tails; gate on grad cosine > 0.99 and a "
        "200M-token A/B. Default False (exact backward).",
    )
    p.add_argument(
        "--final-exit-only",
        dest="final_exit_only",
        action="store_true",
        default=True,
        help="Apply teacher KD only to final loop exit R (default: True)",
    )
    p.add_argument(
        "--all-exits",
        dest="final_exit_only",
        action="store_false",
        help="Opt-in legacy multi-exit teacher KD across all loop exits",
    )
    p.add_argument(
        "--self-distill-weight",
        type=float,
        default=0.0,
        help="Weight on stop-grad self-distillation from exit R to intermediate exits r < R (default: 0.0)",
    )
    p.add_argument(
        "--self-distill-temp",
        type=float,
        default=1.0,
        help="Temperature for stop-grad self-distillation (default: 1.0)",
    )
    p.add_argument(
        "--self-distill-top-k",
        type=int,
        default=16,
        help="Top-K logits for chunked stop-grad self-distillation (default: 16)",
    )
    p.add_argument(
        "--margin-rank-weight",
        type=float,
        default=0.0,
        help="Weight on detached monotonic margin-rank loss relu(m - (s_R - stop_grad(s_r))) (default: 0.0)",
    )
    p.add_argument(
        "--margin-rank-margin",
        type=float,
        default=0.05,
        help="Margin m (nats) for monotonic margin-rank loss (default: 0.05)",
    )
    p.add_argument(
        "--engram-dropout",
        type=float,
        default=None,
        help="Override checkpoint engram_dropout (e.g. 0.05 for KD; omit to keep checkpoint config)",
    )
    p.add_argument(
        "--min-loops",
        type=int,
        default=0,
        help="Minimum loop count for variable-loop KD (0 = fixed model default_num_loops)",
    )
    p.add_argument(
        "--max-loops",
        type=int,
        default=0,
        help="Maximum loop count for variable-loop KD (0 = fixed model default_num_loops)",
    )
    p.add_argument("--ce-chunk-size", type=int, default=1024)
    p.add_argument(
        "--teacher-chunk-size",
        type=int,
        default=1024,
        help="Token chunk size for chunked teacher lm_head + top-K (0 = use --ce-chunk-size)",
    )
    p.add_argument(
        "--teacher-attn-impl",
        type=str,
        default="sdpa",
        choices=["sdpa", "flash_attention_2", "eager", "auto"],
        help="Attention backend passed to HF teacher from_pretrained (default: sdpa)",
    )

    # Optimization
    p.add_argument("--optimizer", type=str, default="muon", choices=["adamw", "muon"])
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--muon-lr", type=float, default=1e-3)
    p.add_argument("--muon-wd", type=float, default=0.03)
    p.add_argument("--muon-momentum", type=float, default=0.95)
    p.add_argument("--lr-schedule", type=str, default="cosine", choices=["wsd", "cosine"])
    p.add_argument(
        "--min-lr-ratio",
        type=float,
        default=0.05,
        help="Floor of the LR schedule multiplier in [0, 1] (0.0 lets cosine/WSD decay "
        "cleanly to a zero LR at the final step; CLI override preserved)",
    )
    p.add_argument(
        "--ema-decay",
        type=float,
        default=0.0,
        help="FP32 EMA shadow of student weights updated after each optimizer step "
        "(0.0 disables, e.g. 0.999 ~ 1000-step window). Saved in checkpoints as "
        "ema_state_dict and restored on --resume. Within one run/mix only; zero "
        "overhead when disabled.",
    )
    p.add_argument(
        "--ema-eval",
        action="store_true",
        help="Also evaluate the EMA shadow weights at eval points (requires --ema-decay "
        "> 0); logs val_loss_ema/val_ppl_ema alongside the raw-weight metrics.",
    )
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--engram-lr-mult", type=float, default=3.0)
    p.add_argument(
        "--engram-uni-lr-mult",
        type=float,
        default=None,
        help="Optional LR multiplier for engram_table.engram_uni.weight (P0-14). "
        "Default None resolves to 0.0 when --engram-lr-mult==0.0, "
        "min(1.0, engram_lr_mult) when 0 < engram_lr_mult < 1.0, else 1.0. "
        "engram_uni.weight is frozen ONLY when effective engram_uni_lr_mult == 0.0.",
    )
    p.add_argument(
        "--embed-lr-mult",
        type=float,
        default=1.0,
        help="LR multiplier for embedding params (tok_emb, emb_proj_in/out_quad) via "
        "build_optimizer's embed_no_decay group (stage-2/SFT parity: pass 0.15; "
        "default 1.0 preserves legacy KD/pretrain grouping)",
    )
    p.add_argument(
        "--engram-ple-lr-mult",
        type=float,
        default=1.0,
        help="LR multiplier for Engram v4 PLE gate sites via build_optimizer's engram_ple "
        "group (SFT parity: pass 0.1; default 1.0 preserves legacy grouping)",
    )
    p.add_argument(
        "--loop-ctrl-lr-mult",
        type=float,
        default=1.0,
        help="LR multiplier for loop-control parameters via build_optimizer's loop_ctrl group (default: 1.0)",
    )
    p.add_argument("--engram-wd", type=float, default=0.0)
    p.add_argument(
        "--engram-sparse-adamw",
        action="store_true",
        help="Use row-sparse AdamW for Engram embedding tables (when supported by build_optimizer)",
    )
    p.add_argument(
        "--engram-lazy-lion",
        action="store_true",
        help="Use zero-sync BF16 Row-Sparse Lazy Lion for engram_table.* (matching train.py)",
    )
    p.add_argument(
        "--engram-beta2",
        type=float,
        default=0.99,
        help="Lazy Lion beta2 for engram tables (default: 0.99, matching train.py)",
    )
    p.add_argument(
        "--muon-gs",
        action="store_true",
        default=False,
        help="Use MuonGS Gram-Schmidt radial projection (wd=0, matching train.py)",
    )
    p.add_argument(
        "--muon-pe6",
        action="store_true",
        default=False,
        help="Use 6-step Polar Express orthogonalization instead of NS5 in Muon",
    )
    p.add_argument(
        "--muon-hybrid-polar",
        action="store_true",
        default=False,
        help="Use HybridPolarGradM per-param Muon path when supported by build_optimizer",
    )
    p.add_argument(
        "--samuon-gamma",
        type=float,
        default=1.0,
        help="SAMuon-lite bulk spectral boost gamma (>1.0, e.g. 2.5, matching train.py)",
    )
    p.add_argument(
        "--kd-update-engram-ema",
        action="store_true",
        default=False,
        help="Opt-in: keep engram_ema_zero_mean running-EMA updates active during KD "
        "(default: frozen via set_ema_update_active(False); snapshots/restores EMA "
        "buffers on skipped steps when enabled).",
    )
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument(
        "--check-finite-grads",
        action="store_true",
        help="Compatibility flag (grad_norm finiteness is always checked on every optimizer step)",
    )
    p.add_argument("--warmup-frac", type=float, default=0.03)
    p.add_argument("--decay-frac", type=float, default=0.20)
    p.add_argument(
        "--lr-total-steps",
        type=int,
        default=0,
        help="Override the total_steps used for LR schedule computation only. "
        "When set, the actual training loop still runs for --max-steps/--max-tokens steps, "
        "but warmup/decay/LR are computed as if the total were --lr-total-steps. "
        "Use this for multi-wave training where each wave runs a subset of steps "
        "but the LR schedule must span the full run (e.g. 2-wave KD).",
    )

    # Precision & runtime
    p.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--no-compile", action="store_true")
    p.add_argument(
        "--compile-mode",
        type=str,
        default="default",
        choices=["default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"],
    )
    p.add_argument("--compile-optimizer", action="store_true")
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument(
        "--grad-checkpoint-mode",
        type=str,
        default="none",
        choices=["none", "powlu", "mlp", "every2", "loop", "tail_loop", "full"],
    )
    p.add_argument(
        "--ckpt-trigger-r",
        type=int,
        default=4,
        help="For --grad-checkpoint-mode tail_loop: activate tail-loop checkpointing only when num_loops > trigger_r (default: 4)",
    )
    p.add_argument(
        "--ckpt-from-loop",
        type=int,
        default=3,
        help="For --grad-checkpoint-mode tail_loop: first 0-based core loop index to checkpoint when triggered "
        "(default: 3; capped at <= 3 with fallback 2 when use_lc_moa=True per B-6)",
    )
    p.add_argument(
        "--ce-backend",
        type=str,
        default="auto",
        choices=["auto", "triton", "cce", "cce_torch_compile", "chunked", "liger"],
    )
    p.add_argument(
        "--sdpa-backend",
        type=str,
        default="auto",
        choices=["auto", "cudnn", "flash", "efficient", "math", "triton"],
        help="SDPA attention backend ('triton' maps to use_triton_attn with "
        "sdpa_backend='auto', matching train.py).",
    )
    p.add_argument(
        "--use-triton-attn",
        action="store_true",
        help="Opt-in triton_attn.py GQA-native fused attention (train.py parity).",
    )
    p.add_argument("--fp8", action="store_true", default=False)
    p.add_argument("--no-fp8", dest="fp8", action="store_false", help="Explicitly disable FP8 training (Wave 4 B-10 parity)")
    p.add_argument(
        "--fp8-recipe",
        type=str,
        default="auto",
        choices=["auto", "tensorwise", "rowwise"],
        help="FP8 recipe: 'auto' resolves via fp8_utils.recommend_fp8_recipe "
        "(rowwise for looped R>1 models, tensorwise otherwise).",
    )
    p.add_argument(
        "--fp8-backend",
        type=str,
        default="torchao",
        choices=["torchao", "native", "mxfp8"],
        help="FP8 linear backend when --fp8 is enabled (P0-2): torchao (default), "
        "native (cached-W fused Triton quant + refresh_fp8_weights post-step), "
        "mxfp8 (1x32 e8m0 via tl.dot_scaled).",
    )
    p.add_argument(
        "--fp8-dw-mode",
        type=str,
        default="bf16",
        choices=["bf16", "fp8_sr", "fp8_rne", "fp8"],
        help="dW mode for native/mxfp8 backends: bf16 (default, Stage A), fp8_sr "
        "(Stage B, stochastic rounding), fp8_rne (Stage B, round-to-nearest), "
        "or the legacy alias fp8 (resolved to fp8_sr).",
    )
    p.add_argument(
        "--fp8-ce",
        action="store_true",
        default=False,
        help="Enable FP8 tensor-core Triton CE path (row-scaled e4m3 tiles). "
        "WARNING: FP8 e4m3 backward grad quantization caused val_loss/gn sawtooth "
        "instability on RTX 5090 (#347). Default is OFF.",
    )
    p.add_argument(
        "--no-fp8-ce",
        action="store_true",
        help="Force-disable FP8 CE path even if the loaded checkpoint config has fp8_ce=True.",
    )
    p.add_argument(
        "--allow-fp8-ce-with-muon",
        action="store_true",
        default=False,
        help=(
            "Explicitly allow --fp8-ce on Muon runs. Default: fp8-ce is force-disabled "
            "on Muon runs because its FP8 e4m3 backward grad quantization caused the "
            "val_loss/grad-norm sawtooth instability on RTX 5090 (#347)."
        ),
    )
    p.add_argument(
        "--sync-checkpoints",
        action="store_true",
        default=False,
        help="Write periodic checkpoints inline on the training thread instead of using the background writer.",
    )
    p.add_argument(
        "--no-fused-ops",
        action="store_true",
        help="Disable custom fused Triton kernels (add+RMSNorm, QK-Norm+RoPE, SwiGLU)",
    )
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])

    # Data & checkpointing
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--data-path", type=str, default="")
    p.add_argument(
        "--sft-data",
        type=str,
        default="",
        help="Local SFT JSONL path for Stage 3 online logit KD (ChatML packed via PackedSFTStream)",
    )
    p.add_argument(
        "--sft-assistant-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Mask CE and KD KL loss to assistant tokens only when --sft-data is set (default: True)",
    )
    p.add_argument(
        "--on-policy-gkd",
        action="store_true",
        default=False,
        help="Enable on-policy GKD: generate student rollouts from --gkd-prompts (or --sft-data) "
        "and score completion tokens with the online teacher under --kl-mode",
    )
    p.add_argument(
        "--gkd-prompts",
        type=str,
        default="",
        help="Prompt JSONL path for --on-policy-gkd (falls back to --sft-data when omitted)",
    )
    p.add_argument(
        "--gkd-max-new-tokens",
        type=int,
        default=128,
        help="Maximum generated completion tokens per rollout in --on-policy-gkd mode (default: 128)",
    )
    p.add_argument(
        "--gkd-temperature",
        type=float,
        default=0.7,
        help="Student rollout sampling temperature in --on-policy-gkd mode (0.0 = greedy)",
    )
    p.add_argument(
        "--gkd-top-p",
        type=float,
        default=0.95,
        help="Student rollout nucleus top-p in --on-policy-gkd mode (default: 0.95)",
    )
    p.add_argument(
        "--gkd-on-policy-frac",
        type=float,
        default=1.0,
        help="Fraction of micro-batches using on-policy student rollouts in [0, 1] (default: 1.0)",
    )
    p.add_argument(
        "--gkd-alpha",
        type=float,
        default=None,
        help="Optional GKD-only override for --alpha when --on-policy-gkd is set.",
    )
    p.add_argument(
        "--gkd-top-k",
        type=int,
        default=None,
        help="Optional GKD-only override for --top-k when --on-policy-gkd is set.",
    )
    p.add_argument(
        "--gkd-teacher-model",
        type=str,
        default="",
        help="Optional GKD-only teacher model name (vLLM model override / HF --teacher).",
    )
    p.add_argument(
        "--gkd-student-loops",
        type=int,
        default=0,
        help="Loop count for student rollout generation in --on-policy-gkd mode (0 = current step loops)",
    )
    p.add_argument("--source-weights", type=str, default="")
    p.add_argument("--prefetch-batches", type=int, default=4)
    p.add_argument(
        "--pad-multiple",
        type=int,
        default=64,
        help="No-pack SFT dynamic padding: round each sequence up to a multiple of this "
        "many tokens (0 or 1 restores fixed-length padding; default 64)",
    )
    p.add_argument(
        "--bucket-window-mult",
        type=int,
        default=8,
        help="Length-bucketed SFT batching: buffer batch_size * this many conversations "
        "per megabatch and sort by length (<=1 disables grouping; default 8)",
    )
    p.add_argument(
        "--interleave-shards",
        type=int,
        default=None,
        help=(
            "K-way multi-shard interleaving for --teacher-logits-dir streaming: every batch "
            "mixes up to K active shards via a deterministic seeded RNG (default "
            f"{DEFAULT_INTERLEAVE_SHARDS} for new runs; 1 = legacy sequential per-shard). "
            "--resume auto-detects the checkpoint data_state format when this flag is not "
            "passed explicitly."
        ),
    )
    p.add_argument("--dataset", type=str, default="HuggingFaceFW/fineweb-edu")
    p.add_argument("--dataset-config", type=str, default="sample-10BT")
    p.add_argument("--val-batches", type=int, default=8)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument(
        "--keep-last-ckpts",
        type=int,
        default=3,
        help="Maximum number of ckpt_step_*.pt files to retain (<=0 keeps all)",
    )
    p.add_argument(
        "--keep-decay-ckpts",
        action="store_true",
        help="Preserve all ckpt_step_*.pt files saved during WSD decay phase for model souping",
    )
    p.add_argument("--resume", type=str, default="")
    p.add_argument("--backup-dir", type=str, default="")
    p.add_argument("--backup-url", type=str, default="")
    p.add_argument("--small-engram-for-test", action="store_true")
    args = p.parse_args(argv)
    args.interleave_shards_explicit = args.interleave_shards is not None
    if args.interleave_shards is None:
        args.interleave_shards = DEFAULT_INTERLEAVE_SHARDS
    elif int(args.interleave_shards) < 1:
        p.error(f"--interleave-shards must be >= 1, got {args.interleave_shards}")
    elif int(args.interleave_shards) > MAX_INTERLEAVE_SHARDS:
        warnings.warn(
            f"--interleave-shards {args.interleave_shards} exceeds the cap; "
            f"clamping to {MAX_INTERLEAVE_SHARDS}",
            UserWarning,
            stacklevel=2,
        )
        args.interleave_shards = MAX_INTERLEAVE_SHARDS
    if args.temperature is None:
        args.temperature = 1.0 if str(args.teacher_logits_dir or "").strip() else 2.0
    if str(getattr(args, "sft_data", "") or "").strip() and str(
        getattr(args, "teacher_logits_dir", "") or ""
    ).strip():
        p.error(
            "Cannot specify both --sft-data and --teacher-logits-dir; choose one "
            "data source (online SFT KD vs offline teacher logits)."
        )
    if bool(getattr(args, "on_policy_gkd", False)):
        if getattr(args, "gkd_alpha", None) is not None:
            ga = float(args.gkd_alpha)
            if not (0.0 <= ga <= 1.0):
                p.error(f"--gkd-alpha must be in [0, 1], got {ga}")
            args.alpha = ga
        if getattr(args, "gkd_top_k", None) is not None:
            gk = int(args.gkd_top_k)
            if gk <= 0:
                p.error(f"--gkd-top-k must be > 0, got {gk}")
            args.top_k = gk
        gtm = str(getattr(args, "gkd_teacher_model", "") or "").strip()
        if gtm:
            if not str(getattr(args, "teacher_vllm_url", "") or "").strip():
                args.teacher = gtm
            args.teacher_vllm_model = gtm
        # Section 4.6: default GKD budget 2-5M real completion tokens (not the
        # generic 2B token pretrain default). Explicit --max-tokens still wins.
        if int(args.max_tokens) == 2_000_000_000:
            args.max_tokens = 3_000_000
    return args


def _select_offline_shard_stream(
    args: Any,
    resume_payload: Optional[dict[str, Any]],
    num_shards: int,
) -> tuple[int, type, str]:
    """Choose `(interleave_k, stream class, note)` for `--teacher-logits-dir` streaming.

    `--interleave-shards` defaults to 4 for new runs; 1 selects the legacy sequential
    per-shard stream. On `--resume`, when the flag was not passed explicitly, the
    checkpoint's `data_state` format is auto-detected: legacy single-shard cursors keep
    the legacy stream (bit-exact wave-1 resume), interleaved cursors restore their
    saved K. An explicit flag is always honored (the stream classes handle
    legacy/interleaved state conversion, or fail loudly rather than misparsing).
    """
    k_raw = getattr(args, "interleave_shards", None)
    explicit = bool(getattr(args, "interleave_shards_explicit", False))
    k = int(k_raw) if k_raw is not None else DEFAULT_INTERLEAVE_SHARDS
    if k < 1:
        raise ValueError(f"--interleave-shards must be >= 1, got {k}")
    if k > MAX_INTERLEAVE_SHARDS:
        warnings.warn(
            f"--interleave-shards {k} exceeds the cap; clamping to {MAX_INTERLEAVE_SHARDS}",
            UserWarning,
            stacklevel=2,
        )
        k = MAX_INTERLEAVE_SHARDS
    data_state = resume_payload.get("data_state") if isinstance(resume_payload, dict) else None
    state_interleaved = isinstance(data_state, dict) and data_state.get("shard_stream") == "interleaved"
    note = ""
    if isinstance(data_state, dict) and not explicit:
        if state_interleaved:
            try:
                k = int(data_state.get("interleave_shards", k))
            except (TypeError, ValueError):
                k = DEFAULT_INTERLEAVE_SHARDS
            k = min(max(k, 1), MAX_INTERLEAVE_SHARDS)
            note = f"resume: interleaved data_state detected; restoring K={k}"
        else:
            k = 1
            note = (
                "resume: legacy single-shard data_state detected; keeping the sequential "
                "shard stream for bit-exact resume (pass --interleave-shards K>1 to enable mixing)"
            )
    if (state_interleaved and not (explicit and k == 1)) or (explicit and k > 1):
        # interleaved checkpoint (or explicit interleaved mode): use the interleaved
        # class, even with a single shard (pool_size degrades to 1). an explicit
        # K=1 deliberately falls through to the legacy class below, so loading an
        # interleaved state raises the contract ValueError instead of silently
        # running InterleavedLogitShardStream(K=1).
        return k, InterleavedLogitShardStream, note
    if k <= 1 or num_shards <= 1:
        return 1, OfflineLogitShardDataset, note
    return k, InterleavedLogitShardStream, note


@torch.no_grad()
def _extract_student_topk_logprobs(
    hidden_emb: torch.Tensor,
    weight: torch.Tensor,
    top_k: int,
    chunk_size: int = 1024,
    vocab_bias: Optional[torch.Tensor] = None,
    quad_emb: Optional[torch.Tensor] = None,
    c_det: Optional[torch.Tensor] = None,
    compute_dtype: str = "",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chunked stop-grad top-K full-vocab logprobs from final exit hidden states.

    When `quad_emb` + `c_det` are provided (Quad-RBF head active), the logits include
    the same Signed Hermite-2 term `c_det * <q, w2_v>` (w2 = w^2 - mean_dim0(w^2)) as
    `chunked_topk_kd_loss`, so self-distillation targets match the student's actual
    logits. Omitting the term here was a P0 correctness bug (max logit diff ~0.31).

    K3 (opt-in): `compute_dtype="bf16"` (or env KOPT_KD_TOPK_BF16=1) runs the chunked
    logit GEMM in BF16 on CUDA with an fp32 LSE/topk readout, halving the [chunk, V]
    logit HBM traffic vs the fp32 path (~195 GB/step at B=16 self-distill). Lossy vs
    fp32 (top-K ties can flip); the default "" resolves to fp32, which stays
    bit-exact with the manual full-vocab reference.
    """
    if not compute_dtype:
        compute_dtype = "bf16" if os.environ.get("KOPT_KD_TOPK_BF16", "0") == "1" else "fp32"
    use_bf16 = compute_dtype == "bf16" and bool(hidden_emb.is_cuda)
    orig_shape = hidden_emb.shape[:-1]
    x = hidden_emb.detach().reshape(-1, hidden_emb.shape[-1])
    w = weight.detach()
    b = vocab_bias.detach() if vocab_bias is not None else None
    use_quad = quad_emb is not None and c_det is not None
    if use_quad:
        q = quad_emb.detach().reshape(-1, quad_emb.shape[-1])
        if q.shape != x.shape:
            raise ValueError(
                f"quad_emb shape {tuple(q.shape)} != hidden_emb shape {tuple(x.shape)}"
            )
        c_f = c_det.detach().float().reshape(())
    else:
        q = None
        c_f = None
    N = x.shape[0]
    V = w.shape[0]
    k_eff = min(int(top_k), V)
    cs = max(1, int(chunk_size) if chunk_size > 0 else max(1, N))

    out_idx = torch.empty((N, k_eff), dtype=torch.long, device=x.device)
    out_lp = torch.empty((N, k_eff), dtype=torch.float32, device=x.device)
    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        if use_bf16:
            # K3: BF16 chunked GEMM + fp32 LSE/topk readout (opt-in, lossy).
            w_c = w.to(torch.bfloat16)
            b_c = b.to(torch.bfloat16) if b is not None else None
            w2_c = quad_rbf_weight_h2(w, torch.bfloat16) if use_quad else None
            for start in range(0, N, cs):
                end = min(start + cs, N)
                logits_c = F.linear(x[start:end].to(torch.bfloat16), w_c, b_c).float()
                if use_quad:
                    logits_c = logits_c + c_f * (q[start:end].to(torch.bfloat16) @ w2_c.t()).float()
                lse_c = torch.logsumexp(logits_c, dim=-1, keepdim=True)
                vals_c, idx_c = torch.topk(logits_c, k=k_eff, dim=-1)
                out_idx[start:end] = idx_c
                out_lp[start:end] = vals_c - lse_c
        else:
            w_f = w.float()
            b_f = b.float() if b is not None else None
            w2_f = quad_rbf_weight_h2(w, torch.float32) if use_quad else None
            for start in range(0, N, cs):
                end = min(start + cs, N)
                logits_c = F.linear(x[start:end].float(), w_f, b_f)
                if use_quad:
                    logits_c = logits_c + c_f * (q[start:end].float() @ w2_f.t())
                lse_c = torch.logsumexp(logits_c, dim=-1, keepdim=True)
                vals_c, idx_c = torch.topk(logits_c, k=k_eff, dim=-1)
                out_idx[start:end] = idx_c
                out_lp[start:end] = vals_c - lse_c
    return out_idx.view(*orig_shape, k_eff), out_lp.view(*orig_shape, k_eff)


def _expand_compact_stride2(
    topk_ids: torch.Tensor,
    topk_logprobs: torch.Tensor,
    topk_logz: Optional[torch.Tensor],
    seq_len: int,
) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Expand compact stride-2 shard tensors to the full-T layout on-device.

    Compact stride-2 shards store logits only at even positions 0, 2, 4, ... with
    shape (B, ceil(T/2), K). Scattering them into zero-initialized (B, T, K) buffers
    at even positions reproduces exactly what a non-compact stride-2 shard yields
    (odd slots stay zero and kl_mask is already False there), so the KD loss needs no
    compact-specific code path. Runs on-device right after the halved H2D copy.
    """
    B, n_steps, K = topk_ids.shape
    T = int(seq_len)
    ids_full = torch.zeros((B, T, K), dtype=topk_ids.dtype, device=topk_ids.device)
    lp_full = torch.zeros((B, T, K), dtype=topk_logprobs.dtype, device=topk_logprobs.device)
    ids_full[:, 0 : 2 * n_steps : 2] = topk_ids
    lp_full[:, 0 : 2 * n_steps : 2] = topk_logprobs
    logz_full: Optional[torch.Tensor] = None
    if topk_logz is not None:
        logz_full = torch.zeros((B, T), dtype=topk_logz.dtype, device=topk_logz.device)
        logz_full[:, 0 : 2 * n_steps : 2] = topk_logz
    return ids_full, lp_full, logz_full


def _compute_step_alpha(alpha_start: float, alpha_end: float, step: int, total_steps: int) -> float:
    """Linearly anneal KD alpha from alpha_start (step 1) to alpha_end (total_steps) when alpha_end >= 0."""
    if alpha_end < 0.0:
        return float(alpha_start)
    if total_steps <= 1:
        return float(alpha_end)
    frac = min(1.0, max(0.0, float(step - 1) / float(total_steps - 1)))
    return float(alpha_start) + frac * (float(alpha_end) - float(alpha_start))


def _clean_nonfinite_grads_(model: nn.Module, skip_mask: torch.Tensor) -> None:
    """P0-9: device-side NaN/Inf grad cleaning for legacy (non-found_inf) optimizers.

    masked_fill_ overwrites (unlike mul by 0, which leaves NaN*0=NaN). Zero host
    syncs: the mask stays on device. Only used on the legacy fallback branch;
    found_inf-aware optimizers are the single cleaning point instead.
    """
    for p in model.parameters():
        if p.grad is None:
            continue
        if p.grad.is_sparse:
            p.grad = p.grad.coalesce()
            p.grad.values().masked_fill_(skip_mask, 0.0)
        else:
            p.grad.masked_fill_(skip_mask, 0.0)


def _resolve_fp8_ce(cfg: Any, args: Any) -> None:
    """Resolve the fp8_ce flag for KD/SFT/GRPO training scripts.

    Unlike train.py (which defaults to inheriting fp8_ce from checkpoint metadata),
    KD/SFT/GRPO default to fp8_ce=False because FP8 e4m3 backward grad quantization
    caused val_loss/gn sawtooth instability on RTX 5090 (#347). The flag must be
    explicitly opted into via --fp8-ce. --no-fp8-ce force-disables it even when
    the loaded checkpoint config has fp8_ce=True.

    P1-4 (r2): delegates to the centralized `optim.resolve_fp8_ce_flag` so KD
    applies the same muon guard, backend/eligibility check and quad-RBF
    effectiveness requirement as pretrain/SFT/GRPO, and checkpoint metadata
    only records fp8_ce when a loss actually consumes it.
    """
    resolve_fp8_ce_flag(
        cfg,
        args,
        stage="kd",
        inherit_checkpoint=False,
        quad_rbf_effective=bool(getattr(cfg, "use_quad_rbf_head", False)),
    )


def _resolve_logz_temperature(
    temperature: float,
    shard_logz_temp: Optional[float],
    has_logz: bool,
) -> tuple[float, bool, Optional[str]]:
    """Resolve (effective_temperature, use_logz, warning_message) for offline shards.

    A shard logZ stored at T_s is only exact at T_s (relative-logz trick:
    `lp_k / T - logZ_T == log p_T(k)`); using it at a different training temperature
    breaks normalization (sum_v exp(lp_v/T - logZ_Ts) != 1), and disabling logZ at
    T != 1 would silently fall back to biased top-K renormalization (the b1 bias).
    Therefore:
      - logz_temperature mismatch -> clamp the training temperature to the shard
        logz_temperature and KEEP using logZ (exact tail-bucket KD at that T);
      - logZ present but logz_temperature unrecorded -> cannot validate: disable
        logZ and clamp T -> 1.0 (top-k logprobs are exact at T=1.0);
      - matching temperature (or T == 1.0, where logZ is not needed) -> unchanged.
    The has_logz=False case is handled by the caller's separate clamp to T=1.0.
    """
    temperature = float(temperature)
    if not has_logz or abs(temperature - 1.0) <= 1e-12:
        return temperature, bool(has_logz), None
    # Gate P2-7: validate the recorded logz temperature; invalid values (NaN,
    # inf, <= 0, non-numeric) are treated as unrecorded instead of being used.
    raw_temp = shard_logz_temp
    if raw_temp is not None:
        try:
            shard_logz_temp = float(raw_temp)
        except (TypeError, ValueError):
            shard_logz_temp = None
        if shard_logz_temp is not None and (
            not math.isfinite(shard_logz_temp) or shard_logz_temp <= 0.0
        ):
            shard_logz_temp = None
    if shard_logz_temp is None:
        if raw_temp is not None:
            return 1.0, False, (
                f"offline shards have an invalid logz_temperature={raw_temp!r} (must be "
                f"finite and > 0); cannot validate it against --temperature {temperature}. "
                f"Disabling teacher_logZ and clamping --temperature -> 1.0 (top-k "
                f"logprobs are exact at T=1.0). Re-extract with --store-logz "
                f"--logz-temperature <T> for exact T!=1.0 KD."
            )
        return 1.0, False, (
            f"offline shards have logZ but no recorded logz_temperature; cannot validate "
            f"it against --temperature {temperature}. Disabling teacher_logZ and clamping "
            f"--temperature -> 1.0 (top-k logprobs are exact at T=1.0). Re-extract with "
            f"--store-logz --logz-temperature <T> for exact T!=1.0 KD."
        )
    if abs(float(shard_logz_temp) - temperature) > 1e-4:
        return float(shard_logz_temp), True, (
            f"offline shard logz_temperature={shard_logz_temp} != --temperature "
            f"{temperature}; clamping --temperature -> {shard_logz_temp} to keep "
            f"teacher_logZ exact (a shard logZ is only exact at its stored temperature; "
            f"no top-K renorm). Re-extract with --logz-temperature {temperature} if you "
            f"need a different T."
        )
    return temperature, True, None


def _resolve_engram_uni_lr_mult(
    engram_lr_mult: float,
    engram_uni_lr_mult: Optional[float],
) -> float:
    """Resolve effective LR multiplier for `engram_table.engram_uni.weight` (P0-14)."""
    if engram_uni_lr_mult is not None:
        val = float(engram_uni_lr_mult)
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(
                f"engram_uni_lr_mult must be finite and >= 0, got {engram_uni_lr_mult!r}"
            )
        return val
    mult = float(engram_lr_mult)
    if mult == 0.0:
        return 0.0
    if 0.0 < mult < 1.0:
        return min(1.0, mult)
    return 1.0


def _validate_resume_optimizer_state(
    resume_payload: dict[str, Any],
    resume_path: Any,
) -> None:
    """Fail closed when `--resume` targets a weights-only or cold-optimizer checkpoint (P0-13)."""
    opt_state = resume_payload.get("optimizer_state_dict")
    if bool(resume_payload.get("weights_only_checkpoint")) or not isinstance(
        opt_state, dict
    ):
        raise ValueError(
            f"Cannot --resume from weights-only checkpoint {resume_path}: "
            "weights_only_checkpoint=True or optimizer_state_dict is missing/non-dict. "
            "Use --student-ckpt to warm-start weights from a weights-only checkpoint."
        )
    param_groups = opt_state.get("param_groups")
    opt_inner_state = opt_state.get("state")
    if (
        not isinstance(param_groups, list)
        or len(param_groups) == 0
        or not isinstance(opt_inner_state, dict)
        or not any(isinstance(g, dict) and g.get("params") for g in param_groups)
    ):
        raise ValueError(
            f"Cannot --resume from checkpoint {resume_path}: "
            "optimizer_state_dict is empty or missing valid param_groups/state "
            "(refusing to silently resume with a cold optimizer). "
            "Use --student-ckpt to warm-start weights instead."
        )


def _configure_grad_checkpointing(
    student: nn.Module,
    cfg: Any,
    ckpt_mode: str,
    *,
    ckpt_trigger_r: int = 4,
    ckpt_from_loop: int = 3,
) -> dict[str, Any]:
    """Configure student activation checkpointing with Wave 4 `tail_loop` + B-6 LC-MoA guard (P0-05).

    Safely inspects `student.set_grad_checkpointing` signature and `VALID_CKPT_MODES`
    so `tail_loop` works cleanly on base `69565ad` (falling back to `loop`/`full`
    before Wave 4 `WT-4A` merges) AND forwards `(trigger_r, from_loop)` once present.
    Enforces B-6 LC-MoA guard: `from_loop <= 3`, falling back to `2` when `use_lc_moa=True`.
    """
    mode = str(ckpt_mode).lower()
    trigger_r = max(1, int(ckpt_trigger_r))
    from_loop = max(0, int(ckpt_from_loop))
    use_lc_moa = bool(getattr(cfg, "use_lc_moa", False))
    lc_moa_guarded = False

    if mode == "tail_loop" and use_lc_moa and from_loop > 3:
        warnings.warn(
            f"[kd-ckpt] B-6 LC-MoA guard: --ckpt-from-loop {from_loop} > 3 is unsafe with "
            "use_lc_moa=True (OOM risk on R=8); falling back to from_loop=2.",
            UserWarning,
            stacklevel=2,
        )
        print(
            f"[kd-ckpt] B-6 LC-MoA guard: clamping from_loop {from_loop} -> 2 (use_lc_moa=True)",
            flush=True,
        )
        from_loop = 2
        lc_moa_guarded = True

    raw = unwrap_model(student)
    valid_modes = tuple(getattr(raw, "VALID_CKPT_MODES", ()))
    try:
        sig_params = inspect.signature(student.set_grad_checkpointing).parameters
    except (TypeError, ValueError):
        sig_params = {}

    eff_mode = mode
    ckpt_kwargs: dict[str, Any] = {}
    if mode == "tail_loop":
        if valid_modes and "tail_loop" not in valid_modes:
            eff_mode = "loop" if ("loop" in valid_modes and bool(getattr(cfg, "is_looped", False))) else "full"
            warnings.warn(
                f"[kd-ckpt] model.VALID_CKPT_MODES={valid_modes} does not yet include 'tail_loop'; "
                f"falling back to {eff_mode!r} safely.",
                UserWarning,
                stacklevel=2,
            )
            print(
                f"[kd-ckpt] note: model lacks native 'tail_loop' mode; falling back to {eff_mode!r}",
                flush=True,
            )
        else:
            if "trigger_r" in sig_params:
                ckpt_kwargs["trigger_r"] = trigger_r
            if "from_loop" in sig_params:
                ckpt_kwargs["from_loop"] = from_loop
    elif mode == "powlu":
        if valid_modes and "powlu" not in valid_modes:
            eff_mode = "mlp" if "mlp" in valid_modes else "none"
            print(
                f"[kd-ckpt] note: model lacks native 'powlu' mode; falling back to {eff_mode!r}",
                flush=True,
            )

    student.set_grad_checkpointing(eff_mode, **ckpt_kwargs)
    return {
        "requested_mode": mode,
        "effective_mode": eff_mode,
        "trigger_r": trigger_r,
        "from_loop": from_loop,
        "lc_moa_guarded": lc_moa_guarded,
        "forwarded_kwargs": ckpt_kwargs,
    }


def _warm_start_extended_loop_slots(
    student: nn.Module,
    cfg: Any,
    loop_max: int,
) -> bool:
    """Warm-start newly unlocked loop slots from the last trained slot (P1-08).

    Must run AFTER deferred `--fp8` `load_state_dict` so loaded weights are not
    overwritten on top of the extended slots. Returns True iff slots were copied.
    """
    if not bool(getattr(cfg, "is_looped", False)):
        return False
    prev_max_trained = (
        cfg.max_trained_loops if cfg.max_trained_loops > 0 else cfg.default_num_loops
    )
    if loop_max <= prev_max_trained:
        return False
    raw = unwrap_model(student)
    loop_step_emb = getattr(raw, "loop_step_emb", None)
    loop_attn_scales = getattr(raw, "loop_attn_scales", None)
    loop_ffn_scales = getattr(raw, "loop_ffn_scales", None)
    v_res_lambdas = getattr(raw, "v_res_lambdas", None)
    engram_core_gate = getattr(raw, "engram_core_gate", None)
    loop_gate_bias = (
        getattr(engram_core_gate, "loop_gate_bias", None)
        if engram_core_gate is not None
        else None
    )
    loop_gate_temp = (
        getattr(engram_core_gate, "loop_gate_temp", None)
        if engram_core_gate is not None
        else None
    )
    copied = False
    if prev_max_trained >= 1:
        with torch.no_grad():
            src_slot = prev_max_trained - 1
            if (
                loop_step_emb is not None
                and loop_attn_scales is not None
                and loop_ffn_scales is not None
            ):
                cap = min(loop_max, loop_step_emb.weight.shape[0])
                if src_slot < cap:
                    for dst_slot in range(prev_max_trained, cap):
                        loop_step_emb.weight[dst_slot].copy_(loop_step_emb.weight[src_slot])
                        loop_attn_scales[dst_slot].copy_(loop_attn_scales[src_slot])
                        loop_ffn_scales[dst_slot].copy_(loop_ffn_scales[src_slot])
                    copied = True
            if v_res_lambdas is not None:
                cap_v = min(loop_max, v_res_lambdas.shape[0])
                if src_slot < cap_v:
                    for dst_slot in range(prev_max_trained, cap_v):
                        v_res_lambdas[dst_slot].copy_(v_res_lambdas[src_slot])
                    copied = True
            if loop_gate_bias is not None:
                cap_b = min(loop_max, loop_gate_bias.shape[0])
                if src_slot < cap_b:
                    for dst_slot in range(prev_max_trained, cap_b):
                        loop_gate_bias[dst_slot].copy_(loop_gate_bias[src_slot])
                    copied = True
            if loop_gate_temp is not None:
                cap_t = min(loop_max, loop_gate_temp.shape[0])
                if src_slot < cap_t:
                    for dst_slot in range(prev_max_trained, cap_t):
                        loop_gate_temp[dst_slot].copy_(loop_gate_temp[src_slot])
                    copied = True
    eff_max_trained = min(loop_max, int(cfg.max_loops))
    cfg.max_trained_loops = eff_max_trained
    raw.cfg.max_trained_loops = eff_max_trained
    return copied


def _snapshot_engram_ema_buffers(
    model: nn.Module,
) -> Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Snapshot the 3 FP32 Engram EMA buffers (516 B) before a step (P1-04 / B-3)."""
    tbl = getattr(unwrap_model(model), "engram_table", None)
    if tbl is None or not bool(getattr(tbl, "ema_zero_mean", False)):
        return None
    if not all(hasattr(tbl, k) for k in ("ema_mean_uni", "ema_mean_hash", "ema_steps")):
        return None
    return (
        tbl.ema_mean_uni.detach().clone(),
        tbl.ema_mean_hash.detach().clone(),
        tbl.ema_steps.detach().clone(),
    )


def _restore_engram_ema_buffers(
    model: nn.Module,
    snap: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    *,
    skip_mask: Optional[torch.Tensor] = None,
) -> None:
    """Restore snapshotted Engram EMA buffers unconditionally or device-side on `skip_mask`."""
    if snap is None:
        return
    tbl = getattr(unwrap_model(model), "engram_table", None)
    if tbl is None:
        return
    s_uni, s_hash, s_steps = snap
    with torch.no_grad():
        if skip_mask is None:
            tbl.ema_mean_uni.copy_(s_uni)
            tbl.ema_mean_hash.copy_(s_hash)
            tbl.ema_steps.copy_(s_steps)
        else:
            m = skip_mask.to(device=tbl.ema_steps.device, dtype=torch.bool)
            tbl.ema_mean_uni.copy_(torch.where(m, s_uni, tbl.ema_mean_uni))
            tbl.ema_mean_hash.copy_(torch.where(m, s_hash, tbl.ema_mean_hash))
            tbl.ema_steps.copy_(torch.where(m, s_steps, tbl.ema_steps))


def train_kd(
    args: argparse.Namespace,
    teacher_model: Optional[nn.Module] = None,
    student_overrides: Optional[dict[str, Any]] = None,
    tokenizer=None,
) -> dict[str, Any]:
    """Run Stage 2 online/offline logit KD training loop."""
    if getattr(args, "no_fp8", False):
        args.fp8 = False
    if args.temperature is None:
        args.temperature = 1.0 if str(getattr(args, "teacher_logits_dir", "") or "").strip() else 2.0
    if args.temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {args.temperature}")
    if not (0.0 <= args.alpha <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {args.alpha}")
    alpha_end = float(getattr(args, "alpha_end", -1.0))
    if alpha_end >= 0.0 and not (0.0 <= alpha_end <= 1.0):
        raise ValueError(f"alpha_end must be in [0, 1] (or <0 to disable), got {alpha_end}")
    kl_mode = str(getattr(args, "kl_mode", "forward"))
    if kl_mode not in ("forward", "skew", "reverse", "jsd", "abkd"):
        raise ValueError(
            f"kl_mode must be 'forward', 'skew', 'reverse', 'jsd', or 'abkd', got {kl_mode!r}"
        )
    abkd_alpha = float(getattr(args, "abkd_alpha", 0.7))
    abkd_beta = float(getattr(args, "abkd_beta", 0.3))
    if kl_mode == "abkd" and (abkd_alpha <= 0.0 or abkd_beta <= 0.0):
        raise ValueError(
            f"--kl-mode abkd requires --abkd-alpha > 0 and --abkd-beta > 0, "
            f"got ({abkd_alpha}, {abkd_beta})"
        )
    skew_alpha = float(getattr(args, "skew_alpha", 0.1))
    if not (0.0 <= skew_alpha < 1.0):
        raise ValueError(f"skew_alpha must be in [0, 1), got {skew_alpha}")
    use_tail_bucket = bool(getattr(args, "tail_bucket", True))
    kd_backend = str(getattr(args, "kd_backend", "auto"))
    self_distill_weight = float(getattr(args, "self_distill_weight", 0.0))
    self_distill_temp = float(getattr(args, "self_distill_temp", 1.0))
    self_distill_top_k = int(getattr(args, "self_distill_top_k", 16))
    margin_rank_weight = float(getattr(args, "margin_rank_weight", 0.0))
    margin_rank_margin = float(getattr(args, "margin_rank_margin", 0.05))
    engram_dropout_override = getattr(args, "engram_dropout", None)
    if self_distill_weight < 0.0 or margin_rank_weight < 0.0:
        raise ValueError("self_distill_weight and margin_rank_weight must be >= 0")
    z_loss_weight_arg = getattr(args, "z_loss_weight", None)
    if z_loss_weight_arg is not None:
        _zw_cli = float(z_loss_weight_arg)
        if not math.isfinite(_zw_cli) or _zw_cli < 0.0:
            raise ValueError(
                f"z_loss_weight must be finite and >= 0, got {z_loss_weight_arg}"
            )
    if self_distill_temp <= 0.0:
        raise ValueError(f"self_distill_temp must be > 0, got {self_distill_temp}")
    if engram_dropout_override is not None and not (0.0 <= float(engram_dropout_override) < 1.0):
        raise ValueError(f"engram_dropout must be in [0, 1), got {engram_dropout_override}")
    if args.top_k <= 0:
        raise ValueError(f"top_k must be > 0, got {args.top_k}")
    if args.seq_len <= 0 or args.batch_size <= 0 or args.grad_accum <= 0:
        raise ValueError("seq_len, batch_size, and grad_accum must be > 0")
    if str(getattr(args, "sft_data", "") or "").strip() and str(
        getattr(args, "teacher_logits_dir", "") or ""
    ).strip():
        raise ValueError(
            "Cannot specify both --sft-data and --teacher-logits-dir simultaneously; "
            "online SFT KD and offline teacher-logit shards are mutually exclusive."
        )
    if args.warmup_frac < 0.0 or args.decay_frac < 0.0 or (args.warmup_frac + args.decay_frac) > 1.0 + 1e-9:
        raise ValueError(
            f"Invalid LR fractions: warmup_frac={args.warmup_frac}, decay_frac={args.decay_frac}"
        )
    if not (0.0 <= float(args.min_lr_ratio) <= 1.0):
        # 0.0 is allowed so cosine/WSD schedules can decay cleanly to a zero LR at the
        # final step (CLI override preserved); matches train.py's validation.
        raise ValueError(f"min_lr_ratio must be in [0, 1], got {args.min_lr_ratio}")
    if not (0.0 <= float(getattr(args, "ema_decay", 0.0)) < 1.0):
        raise ValueError(f"ema_decay must be in [0, 1), got {args.ema_decay}")
    if bool(getattr(args, "ema_eval", False)) and float(getattr(args, "ema_decay", 0.0)) <= 0.0:
        warnings.warn(
            "--ema-eval requires --ema-decay > 0; no EMA shadow is constructed, "
            "so EMA eval is skipped (gate P2-6).",
            UserWarning,
            stacklevel=2,
        )

    set_seed(args.seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    use_cuda = device.type == "cuda"
    if use_cuda:
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    if use_cuda and args.dtype == "bf16":
        amp_dtype = torch.bfloat16
    elif use_cuda and args.dtype == "fp16":
        amp_dtype = torch.float16
    else:
        amp_dtype = torch.float32

    use_amp = use_cuda and amp_dtype in (torch.bfloat16, torch.float16)
    autocast_ctx = (
        (lambda: torch.amp.autocast(device_type="cuda", dtype=amp_dtype))
        if use_amp
        else nullcontext
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(use_cuda and amp_dtype == torch.float16))

    sdpa_backend = args.sdpa_backend
    use_triton_attn = bool(getattr(args, "use_triton_attn", False))
    if sdpa_backend == "triton":
        use_triton_attn = True
        sdpa_backend = "auto"

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    resume_path = find_resume_checkpoint(out_dir, args.resume)
    resume_payload = (
        torch.load(resume_path, map_location="cpu", weights_only=False)
        if resume_path is not None
        else None
    )
    if resume_payload is not None:
        _validate_resume_provenance(resume_payload, args, resume_path)
        _validate_resume_optimizer_state(resume_payload, resume_path)

    # When --fp8 is on, weight loading is DEFERRED until after apply_fp8_training so
    # Float8Linear modules exist to receive the checkpoint entries (mirrors train.py;
    # loading first would mismatch Float8Linear state-dict keys on fp8 resumes).
    pending_state_dict: Optional[dict[str, Any]] = None
    if resume_payload is not None:
        cfg = ModelConfig.from_dict(resume_payload["config"])
        cfg.ce_chunk_size = args.ce_chunk_size
        cfg.ce_backend = args.ce_backend
        cfg.sdpa_backend = sdpa_backend
        cfg.use_triton_attn = bool(getattr(cfg, "use_triton_attn", False)) or use_triton_attn
        cfg.use_fused_ops = not args.no_fused_ops
        _resolve_fp8_ce(cfg, args)
        if engram_dropout_override is not None:
            cfg.engram_dropout = float(engram_dropout_override)
        saved_canon = resume_payload["model_state_dict"].get("engram_table.canon_table")
        student = build_model(cfg, canon_table=saved_canon, load_canon_from_tokenizer=False)
        if args.fp8:
            pending_state_dict = dict(resume_payload["model_state_dict"])
        else:
            student.load_state_dict(dict(resume_payload["model_state_dict"]), strict=True)
    elif args.student_ckpt:
        ckpt_payload = torch.load(Path(args.student_ckpt), map_location="cpu", weights_only=False)
        cfg = ModelConfig.from_dict(ckpt_payload["config"])
        cfg.ce_chunk_size = args.ce_chunk_size
        cfg.ce_backend = args.ce_backend
        cfg.sdpa_backend = sdpa_backend
        cfg.use_triton_attn = bool(getattr(cfg, "use_triton_attn", False)) or use_triton_attn
        cfg.use_fused_ops = not args.no_fused_ops
        _resolve_fp8_ce(cfg, args)
        if engram_dropout_override is not None:
            cfg.engram_dropout = float(engram_dropout_override)
        saved_canon = ckpt_payload["model_state_dict"].get("engram_table.canon_table")
        student = build_model(cfg, canon_table=saved_canon, load_canon_from_tokenizer=False)
        if args.fp8:
            pending_state_dict = dict(ckpt_payload["model_state_dict"])
        else:
            student.load_state_dict(dict(ckpt_payload["model_state_dict"]), strict=True)
        del ckpt_payload
    else:
        ov: dict[str, Any] = {
            "ce_chunk_size": args.ce_chunk_size,
            "ce_backend": args.ce_backend,
            "sdpa_backend": sdpa_backend,
            "use_triton_attn": use_triton_attn,
            "use_fused_ops": not args.no_fused_ops,
        }
        if args.small_engram_for_test:
            ov["engram_2gram_primes"] = (1009, 1013, 1019, 1021)
            ov["engram_3gram_primes"] = (2003, 2011, 2017, 2027)
        if student_overrides:
            ov.update(student_overrides)
        if engram_dropout_override is not None:
            ov["engram_dropout"] = float(engram_dropout_override)
        cfg = get_preset_config(args.variant, **ov)
        _resolve_fp8_ce(cfg, args)
        student = build_model(
            cfg, load_canon_from_tokenizer=(not args.synthetic and tokenizer is None)
        )

    # z-loss: CLI override wins; otherwise inherit the model config's z_loss_weight
    # (1e-4 for the v2+ presets) so Stage 2 KD keeps Stage 1's logit bound unless
    # explicitly disabled with --z-loss-weight 0.0.
    z_loss_weight = (
        float(z_loss_weight_arg)
        if z_loss_weight_arg is not None
        else float(getattr(cfg, "z_loss_weight", 0.0) or 0.0)
    )
    if not math.isfinite(z_loss_weight) or z_loss_weight < 0.0:
        raise ValueError(f"z_loss_weight must be finite and >= 0, got {z_loss_weight}")

    ckpt_mode = args.grad_checkpoint_mode
    if args.grad_checkpoint and ckpt_mode == "none":
        ckpt_mode = "full"

    saved_loop_range = resume_payload.get("loop_range") if resume_payload is not None else None
    req_min_loops = args.min_loops
    req_max_loops = args.max_loops
    if saved_loop_range and req_min_loops <= 0 and req_max_loops <= 0:
        req_min_loops = int(saved_loop_range.get("min", 0))
        req_max_loops = int(saved_loop_range.get("max", 0))
    loop_min, loop_max = resolve_loop_range(cfg, req_min_loops, req_max_loops)

    ckpt_info = _configure_grad_checkpointing(
        student,
        cfg,
        ckpt_mode,
        ckpt_trigger_r=int(getattr(args, "ckpt_trigger_r", 4)),
        ckpt_from_loop=int(getattr(args, "ckpt_from_loop", 3)),
    )
    student.set_sdpa_backend(sdpa_backend)
    student.set_fused_ops(not args.no_fused_ops)
    # Resolve the FP8 recipe once the model config is known ('auto' -> rowwise for
    # looped R>1 models, tensorwise otherwise; matches train.py).
    fp8_recipe = args.fp8_recipe
    if fp8_recipe == "auto":
        fp8_recipe = recommend_fp8_recipe(
            bool(getattr(cfg, "is_looped", False)),
            int(getattr(cfg, "default_num_loops", 1)),
        )
    student.to(device)
    fp8_backend = str(getattr(args, "fp8_backend", "torchao"))
    if args.fp8:
        fp8_stats = apply_fp8_training(student, recipe=fp8_recipe, fp8_backend=fp8_backend, dw_mode=resolve_fp8_dw_mode(getattr(args, "fp8_dw_mode", "bf16")))
        print(
            f"[kd-fp8] backend={fp8_backend} recipe={fp8_recipe} converted={fp8_stats['converted']} "
            f"skipped={fp8_stats['skipped']}",
            flush=True,
        )
    if pending_state_dict is not None:
        # Deferred load (fp8 runs): Float8Linear modules now exist to receive the
        # checkpoint entries, so fp8->fp8 resumes and bf16->fp8 warm starts both load.
        student.load_state_dict(pending_state_dict, strict=True)
        pending_state_dict = None
        if args.fp8:
            # P0-2: loading weights invalidates cached FP8/MXFP8 quantizations.
            n_refreshed = refresh_fp8_weights(student)
            if n_refreshed:
                print(f"[kd-fp8] refreshed {n_refreshed} cached weight(s) after load_state_dict", flush=True)
    # P1-08: warm-start extended loop slots AFTER deferred load_state_dict so
    # --fp8 runs never overwrite the warm-started slots with untrained weights.
    if _warm_start_extended_loop_slots(student, cfg, loop_max) and args.fp8:
        n_refreshed_loop = refresh_fp8_weights(student)
        if n_refreshed_loop:
            print(
                f"[kd-fp8] refreshed {n_refreshed_loop} cached weight(s) after loop-slot warm-start",
                flush=True,
            )
    # P1-04: freeze engram_ema_zero_mean updates by default in Stage 2 KD to prevent
    # pad-token / multi-microbatch / skip-step / CUDAGraph EMA corruption.
    kd_update_engram_ema = bool(getattr(args, "kd_update_engram_ema", False))
    _engram_tbl_init = getattr(unwrap_model(student), "engram_table", None)
    if _engram_tbl_init is not None and callable(getattr(_engram_tbl_init, "set_ema_update_active", None)):
        _engram_tbl_init.set_ema_update_active(kd_update_engram_ema)
    param_counts = count_parameters(student)

    teacher_vllm_url = str(getattr(args, "teacher_vllm_url", "") or "").strip()
    teacher_vllm_model = str(getattr(args, "teacher_vllm_model", "") or "").strip() or args.teacher
    teacher_vllm_timeout = float(getattr(args, "teacher_vllm_timeout", 120.0))
    teacher_logits_dir = str(getattr(args, "teacher_logits_dir", "") or "").strip()

    if teacher_logits_dir and teacher_vllm_url:
        raise ValueError("Cannot specify both --teacher-logits-dir and --teacher-vllm-url")

    offline_logits_mode = bool(teacher_logits_dir)
    offline_compact_stride2 = False  # set once the offline stream is constructed
    teacher: Optional[nn.Module] = None
    vllm_teacher: Optional[VLLMTeacherClient] = None
    teacher_chunk_size = (
        args.teacher_chunk_size if args.teacher_chunk_size > 0 else args.ce_chunk_size
    )
    teacher_chunked = False
    teacher_autocast_ctx = nullcontext

    if offline_logits_mode:
        # Zero teacher VRAM: pre-extracted top-K logits are streamed from disk.
        pass
    elif teacher_vllm_url and teacher_model is None:
        vllm_teacher = VLLMTeacherClient(
            url=teacher_vllm_url,
            model=teacher_vllm_model,
            timeout=teacher_vllm_timeout,
            vocab_size=cfg.vocab_size,
        )
    else:
        if teacher_model is None:
            teacher = load_teacher_model(
                args.teacher,
                args.teacher_dtype,
                device,
                attn_implementation=args.teacher_attn_impl,
            )
        else:
            teacher = teacher_model.to(device).eval()
            for p in teacher.parameters():
                p.requires_grad_(False)

        # Verify teacher/student vocab alignment so top-K gather indices cannot OOB or misalign.
        t_cfg = getattr(teacher, "config", None)
        t_text_cfg = getattr(t_cfg, "text_config", t_cfg) if t_cfg is not None else None
        t_vocab = getattr(t_text_cfg, "vocab_size", None) if t_text_cfg is not None else None
        if t_vocab is not None and int(t_vocab) != int(cfg.vocab_size):
            raise ValueError(
                f"Teacher vocab_size ({t_vocab}) != student vocab_size ({cfg.vocab_size}); "
                f"token IDs must align for logit KD."
            )
        teacher_chunked = _resolve_teacher_backbone_and_head(teacher) is not None
        teacher_autocast_ctx = _build_teacher_autocast_ctx(teacher, args.teacher_dtype, use_cuda)

    if vllm_teacher is not None and float(args.temperature) != 1.0:
        # vLLM /v1/completions returns prompt log-probs at T=1.0 only (the API exposes
        # no full-vocab logZ), so T != 1.0 cannot be exact: without teacher_logZ the
        # tail bucket deactivates and the loss silently falls back to biased top-K
        # renormalization at the wrong temperature (the b1 bias). Clamp to T=1.0 with
        # a loud warning, matching the offline no-logz path; use the HF teacher path
        # (which computes logZ at the training temperature) for exact T != 1.0 KD.
        warnings.warn(
            f"vLLM teacher provides T=1.0 log-probs only (no logZ); clamping "
            f"--temperature {args.temperature} -> 1.0 to keep KD exact (no top-K "
            f"renorm at the wrong temperature).",
            UserWarning,
            stacklevel=2,
        )
        print(
            f"[kd] WARNING: vllm teacher logprobs are T=1.0 only (no logZ); clamping "
            f"--temperature {args.temperature} -> 1.0.",
            flush=True,
        )
        args.temperature = 1.0

    # P0-14: resolve effective engram_uni_lr_mult and freeze engram_uni.weight ONLY
    # when eff_engram_uni_lr_mult == 0.0 (preserving independent unigram training).
    eff_engram_uni_lr_mult = _resolve_engram_uni_lr_mult(
        float(args.engram_lr_mult), getattr(args, "engram_uni_lr_mult", None)
    )
    engram_mod = getattr(student, "engram_table", None)
    if engram_mod is not None:
        for pname, p in engram_mod.named_parameters():
            if pname == "engram_uni.weight":
                if eff_engram_uni_lr_mult == 0.0:
                    p.requires_grad_(False)
            elif float(args.engram_lr_mult) == 0.0:
                p.requires_grad_(False)

    opt_kwargs: dict[str, Any] = dict(
        optimizer_name=args.optimizer,
        lr=args.lr,
        muon_lr=args.muon_lr,
        weight_decay=args.weight_decay,
        muon_weight_decay=args.muon_wd,
        engram_lr_mult=args.engram_lr_mult,
        engram_weight_decay=args.engram_wd,
        muon_momentum=args.muon_momentum,
        use_fused_adamw=use_cuda,
        compile_muon_ns=args.compile_optimizer,
    )
    _opt_sig_params = inspect.signature(build_optimizer).parameters
    if "engram_uni_lr_mult" in _opt_sig_params:
        opt_kwargs["engram_uni_lr_mult"] = eff_engram_uni_lr_mult
    if "engram_sparse_adamw" in _opt_sig_params:
        opt_kwargs["engram_sparse_adamw"] = bool(getattr(args, "engram_sparse_adamw", False))
    if "engram_lazy_lion" in _opt_sig_params:
        opt_kwargs["engram_lazy_lion"] = bool(getattr(args, "engram_lazy_lion", False))
    if "embed_lr_mult" in _opt_sig_params:
        opt_kwargs["embed_lr_mult"] = float(getattr(args, "embed_lr_mult", 1.0))
    if "engram_ple_lr_mult" in _opt_sig_params:
        opt_kwargs["engram_ple_lr_mult"] = float(getattr(args, "engram_ple_lr_mult", 1.0))
    if "loop_ctrl_lr_mult" in _opt_sig_params:
        opt_kwargs["loop_ctrl_lr_mult"] = float(getattr(args, "loop_ctrl_lr_mult", 1.0))
    if "engram_beta2" in _opt_sig_params:
        opt_kwargs["engram_beta2"] = float(getattr(args, "engram_beta2", 0.99))
    if "samuon_gamma" in _opt_sig_params:
        opt_kwargs["samuon_gamma"] = float(getattr(args, "samuon_gamma", 1.0))
    if "use_muon_gs" in _opt_sig_params:
        opt_kwargs["use_muon_gs"] = bool(getattr(args, "muon_gs", False))
    if "use_pe6" in _opt_sig_params:
        opt_kwargs["use_pe6"] = bool(getattr(args, "muon_pe6", False))
    if "muon_hybrid_polar" in _opt_sig_params:
        opt_kwargs["muon_hybrid_polar"] = bool(getattr(args, "muon_hybrid_polar", False))
    optimizer = build_optimizer(student, **opt_kwargs)

    start_step = 0
    tokens_seen = 0
    best_val_ppl = float("inf")
    last_val_ppl: Optional[float] = None

    if resume_payload is not None:
        _validate_resume_optimizer_state(resume_payload, resume_path)
        opt_resume_status = load_optimizer_state_compat(
            optimizer,
            resume_payload["optimizer_state_dict"],
            unwrap_model(student),
            saved_model_sd=resume_payload.get("model_state_dict"),
        )
        if scaler.is_enabled() and "scaler_state_dict" in resume_payload:
            scaler.load_state_dict(resume_payload["scaler_state_dict"])
        start_step = int(resume_payload.get("step", 0))
        tokens_seen = int(resume_payload.get("tokens_seen", 0))
        if resume_payload.get("best_val_ppl") is not None:
            best_val_ppl = float(resume_payload["best_val_ppl"])
        last_val_ppl = resume_payload.get("val_ppl")
        print(
            f"[kd-resume] loaded {resume_path} at step={start_step} opt_state={opt_resume_status}",
            flush=True,
        )

    use_inductor_cudagraphs = (
        use_cuda
        and (not args.no_compile)
        and args.compile_mode in ("reduce-overhead", "max-autotune")
    )
    if use_cuda and not args.no_compile:
        # Variable-loop training samples one R in [loop_min, loop_max] per optimizer step,
        # producing at most (loop_max - loop_min + 1) unrolled static graphs.
        needed_cache = max(32, (loop_max - loop_min + 1) * 8 + 32)
        torch._dynamo.config.cache_size_limit = max(
            torch._dynamo.config.cache_size_limit, needed_cache
        )
        # Keep Python float config scalars constant (see train_sft._compile_sft_model
        # and pytorch#193194): avoids cross-HOP symfloat proxy reuse under dynamic
        # shapes + non-reentrant checkpoint.
        torch._dynamo.config.specialize_float = True
        student = torch.compile(student, mode=args.compile_mode)

    tokens_per_step = args.batch_size * args.grad_accum * args.seq_len

    sft_data_path = str(getattr(args, "sft_data", "") or "")
    sft_assistant_only = bool(getattr(args, "sft_assistant_only", True))
    on_policy_gkd = bool(getattr(args, "on_policy_gkd", False))
    gkd_prompts_path = str(getattr(args, "gkd_prompts", "") or sft_data_path)
    gkd_max_new_tokens = int(getattr(args, "gkd_max_new_tokens", 128))
    gkd_temperature = float(getattr(args, "gkd_temperature", 0.7))
    gkd_top_p = float(getattr(args, "gkd_top_p", 0.95))
    gkd_on_policy_frac = float(getattr(args, "gkd_on_policy_frac", 1.0))
    gkd_student_loops = int(getattr(args, "gkd_student_loops", 0))
    if on_policy_gkd:
        if offline_logits_mode:
            raise ValueError(
                "--on-policy-gkd requires an online teacher (HF or vLLM), not --teacher-logits-dir"
            )
        if not gkd_prompts_path:
            raise ValueError("--on-policy-gkd requires --gkd-prompts or --sft-data JSONL path")
        if not (0.0 <= gkd_on_policy_frac <= 1.0):
            raise ValueError(f"--gkd-on-policy-frac must be in [0, 1], got {gkd_on_policy_frac}")
    offline_stream: Any = None
    offline_interleave_k = 1
    offline_has_logz = False
    offline_use_logz = False
    if on_policy_gkd:
        # Scan ALL rows (not just the first) for text/messages/raw rows that
        # need a tokenizer; a pre-tokenized first row must not hide a later
        # text row.
        gkd_needs_tok = False
        with Path(gkd_prompts_path).open("r", encoding="utf-8") as _gfh:
            for _line in _gfh:
                _s = _line.strip()
                if not _s:
                    continue
                _row = json.loads(_s)
                if "prompt_ids" not in _row and "input_ids" not in _row:
                    gkd_needs_tok = True
                    break
        if gkd_needs_tok and tokenizer is None:
            tokenizer = load_qwen_tokenizer(cfg.tokenizer_name)
        train_stream = GKDPromptStream(
            jsonl_path=gkd_prompts_path,
            tokenizer=tokenizer,
            seed=args.seed,
            vocab_size=cfg.vocab_size,
        )
        val_batches = []
    elif offline_logits_mode:
        _probe_shards: list[Path] = []
        try:
            _probe_shards = discover_logit_shards(teacher_logits_dir)
        except Exception:
            _probe_shards = []
        _first_hdr: Any = None
        if _probe_shards:
            # Stage 2.5 parity: fail closed when --seq-len differs from the
            # extracted shard header seq_len (logit_shards would silently slice
            # a 2048 shard down to the 1024 default).
            try:
                _first_hdr = read_logit_shard_header(_probe_shards[0])
                if int(_first_hdr.seq_len) != int(args.seq_len):
                    raise ValueError(
                        f"--seq-len={int(args.seq_len)} does not match teacher-logit "
                        f"shard header seq_len={int(_first_hdr.seq_len)} "
                        f"({_probe_shards[0]}); pass the matching --seq-len instead "
                        "of silently slicing shards"
                    )
            except ValueError:
                raise
            except Exception as _hdr_err:
                raise ValueError(
                    f"failed to read teacher-logit shard header for {_probe_shards[0]}: "
                    f"{_hdr_err}"
                ) from _hdr_err
        interleave_k, stream_cls, stream_note = _select_offline_shard_stream(
            args, resume_payload, len(_probe_shards)
        )
        offline_interleave_k = interleave_k
        if stream_note:
            print(f"[kd] {stream_note}", flush=True)
        offline_kwargs: dict[str, Any] = dict(
            logits_dir=teacher_logits_dir,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            seed=args.seed,
            prefetch_batches=args.prefetch_batches,
            pin_memory=use_cuda,
            expected_vocab_size=cfg.vocab_size,
            min_pin_ring_slots=args.grad_accum,
        )
        _stream_init_params = inspect.signature(stream_cls.__init__).parameters
        # P1-09: enable compact_stride2 on stride=2 shards (halves H2D + pinned RAM).
        if (
            _first_hdr is not None
            and int(_first_hdr.stride) == 2
            and "compact_stride2" in _stream_init_params
        ):
            offline_kwargs["compact_stride2"] = True
        if stream_cls is InterleavedLogitShardStream:
            offline_kwargs["interleave_shards"] = interleave_k
            if isinstance(resume_payload, dict) and isinstance(
                resume_payload.get("data_state"), dict
            ):
                # avoid eagerly opening epoch-0 shards that load_state_dict would
                # immediately close and reopen; an explicit K overrides the saved K
                offline_kwargs["defer_open"] = True
                offline_kwargs["adopt_saved_interleave"] = not bool(
                    getattr(args, "interleave_shards_explicit", False)
                )
        _logz_temp_resolved_early = False
        if "return_logz" in _stream_init_params:
            try:
                # Skip return_logz at T=1.0: teacher_logZ is unused when
                # temperature == 1.0 (the logZ correction term cancels), so
                # loading it only inflates shard-read bytes by 56-59%.
                if (
                    float(args.temperature) != 1.0
                    and _probe_shards
                    and all(
                        read_logit_shard_header(p).has_logz for p in _probe_shards
                    )
                ):
                    # P1-07: resolve header/manifest logz_temperature BEFORE opening
                    # the zstd topk_logz stream so an unrecorded temperature that clamps
                    # T->1.0 does not open an unused logz stream.
                    hdr_t = getattr(_first_hdr, "logz_temperature", None) if _first_hdr is not None else None
                    man_t = _probe_manifest_logz_temperature(
                        teacher_logits_dir, shard_names={p.name for p in _probe_shards}
                    )
                    if (
                        hdr_t is not None
                        and man_t is not None
                        and abs(float(hdr_t) - float(man_t)) > 1e-4
                    ):
                        raise ValueError(
                            f"Shard header logz_temperature={hdr_t} disagrees with "
                            f"manifest.json logz_temperature={man_t}."
                        )
                    probe_t = hdr_t if hdr_t is not None else man_t
                    new_t, want_lz, warn_msg = _resolve_logz_temperature(
                        float(args.temperature), probe_t, True
                    )
                    if warn_msg is not None:
                        warnings.warn(warn_msg, UserWarning, stacklevel=2)
                        print(f"[kd] WARNING: {warn_msg}", flush=True)
                    args.temperature = new_t
                    _logz_temp_resolved_early = True
                    if want_lz and float(args.temperature) != 1.0:
                        offline_kwargs["return_logz"] = True
                        offline_has_logz = True
            except ValueError:
                raise
            except Exception:
                pass
        offline_stream = stream_cls(**offline_kwargs)
        # Compact stride-2 shards return halved (B, ceil(T/2), K) logit tensors; the
        # training loop expands them to full-T on-device right after the H2D copy.
        offline_compact_stride2 = bool(
            offline_logits_mode
            and offline_stream is not None
            and bool(getattr(offline_stream, "compact_stride2", False))
            and int(getattr(offline_stream, "stride", 1)) == 2
        )
        if offline_compact_stride2:
            print(
                "[kd] compact_stride2 shards detected: expanding logits to full-T "
                "on-device after the halved H2D copy",
                flush=True,
            )
        if stream_cls is InterleavedLogitShardStream:
            print(
                f"[kd] interleaved shard stream active: K={interleave_k} over "
                f"{len(_probe_shards)} shards (chunked zstd readers, seeded mixing)",
                flush=True,
            )
        if hasattr(offline_stream, "has_logz"):
            offline_has_logz = bool(offline_stream.has_logz) and bool(
                offline_kwargs.get("return_logz", False)
            )
        offline_use_logz = offline_has_logz
        if offline_has_logz and float(args.temperature) != 1.0 and not _logz_temp_resolved_early:
            shard_logz_temp = getattr(offline_stream, "logz_temperature", None)
            new_temp, offline_use_logz, warn_msg = _resolve_logz_temperature(
                float(args.temperature), shard_logz_temp, offline_has_logz
            )
            if warn_msg is not None:
                warnings.warn(warn_msg, UserWarning, stacklevel=2)
                print(f"[kd] WARNING: {warn_msg}", flush=True)
            args.temperature = new_temp
        # P1 fix: when shards have has_logz=False (no logZ stored), the top-k
        # logprobs are only valid at T=1.0. Using T!=1.0 would silently produce
        # wrong KD targets. Clamp to 1.0 with a loud warning instead of silently
        # falling back to top-k renorm at the wrong temperature.
        if not offline_has_logz and float(args.temperature) != 1.0:
            print(
                f"[kd] WARNING: offline shards have has_logz=False (FLAG_HAS_LOGZ not set), "
                f"so top-k logprobs are only valid at T=1.0. "
                f"Clamping --temperature {args.temperature} -> 1.0. "
                f"Re-extract shards with logZ if you need T!=1.0.",
                flush=True,
            )
            warnings.warn(
                f"Offline shards have has_logz=False; clamping temperature "
                f"{args.temperature} -> 1.0 (top-k logprobs only valid at T=1.0).",
                UserWarning,
                stacklevel=2,
            )
            args.temperature = 1.0
        train_stream: Any = offline_stream
        val_batches = []
        if args.data_path:
            src_weights = parse_source_weights(args.source_weights)
            val_probe = BinShardStream(
                data_path=args.data_path,
                seq_len=args.seq_len,
                batch_size=args.batch_size,
                seed=args.seed,
                val_batches=args.val_batches,
                source_weights=src_weights or None,
                prefetch_batches=0,
                pin_memory=use_cuda,
            )
            val_batches = val_probe.val_data
            val_reserved = int(getattr(val_probe, "val_reserve_from_first", 0))
            val_probe.close()
            if val_reserved > 0:
                extracted_skip = _probe_manifest_val_reserve_tokens(teacher_logits_dir)
                if extracted_skip is not None and val_reserved > extracted_skip:
                    per_val_batch_toks = max(1, int(args.batch_size) * (int(args.seq_len) + 1))
                    max_safe_batches = extracted_skip // per_val_batch_toks
                    warnings.warn(
                        f"Offline KD val probe reserved {val_reserved:,} tokens from shard 0, "
                        f"exceeding extracted manifest val_reserve_tokens={extracted_skip:,}. "
                        f"Trimming val_batches from {len(val_batches)} to {max_safe_batches} "
                        f"to prevent train/val overlap.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    val_batches = val_batches[:max_safe_batches]
    elif sft_data_path:
        if tokenizer is None:
            tokenizer = load_qwen_tokenizer(cfg.tokenizer_name)
        train_stream = PackedSFTStream(
            tokenizer=tokenizer,
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            jsonl_path=sft_data_path,
            seed=args.seed,
            pin_memory=use_cuda,
            prefetch_batches=args.prefetch_batches,
            assistant_only=sft_assistant_only,
            pad_multiple=int(getattr(args, "pad_multiple", 64)),
            bucket_window_mult=int(getattr(args, "bucket_window_mult", 8)),
        )
        val_batches = []
    elif args.synthetic:
        train_stream = SyntheticTokenStream(
            vocab_size=cfg.vocab_size,
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            seed=args.seed,
            pin_memory=use_cuda,
        )
        val_stream = SyntheticTokenStream(
            vocab_size=cfg.vocab_size,
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            seed=args.seed + 999,
            pin_memory=use_cuda,
        )
        val_batches = [val_stream.next_batch() for _ in range(args.val_batches)]
    elif args.data_path:
        src_weights = parse_source_weights(args.source_weights)
        train_stream = BinShardStream(
            data_path=args.data_path,
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            seed=args.seed,
            val_batches=args.val_batches,
            source_weights=src_weights or None,
            prefetch_batches=args.prefetch_batches,
            pin_memory=use_cuda,
        )
        val_batches = train_stream.val_data
    else:
        tokenizer = load_qwen_tokenizer(cfg.tokenizer_name)
        train_stream = FineWebEduStream(
            tokenizer=tokenizer,
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            seed=args.seed,
            dataset_name=args.dataset,
            dataset_config=args.dataset_config,
            val_batches=args.val_batches,
        )
        val_batches = train_stream.val_data

    if (
        isinstance(resume_payload, dict)
        and isinstance(resume_payload.get("data_state"), dict)
        and hasattr(train_stream, "load_state_dict")
    ):
        train_stream.load_state_dict(resume_payload["data_state"])

    metrics_path = out_dir / "metrics_kd.jsonl"
    raw_student = unwrap_model(student)
    loss_history: list[float] = []
    prefetcher = (
        None
        if on_policy_gkd
        else CUDAStreamPrefetcher(train_stream, device=device, enabled=use_cuda)
    )
    # ------------------------------------------------------------------
    # P1-11: masked-mode real-token budget.
    # Padded token counts (batch*grad_accum*seq_len) massively under-deliver
    # for assistant-masked SFT / explicit-target offline shards / GKD. Budget
    # on REAL supervised tokens instead:
    #   * --on-policy-gkd: batch * grad_accum * gkd_max_new_tokens per step
    #   * masked streams: probe up to 4 steps and reuse the probed micro-batches
    #     as the first steps (mirrors train_sft's real-token probe)
    #   * resume: reuse persisted total_steps/max_tokens when unchanged, else
    #     extrapolate from tokens_seen/step without rewinding the stream
    # --max-steps always wins and skips probing.
    # ------------------------------------------------------------------
    pre_pulled_mbs: list[Any] = []
    pre_pulled_states: list[Any] = []
    masked_stream_mode = bool(
        on_policy_gkd
        or sft_data_path
        or (
            offline_logits_mode
            and offline_stream is not None
            and bool(getattr(offline_stream, "explicit_targets", False))
        )
    )
    budget_tokens_per_step = tokens_per_step
    if args.max_steps > 0:
        total_steps = int(args.max_steps)
    else:
        saved_total_steps = None
        saved_max_tokens = None
        if isinstance(resume_payload, dict):
            raw_tot = resume_payload.get("total_steps")
            raw_mt = resume_payload.get("max_tokens")
            if isinstance(raw_tot, (int, float)) and not isinstance(raw_tot, bool):
                saved_total_steps = int(raw_tot)
            if isinstance(raw_mt, (int, float)) and not isinstance(raw_mt, bool):
                saved_max_tokens = int(raw_mt)
        reuse_saved_total = (
            saved_total_steps is not None
            and saved_total_steps > 0
            and (saved_max_tokens is None or saved_max_tokens == int(args.max_tokens or 0))
        )
        if reuse_saved_total:
            total_steps = int(saved_total_steps)
            print(
                f"[kd] resuming saved step budget total_steps={total_steps} "
                f"(max_tokens={args.max_tokens})",
                flush=True,
            )
        elif on_policy_gkd:
            budget_tokens_per_step = max(
                1,
                int(args.batch_size) * int(args.grad_accum) * max(1, int(gkd_max_new_tokens)),
            )
            total_steps = max(
                start_step + 1, max(1, int(args.max_tokens) // budget_tokens_per_step)
            )
            print(
                f"[kd] GKD real-token budget: batch({args.batch_size}) * "
                f"grad_accum({args.grad_accum}) * gkd_max_new_tokens({gkd_max_new_tokens}) "
                f"= {budget_tokens_per_step:,} tok/step -> total_steps={total_steps} "
                f"for max_tokens={args.max_tokens:,}",
                flush=True,
            )
        elif masked_stream_mode and start_step > 0 and tokens_seen > 0:
            est = max(1, int(round(float(tokens_seen) / float(start_step))))
            budget_tokens_per_step = est
            total_steps = max(start_step + 1, int(args.max_tokens) // est)
            print(
                f"[kd] masked-mode resume without saved total_steps: estimated "
                f"{est:,} real tok/step from tokens_seen={tokens_seen:,}/{start_step} steps "
                f"-> total_steps={total_steps}",
                flush=True,
            )
        elif masked_stream_mode and prefetcher is not None:
            max_probe_steps = 1 if offline_logits_mode else 4
            probe_steps_done = 0
            real_probe_t = torch.zeros((), dtype=torch.int64, device=device)
            padded_probe = 0
            for _ in range(max_probe_steps):
                for _ in range(args.grad_accum):
                    mb_probe = prefetcher.next_batch()
                    st_probe = (
                        prefetcher.state_dict()
                        if hasattr(prefetcher, "state_dict")
                        else None
                    )
                    pre_pulled_mbs.append(mb_probe)
                    pre_pulled_states.append(st_probe)
                    y_probe = mb_probe[1]
                    real_probe_t = real_probe_t + (y_probe != -100).sum().to(torch.int64)
                    padded_probe += int(y_probe.numel())
                probe_steps_done += 1
                if int(real_probe_t.item()) >= int(args.max_tokens):
                    break
            real_probe = int(real_probe_t.item())
            real_ratio = real_probe / float(max(1, padded_probe))
            real_per_step = real_probe / float(max(1, probe_steps_done))
            budget_tokens_per_step = (
                max(1, int(round(real_per_step)))
                if real_probe > 0
                else max(1, int(round(tokens_per_step * real_ratio)))
            )
            # P1-10: never derive a step budget <= start_step on resume; a legacy
            # checkpoint without tokens_seen could otherwise finish with 0 steps.
            total_steps = max(
                start_step + 1, max(1, int(args.max_tokens) // budget_tokens_per_step)
            )
            print(
                f"[kd] masked-mode real-token probe: {real_probe:,}/{padded_probe:,} tokens "
                f"(ratio={real_ratio:.3f}, real/step={real_per_step:.1f}) over "
                f"{probe_steps_done} step(s) -> budget_tokens_per_step="
                f"{budget_tokens_per_step:,}, total_steps={total_steps}",
                flush=True,
            )
        else:
            total_steps = max(
                start_step + 1, max(1, int(args.max_tokens) // tokens_per_step)
            )
    gkd_budget_mode = bool(on_policy_gkd and int(args.max_steps) <= 0)
    gkd_real_tokens_total = int(tokens_seen) if on_policy_gkd else 0
    # LR schedule horizon: defaults to total_steps, but can be overridden via
    # --lr-total-steps for multi-wave training where each wave runs a subset
    # of steps but the LR schedule must span the full run.
    lr_total_steps = (
        int(args.lr_total_steps)
        if int(getattr(args, "lr_total_steps", 0) or 0) > 0
        else total_steps
    )
    warmup_steps = int(lr_total_steps * args.warmup_frac)
    decay_steps = int(lr_total_steps * args.decay_frac)
    decay_start = max(warmup_steps, lr_total_steps - decay_steps)

    def _next_mb() -> Any:
        if pre_pulled_mbs:
            mb = pre_pulled_mbs.pop(0)
            st = pre_pulled_states.pop(0) if pre_pulled_states else None
            if st is not None and prefetcher is not None and hasattr(prefetcher, "_last_consumed_state"):
                # Keep resume data_state synced to the probed micro-batch just
                # consumed (otherwise checkpoints during the probe-replay steps
                # would record a cursor ahead by the remaining probed batches).
                try:
                    prefetcher._last_consumed_state = prefetcher._copy_state(st)
                except Exception:
                    prefetcher._last_consumed_state = st
            return mb
        assert prefetcher is not None
        return prefetcher.next_batch()

    gkd_pad_id = (
        int(cfg.eot_token_id)
        if getattr(cfg, "eot_token_id", None) is not None
        and 0 <= int(cfg.eot_token_id) < cfg.vocab_size
        else (QWEN_EOT_TOKEN_ID if cfg.vocab_size > QWEN_EOT_TOKEN_ID else 0)
    )
    gkd_eos_ids: set[int] = set()
    for _cand in (
        getattr(cfg, "eot_token_id", None),
        QWEN_IM_END_TOKEN_ID if cfg.vocab_size > QWEN_IM_END_TOKEN_ID else None,
        getattr(tokenizer, "eos_token_id", None) if tokenizer is not None else None,
    ):
        if _cand is not None and 0 <= int(_cand) < cfg.vocab_size:
            gkd_eos_ids.add(int(_cand))

    if resume_payload is not None:
        rng_state = resume_payload.get("rng_state")
        if rng_state is not None:
            if "python" in rng_state:
                random.setstate(rng_state["python"])
            if "torch" in rng_state:
                torch.set_rng_state(rng_state["torch"])
            if use_cuda and rng_state.get("cuda") is not None:
                torch.cuda.set_rng_state_all(rng_state["cuda"])

    # Optional FP32 EMA shadow (--ema-decay > 0). Zero overhead when disabled: no
    # shadow tensors are allocated and the loop only pays `is not None` checks.
    ema: Optional[EmaShadow] = None
    if float(getattr(args, "ema_decay", 0.0)) > 0.0:
        ema = EmaShadow(raw_student, float(args.ema_decay))
        if resume_payload is not None and "ema_state_dict" in resume_payload:
            ema.load_state_dict(resume_payload["ema_state_dict"], raw_student)
            print(
                f"[ema] restored fp32 shadow from {resume_path} (decay={ema.decay})",
                flush=True,
            )
        else:
            print(
                f"[ema] fp32 shadow initialized from current weights (decay={ema.decay})",
                flush=True,
            )

    kd_extra_meta = {
        # P1-11: persist the resolved step budget so masked-mode resumes keep the
        # exact LR schedule / total_steps horizon without re-probing the stream.
        "total_steps": int(total_steps),
        "max_tokens": int(args.max_tokens or 0),
        "source_provenance": _compute_source_provenance(args),
        "run_args": {
            k: v
            for k, v in vars(args).items()
            if isinstance(v, (str, int, float, bool)) or v is None
        },
        "loop_range": {"min": loop_min, "max": loop_max},
        "grad_checkpoint": ckpt_info,
        "fp8": {
            "enabled": bool(args.fp8),
            "recipe": fp8_recipe,
            "fp8_ce": bool(getattr(cfg, "fp8_ce", False)),
        },
        "sft_data": bool(sft_data_path),
        "sft_assistant_only": sft_assistant_only if sft_data_path else False,
        "teacher_backend": (
            "offline_logits"
            if offline_logits_mode
            else ("vllm" if vllm_teacher is not None else "hf")
        ),
        "teacher_vllm_url": vllm_teacher.endpoint_url if vllm_teacher is not None else "",
        "teacher_logits_dir": teacher_logits_dir,
        "teacher_stride": offline_stream.stride if offline_stream is not None else 1,
        "teacher_top_k": offline_stream.top_k if offline_stream is not None else args.top_k,
        "shard_interleave": (
            int(getattr(offline_stream, "interleave_shards", offline_interleave_k))
            if offline_stream is not None
            else 1
        ),
    }

    def _kd_ckpt_extra_meta() -> dict[str, Any]:
        meta = dict(kd_extra_meta)
        if ema is not None:
            meta["ema_state_dict"] = ema.state_dict()
            meta["ema_decay"] = ema.decay
        return meta

    if offline_stream is not None:
        teacher_desc = (
            f"offline:{offline_stream.teacher}"
            f"(stride={offline_stream.stride},k={offline_stream.top_k},dir={teacher_logits_dir})"
        )
    elif vllm_teacher is not None:
        teacher_desc = f"vllm:{vllm_teacher.model}@{vllm_teacher.endpoint_url}"
    else:
        teacher_desc = args.teacher
    effective_top_k = (
        int(offline_stream.top_k)
        if (offline_logits_mode and offline_stream is not None)
        else int(args.top_k)
    )
    # Safety net: after the temperature clamps above, T != 1.0 without teacher_logZ
    # should be unreachable (offline no-logz shards clamp T -> 1.0, logz-temperature
    # mismatches clamp T -> shard logz_temperature, vllm clamps T -> 1.0, and the
    # online HF teacher computes logZ at the training temperature whenever the tail
    # bucket is active). Warn loudly if a future code path reintroduces the b1 renorm.
    if (
        use_tail_bucket
        and float(args.temperature) != 1.0
        and not offline_use_logz
        and offline_logits_mode
    ):
        print(
            f"[kd] WARNING: --tail-bucket is enabled but temperature={args.temperature} != 1.0 "
            f"without teacher_logZ (exact tail_bucket is disabled and falls back to top-K "
            f"renormalization; use --temperature 1.0 for exact residual tail-bucket KD).",
            flush=True,
        )
    print(
        f"[kd] variant={cfg.variant} teacher={teacher_desc} top_k={effective_top_k} "
        f"T={args.temperature} alpha={args.alpha}"
        f"{f'->{alpha_end}' if alpha_end >= 0.0 else ''} "
        f"tail_bucket={use_tail_bucket} kl_mode={kl_mode} "
        f"final_exit_only={args.final_exit_only} "
        f"self_distill={self_distill_weight} margin_rank={margin_rank_weight} "
        f"engram_dropout={cfg.engram_dropout} loops={loop_min}..{loop_max} "
        f"max_trained_loops={cfg.max_trained_loops} teacher_chunked={teacher_chunked} "
        f"teacher_cs={teacher_chunk_size} steps={start_step}->{total_steps} "
        f"device={device}",
        flush=True,
    )

    def _get_data_state() -> Optional[dict[str, Any]]:
        if prefetcher is not None:
            return prefetcher.state_dict()
        if hasattr(train_stream, "state_dict"):
            return train_stream.state_dict()
        return None

    student.train()
    t_log = time.perf_counter()
    tokens_since_log = 0
    real_tokens_seen = 0
    # Device-side token counters: per-step increments accumulate on-device and are
    # read back only on log/eval/checkpoint steps (kills the per-step .item() D2H sync
    # in masked/GKD KD). Host mirrors refresh at those flush points only.
    tokens_seen_t = torch.zeros((), dtype=torch.int64, device=device)
    tokens_seen_t.fill_(int(tokens_seen))
    real_tokens_seen_t = torch.zeros((), dtype=torch.int64, device=device)
    tokens_since_log_t = torch.zeros((), dtype=torch.int64, device=device)
    accum_loss = torch.zeros((), dtype=torch.float32, device=device)
    accum_kl = torch.zeros((), dtype=torch.float32, device=device)
    accum_ce = torch.zeros((), dtype=torch.float32, device=device)
    accum_z = torch.zeros((), dtype=torch.float32, device=device)
    inv_grad_accum = 1.0 / float(args.grad_accum)
    host_scaler_skips = 0
    skipped_steps = 0
    skipped_steps_t = torch.zeros((), dtype=torch.int64, device=device)
    _zero_f32 = torch.zeros((), dtype=torch.float32, device=device)
    sync_ckpt = bool(getattr(args, "sync_checkpoints", False))
    _step_takes_found_inf = "found_inf" in inspect.signature(optimizer.step).parameters

    # P1-11: split Engram vs backbone grad clipping + folded clip_coef mapping
    # (matches train.py). Inspect actual optimizer group placement for
    # engram_uni.weight so WT-P2A and base optim.py never collide on clip_coef.
    _param_group_idx: dict[int, int] = {}
    for _gi, _group in enumerate(optimizer.param_groups):
        for _p in _group["params"]:
            _param_group_idx[id(_p)] = _gi

    backbone_clip_params: list[nn.Parameter] = []
    engram_clip_params: list[nn.Parameter] = []
    split_engram_uni = bool(getattr(cfg, "engram_split_uni_optim", False))
    for raw_name, p in raw_student.named_parameters():
        if not p.requires_grad:
            continue
        clean_name = raw_name
        while clean_name.startswith(("_orig_mod.", "module.")):
            clean_name = clean_name.split(".", 1)[1]
        is_engram_param = clean_name.startswith("engram_table.")
        if is_engram_param and clean_name == "engram_table.engram_uni.weight":
            gi_uni = _param_group_idx.get(id(p))
            gname_uni = (
                str(optimizer.param_groups[gi_uni].get("name", ""))
                if gi_uni is not None
                else ""
            )
            if split_engram_uni or (gname_uni and not gname_uni.startswith("engram")):
                is_engram_param = False
        if is_engram_param:
            engram_clip_params.append(p)
        else:
            backbone_clip_params.append(p)

    _bb_gis = {_param_group_idx[id(p)] for p in backbone_clip_params if id(p) in _param_group_idx}
    _eg_gis = {_param_group_idx[id(p)] for p in engram_clip_params if id(p) in _param_group_idx}
    _use_folded_clip = isinstance(optimizer, MuonAdamW) and not (_bb_gis & _eg_gis)

    def _supports_kwarg(fn: Callable, name: str) -> bool:
        try:
            return name in inspect.signature(fn).parameters
        except (TypeError, ValueError):
            return False

    # P0-11: chunked_topk_kd_loss / triton_kd do not support TieredQuadHead's
    # head_shortlist residual; fail closed instead of silently dropping it.
    if getattr(raw_student, "head_shortlist", None) is not None:
        raise NotImplementedError(
            "TieredQuadHead (head_shortlist) is not yet supported by chunked_topk_kd_loss in "
            "train_kd.py; refusing to silently drop the head_shortlist residual."
        )

    _oec_fn = getattr(raw_student, "center_output_embeddings_", None)
    _oec_takes_skip = callable(_oec_fn) and _supports_kwarg(_oec_fn, "skip")

    # Branch 2 interface detection: LoopedTransformer.forward gains a `min_exit_r`
    # kwarg that skips dead early exits (r < r_min_sup, zero loss weight) in KD.
    # Legacy model.py lacks it; the signature guard keeps both worlds working.
    _student_supports_min_exit_r = _supports_kwarg(raw_student.forward, "min_exit_r")
    _kd_r_min_sup = max(0, int(getattr(cfg, "r_min_sup", 0)))
    has_token_masking = (
        (offline_logits_mode and bool(getattr(offline_stream, "explicit_targets", False)))
        or bool(sft_data_path)
        or on_policy_gkd
    )

    # P0-9: keep persistent .grad buffers under Inductor CUDA graphs together
    # with grad accumulation (set_to_none=True frees buffers a captured graph
    # still references across micro-steps).
    kd_keep_grads = bool(use_inductor_cudagraphs and args.grad_accum > 1)

    try:
        step = start_step
        if gkd_budget_mode and on_policy_gkd and gkd_real_tokens_total >= int(args.max_tokens):
            total_steps = start_step
            kd_extra_meta["total_steps"] = int(total_steps)
        while step < total_steps:
            step += 1
            lr_mult = get_lr_multiplier(
                args.lr_schedule, step - 1, lr_total_steps, warmup_steps, decay_steps, args.min_lr_ratio
            )
            for group in optimizer.param_groups:
                group["lr"] = float(group.get("base_lr", args.lr)) * lr_mult

            optimizer.zero_grad(set_to_none=not kd_keep_grads)
            accum_loss.zero_()
            accum_kl.zero_()
            accum_ce.zero_()
            accum_z.zero_()
            if cfg.is_looped:
                step_num_loops: Optional[int] = (
                    random.randint(loop_min, loop_max) if loop_max > loop_min else loop_min
                )
            else:
                step_num_loops = None

            step_alpha = _compute_step_alpha(args.alpha, alpha_end, step, total_steps)
            step_real_tokens_t = (
                torch.zeros((), dtype=torch.int64, device=device) if has_token_masking else None
            )
            use_token_weighted_accum = (args.grad_accum > 1) and has_token_masking
            prefetched_mbs: Optional[list[Any]] = None
            micro_ce_weights: Optional[list[torch.Tensor]] = None
            micro_kl_weights: Optional[list[torch.Tensor]] = None
            if use_token_weighted_accum:
                ce_counts: list[torch.Tensor] = []
                kl_counts: list[torch.Tensor] = []
                if on_policy_gkd:
                    assert isinstance(train_stream, GKDPromptStream)
                    prefetched_mbs = []
                    for _ in range(args.grad_accum):
                        prompt_batch = train_stream.next_prompt_batch(args.batch_size)
                        use_on_pol_mb = (gkd_on_policy_frac >= 1.0) or (
                            gkd_on_policy_frac > 0.0 and random.random() < gkd_on_policy_frac
                        )
                        rollout_loops = (
                            gkd_student_loops if gkd_student_loops > 0 else step_num_loops
                        )
                        x_g, y_g, km_g = generate_on_policy_gkd_batch(
                            raw_student,
                            prompt_batch,
                            seq_len=args.seq_len,
                            max_new_tokens=gkd_max_new_tokens,
                            temperature=gkd_temperature,
                            top_p=gkd_top_p,
                            num_loops=rollout_loops,
                            device=device,
                            pad_token_id=gkd_pad_id,
                            eos_token_ids=gkd_eos_ids,
                            autocast_ctx=autocast_ctx,
                            on_policy=use_on_pol_mb,
                        )
                        prefetched_mbs.append((x_g, y_g, km_g))
                        n_kl_mb = km_g.sum().to(torch.float32)
                        n_ce_mb = (y_g != -100).sum().to(torch.float32)
                        ce_counts.append(n_ce_mb)
                        kl_counts.append(n_kl_mb)
                else:
                    prefetched_mbs = [_next_mb() for _ in range(args.grad_accum)]
                    for mb_item in prefetched_mbs:
                        if offline_logits_mode:
                            y_mb = mb_item[1]
                            km_mb = mb_item[4]
                            ce_valid_mb = y_mb != -100
                            n_ce_mb = ce_valid_mb.sum().to(torch.float32)
                            n_kl_mb = (
                                (ce_valid_mb & km_mb).sum().to(torch.float32)
                                if km_mb is not None
                                else n_ce_mb
                            )
                        else:
                            y_mb = mb_item[1]
                            n_ce_mb = (y_mb != -100).sum().to(torch.float32)
                            n_kl_mb = n_ce_mb
                        ce_counts.append(n_ce_mb)
                        kl_counts.append(n_kl_mb)
                step_ce_total = torch.stack(ce_counts).sum().clamp(min=1.0)
                step_kl_total = torch.stack(kl_counts).sum().clamp(min=1.0)
                micro_ce_weights = [c / step_ce_total for c in ce_counts]
                micro_kl_weights = [c / step_kl_total for c in kl_counts]
                if step_real_tokens_t is not None:
                    step_real_tokens_t = (
                        torch.stack(kl_counts).sum().to(torch.int64)
                        if on_policy_gkd
                        else torch.stack(ce_counts).sum().to(torch.int64)
                    )

            ema_buf_snap = (
                _snapshot_engram_ema_buffers(raw_student) if kd_update_engram_ema else None
            )

            for mb_idx in range(args.grad_accum):
                kl_mask: Optional[torch.Tensor] = None
                teacher_logZ: Optional[torch.Tensor] = None
                if offline_logits_mode:
                    batch_items = (
                        prefetched_mbs[mb_idx]
                        if prefetched_mbs is not None
                        else _next_mb()
                    )
                    if len(batch_items) == 6:
                        x, y, topk_idx, topk_logits, kl_mask, raw_logz = batch_items
                        if offline_compact_stride2:
                            # Compact stride-2 shards store logits only at even
                            # positions (B, ceil(T/2), K). Expand to the full-T layout
                            # on-device right after the (halved) H2D copy so the KD loss
                            # sees exactly the same tensors as a non-compact stride-2
                            # shard (odd slots zero; kl_mask is already False there).
                            topk_idx, topk_logits, raw_logz = _expand_compact_stride2(
                                topk_idx, topk_logits, raw_logz, int(x.shape[1])
                            )
                        # Offline shards store full-vocab log-probabilities at T=1.0 and
                        # relative logZ_T = logsumexp((z - lse_1) / T); only pass teacher_logZ
                        # when T != 1.0 and shard logz_temperature matches args.temperature.
                        if (
                            raw_logz is not None
                            and offline_use_logz
                            and float(args.temperature) != 1.0
                        ):
                            teacher_logZ = raw_logz
                    else:
                        x, y, topk_idx, topk_logits, kl_mask = batch_items
                        raw_logz = None
                        if offline_compact_stride2:
                            topk_idx, topk_logits, raw_logz = _expand_compact_stride2(
                                topk_idx, topk_logits, None, int(x.shape[1])
                            )
                    if step_real_tokens_t is not None and prefetched_mbs is None:
                        step_real_tokens_t = step_real_tokens_t + (y != -100).sum().to(torch.int64)
                elif on_policy_gkd:
                    if prefetched_mbs is not None:
                        x, y, kl_mask = prefetched_mbs[mb_idx]
                    else:
                        assert isinstance(train_stream, GKDPromptStream)
                        prompt_batch = train_stream.next_prompt_batch(args.batch_size)
                        use_on_pol_mb = (gkd_on_policy_frac >= 1.0) or (
                            gkd_on_policy_frac > 0.0 and random.random() < gkd_on_policy_frac
                        )
                        rollout_loops = (
                            gkd_student_loops if gkd_student_loops > 0 else step_num_loops
                        )
                        x, y, kl_mask = generate_on_policy_gkd_batch(
                            raw_student,
                            prompt_batch,
                            seq_len=args.seq_len,
                            max_new_tokens=gkd_max_new_tokens,
                            temperature=gkd_temperature,
                            top_p=gkd_top_p,
                            num_loops=rollout_loops,
                            device=device,
                            pad_token_id=gkd_pad_id,
                            eos_token_ids=gkd_eos_ids,
                            autocast_ctx=autocast_ctx,
                            on_policy=use_on_pol_mb,
                        )
                        if step_real_tokens_t is not None:
                            step_real_tokens_t = step_real_tokens_t + kl_mask.sum().to(torch.int64)
                    if vllm_teacher is not None:
                        topk_idx, topk_logits = vllm_teacher.extract_topk(
                            x, top_k=args.top_k, targets=y
                        )
                    else:
                        assert teacher is not None
                        if use_tail_bucket:
                            topk_idx, topk_logits, teacher_logZ = extract_teacher_topk(
                                teacher,
                                x,
                                top_k=args.top_k,
                                chunk_size=teacher_chunk_size,
                                autocast_ctx=teacher_autocast_ctx,
                                return_logsumexp=True,
                                logsumexp_temperature=float(args.temperature),
                            )
                        else:
                            topk_idx, topk_logits = extract_teacher_topk(
                                teacher,
                                x,
                                top_k=args.top_k,
                                chunk_size=teacher_chunk_size,
                                autocast_ctx=teacher_autocast_ctx,
                            )
                else:
                    x, y = (
                        prefetched_mbs[mb_idx]
                        if prefetched_mbs is not None
                        else _next_mb()
                    )
                    if step_real_tokens_t is not None and prefetched_mbs is None:
                        step_real_tokens_t = step_real_tokens_t + (y != -100).sum().to(torch.int64)
                    if vllm_teacher is not None:
                        topk_idx, topk_logits = vllm_teacher.extract_topk(
                            x, top_k=args.top_k, targets=y
                        )
                    else:
                        assert teacher is not None
                        # P2 (swarm post #6 gap b): compute the teacher logZ at the
                        # TRAINING temperature whenever the tail bucket is active, so
                        # online KD at T != 1.0 keeps the exact residual tail bucket.
                        # Previously logZ was only computed at T == 1.0, so the online
                        # default T=2.0 silently ran biased top-K renormalization.
                        need_lse = use_tail_bucket
                        if need_lse:
                            topk_idx, topk_logits, teacher_logZ = extract_teacher_topk(
                                teacher,
                                x,
                                top_k=args.top_k,
                                chunk_size=teacher_chunk_size,
                                autocast_ctx=teacher_autocast_ctx,
                                return_logsumexp=True,
                                logsumexp_temperature=float(args.temperature),
                            )
                        else:
                            topk_idx, topk_logits = extract_teacher_topk(
                                teacher,
                                x,
                                top_k=args.top_k,
                                chunk_size=teacher_chunk_size,
                                autocast_ctx=teacher_autocast_ctx,
                            )

                if use_inductor_cudagraphs:
                    torch.compiler.cudagraph_mark_step_begin()

                want_all_exits = (
                    (not args.final_exit_only)
                    or self_distill_weight > 0.0
                    or margin_rank_weight > 0.0
                )
                student_vocab_bias = getattr(raw_student, "vocab_bias", None)
                mb_ce_w: float | torch.Tensor = (
                    micro_ce_weights[mb_idx] if micro_ce_weights is not None else inv_grad_accum
                )
                mb_kl_w: float | torch.Tensor = (
                    micro_kl_weights[mb_idx] if micro_kl_weights is not None else inv_grad_accum
                )
                with autocast_ctx():
                    # Dead-exit skip (Branch 2 `min_exit_r` interface): when neither
                    # self-distillation nor margin-rank consumes the early exits, exits
                    # with r < r_min_sup carry zero loss weight and can be skipped
                    # entirely. Guarded by the signature check above so legacy model.py
                    # (no min_exit_r kwarg) keeps the full-compute path unchanged.
                    min_exit_kw: dict[str, Any] = {}
                    if (
                        _student_supports_min_exit_r
                        and want_all_exits
                        and self_distill_weight == 0.0
                        and margin_rank_weight == 0.0
                        and _kd_r_min_sup > 0
                    ):
                        # P1-9: the model rejects min_exit_r >= R, so clamp to the
                        # CURRENT loop count (R=1 must never crash). Also mirror
                        # the model's non-zero-weight guard host-side: when
                        # cur_r <= r_min_sup the r_min_sup zeroing does not apply
                        # and early exits may carry real weight, so only skip
                        # exits whose weight is exactly 0.
                        cur_r = (
                            int(step_num_loops)
                            if step_num_loops is not None
                            else int(cfg.default_num_loops)
                        )
                        eff_min_exit_r = min(_kd_r_min_sup, max(0, cur_r - 1))
                        if eff_min_exit_r > 0:
                            try:
                                ew_cur = raw_student._get_exit_weights(cur_r)
                                m = 0
                                while m < eff_min_exit_r and float(ew_cur[m]) == 0.0:
                                    m += 1
                                eff_min_exit_r = m
                            except Exception:
                                eff_min_exit_r = 0
                        if eff_min_exit_r > 0:
                            min_exit_kw["min_exit_r"] = eff_min_exit_r
                    out = student(
                        x,
                        targets=None,
                        num_loops=step_num_loops,
                        return_logits=False,
                        return_exit_hiddens=want_all_exits,
                        return_final_hidden=not want_all_exits,
                        **min_exit_kw,
                    )
                    if want_all_exits:
                        h_exits = out.exit_hiddens
                        assert h_exits is not None and len(h_exits) >= 1
                        q_exits = out.exit_quad_hiddens
                        # A Branch-2 model honoring min_exit_r returns a SHORTENED exit
                        # list (exits r < min_exit_r skipped, order preserved). Detect the
                        # shrink and remap the exit-index -> r mapping so exit weights
                        # stay aligned (exit i corresponds to r = exit_r_offset + i).
                        exit_r_offset = 0
                        if min_exit_kw:
                            n_loops_expected = (
                                int(step_num_loops)
                                if step_num_loops is not None
                                else int(cfg.default_num_loops)
                            )
                            if len(h_exits) < n_loops_expected:
                                exit_r_offset = n_loops_expected - len(h_exits)
                    else:
                        assert out.final_hidden is not None
                        h_exits = [out.final_hidden]
                        q_exits = [out.final_quad_hidden] if out.final_quad_hidden is not None else None
                        exit_r_offset = 0

                    # Quad-RBF head: pass quad embeddings + c_det to the KD loss so
                    # the student logits include c_det * <q, w_v^2 - mean(w^2)>.
                    # weight_h2 stays None: the fused Triton KD path rebuilds w2 on
                    # the fly from the streamed W tiles + the tiny [D] w2_mean vector
                    # (no [V, D] materialization or autograd graph); the chunked
                    # fallback materializes it inside chunked_topk_kd_loss.
                    student_quad_w2 = None
                    student_quad_c = None
                    if q_exits is not None and len(q_exits) == len(h_exits):
                        if getattr(raw_student, "quad_c_det", None) is not None:
                            # Bounded read (matches model._project_logits_from_emb):
                            # a drifted legacy Stage 1 raw value (e.g. 3.90) must not
                            # scale the KD logits with an unbounded c_det.
                            student_quad_c = raw_student._bounded_c_det(torch.float32)
                        else:
                            q_exits = None
                    else:
                        q_exits = None

                    if args.final_exit_only or len(h_exits) == 1:
                        exits_to_use = [h_exits[-1]]
                        q_to_use = [q_exits[-1]] if q_exits is not None else [None]
                        weights = [1.0]
                    else:
                        exits_to_use = h_exits
                        q_to_use = q_exits if q_exits is not None else [None] * len(h_exits)
                        # Remap for a shortened (min_exit_r-skipped) exit list: exit i is
                        # loop r = exit_r_offset + i, so slice the full weight vector
                        # (the skipped head entries are zero-weight under r_min_sup, so
                        # the slice keeps the same normalization as the full vector).
                        all_weights = raw_student._get_exit_weights(exit_r_offset + len(h_exits))
                        weights = all_weights[exit_r_offset:]

                    step_total_scaled = None
                    step_kl = torch.zeros((), dtype=torch.float32, device=device)
                    step_ce = torch.zeros((), dtype=torch.float32, device=device)
                    step_z = torch.zeros((), dtype=torch.float32, device=device)
                    final_ce_for_margin: Optional[torch.Tensor] = None
                    # Skip exits whose weight is exactly 0 (e.g. r_min_sup>0 zeroes the
                    # first r_min_sup exit weights): their loss contributes nothing and
                    # 0 * NaN/Inf would poison the accumulated total. `weights` are
                    # Python floats from `_get_exit_weights`, so `float(w)` here is a
                    # host-side comparison with NO device->host sync.
                    active_exits = [
                        i for i, w in enumerate(weights) if float(w) != 0.0
                    ] or list(range(len(weights)))
                    if len(active_exits) > 1:
                        # Pass 2: batch all active exits through the multi-exit KD entry
                        # point (shared host-side prep; on CUDA+Triton the fused
                        # L2-streaming kernels launch once per exit with W streamed
                        # through L2 per pass). Numerically identical to the per-exit
                        # loop below.
                        h_stack = torch.stack([exits_to_use[i] for i in active_exits])
                        if q_exits is not None and all(q_to_use[i] is not None for i in active_exits):
                            q_stack = torch.stack([q_to_use[i] for i in active_exits])
                        else:
                            q_stack = None
                        tot_all, kl_all, ce_all = chunked_topk_kd_loss_multi(
                            h_stack,
                            raw_student.tok_emb.weight,
                            topk_idx,
                            topk_logits,
                            targets=y,
                            temperature=args.temperature,
                            alpha=step_alpha,
                            chunk_size=args.ce_chunk_size,
                            kl_mask=kl_mask,
                            tail_bucket=use_tail_bucket,
                            teacher_logZ=teacher_logZ,
                            kl_mode=kl_mode,
                            skew_alpha=skew_alpha,
                            backend=kd_backend,
                            bias=student_vocab_bias,
                            quad_embs=q_stack,
                            weight_h2=student_quad_w2,
                            c_det=student_quad_c,
                            z_loss_weight=z_loss_weight,
                            uniform_tail_bwd=bool(getattr(args, "kd_uniform_tail_bwd", False)),
                            abkd_alpha=abkd_alpha,
                            abkd_beta=abkd_beta,
                        )
                        for pos, idx_e in enumerate(active_exits):
                            w_r = weights[idx_e]
                            tot_r, kl_r, ce_r = tot_all[pos], kl_all[pos], ce_all[pos]
                            # z-loss rides in tot_r at full weight; recover it exactly
                            # (tot = alpha*kl + (1-alpha)*ce + z by construction) so the
                            # token-weighted branch below does not silently drop it.
                            z_r = tot_r - (step_alpha * kl_r + (1.0 - step_alpha) * ce_r)
                            if idx_e == len(exits_to_use) - 1:
                                final_ce_for_margin = ce_r
                            if use_token_weighted_accum and offline_logits_mode:
                                exit_scaled = w_r * (
                                    step_alpha * kl_r * mb_kl_w + (1.0 - step_alpha) * ce_r * mb_ce_w
                                    + z_r * mb_ce_w
                                )
                            else:
                                exit_scaled = (w_r * tot_r) * mb_ce_w
                            step_total_scaled = (
                                exit_scaled
                                if step_total_scaled is None
                                else (step_total_scaled + exit_scaled)
                            )
                            step_kl.add_(kl_r.detach().float(), alpha=w_r)
                            step_ce.add_(ce_r.detach().float(), alpha=w_r)
                            step_z.add_(z_r.detach().float(), alpha=w_r)
                    else:
                        for idx_e in active_exits:
                            h_emb_r = exits_to_use[idx_e]
                            q_emb_r = q_to_use[idx_e]
                            w_r = weights[idx_e]
                            tot_r, kl_r, ce_r = chunked_topk_kd_loss(
                                h_emb_r,
                                raw_student.tok_emb.weight,
                                topk_idx,
                                topk_logits,
                                targets=y,
                                temperature=args.temperature,
                                alpha=step_alpha,
                                chunk_size=args.ce_chunk_size,
                                kl_mask=kl_mask,
                                tail_bucket=use_tail_bucket,
                                teacher_logZ=teacher_logZ,
                                kl_mode=kl_mode,
                                skew_alpha=skew_alpha,
                                backend=kd_backend,
                                bias=student_vocab_bias,
                                quad_emb=q_emb_r,
                                weight_h2=student_quad_w2,
                                c_det=student_quad_c,
                                z_loss_weight=z_loss_weight,
                                uniform_tail_bwd=bool(getattr(args, "kd_uniform_tail_bwd", False)),
                                abkd_alpha=abkd_alpha,
                                abkd_beta=abkd_beta,
                            )
                            # z-loss rides in tot_r at full weight; recover it exactly
                            # (tot = alpha*kl + (1-alpha)*ce + z by construction) so the
                            # token-weighted branch below does not silently drop it.
                            z_r = tot_r - (step_alpha * kl_r + (1.0 - step_alpha) * ce_r)
                            if idx_e == len(exits_to_use) - 1:
                                final_ce_for_margin = ce_r
                            if use_token_weighted_accum and offline_logits_mode:
                                exit_scaled = w_r * (
                                    step_alpha * kl_r * mb_kl_w + (1.0 - step_alpha) * ce_r * mb_ce_w
                                    + z_r * mb_ce_w
                                )
                            else:
                                exit_scaled = (w_r * tot_r) * mb_ce_w
                            step_total_scaled = (
                                exit_scaled
                                if step_total_scaled is None
                                else (step_total_scaled + exit_scaled)
                            )
                            step_kl.add_(kl_r.detach().float(), alpha=w_r)
                            step_ce.add_(ce_r.detach().float(), alpha=w_r)
                            step_z.add_(z_r.detach().float(), alpha=w_r)

                    assert step_total_scaled is not None

                    # B4: optional stop-grad self-distillation from exit R to intermediate exits r < R
                    if self_distill_weight > 0.0 and len(h_exits) > 1:
                        # P0 fix (Quad-RBF head): the self-distill teacher top-K and the
                        # early-exit student logits must include the same c_det * <q, w2>
                        # term as the main KD loss whenever the quad head is active.
                        self_idx, self_lp = _extract_student_topk_logprobs(
                            h_exits[-1],
                            raw_student.tok_emb.weight,
                            top_k=self_distill_top_k,
                            chunk_size=args.ce_chunk_size,
                            vocab_bias=student_vocab_bias,
                            quad_emb=(q_exits[-1] if q_exits is not None else None),
                            c_det=student_quad_c,
                        )
                        n_early = len(h_exits) - 1
                        # P2-24: push all early exits through the multi-exit KD
                        # entry point (shared host-side prep; one call instead of
                        # an E-1 Python loop over chunked_topk_kd_loss).
                        early_h = torch.stack(list(h_exits[:-1]))
                        early_q = (
                            torch.stack(list(q_exits[:-1]))
                            if q_exits is not None
                            else None
                        )
                        _, sd_kl_all, _ = chunked_topk_kd_loss_multi(
                            early_h,
                            raw_student.tok_emb.weight,
                            self_idx,
                            self_lp,
                            targets=y,
                            temperature=self_distill_temp,
                            alpha=1.0,
                            chunk_size=args.ce_chunk_size,
                            tail_bucket=(self_distill_temp == 1.0),
                            backend=kd_backend,
                            bias=student_vocab_bias,
                            quad_embs=early_q,
                            weight_h2=student_quad_w2,
                            c_det=student_quad_c,
                            uniform_tail_bwd=bool(getattr(args, "kd_uniform_tail_bwd", False)),
                        )
                        sd_sum = sd_kl_all.sum()
                        step_total_scaled = step_total_scaled + (
                            self_distill_weight * (sd_sum / float(n_early)) * mb_ce_w
                        )

                    # B4: optional detached monotonic margin-rank loss relu(m - (s_R - stop_grad(s_r)))
                    # where s_r = -ce_r, so m - (s_R - stop_grad(s_r)) = m + ce_R - stop_grad(ce_r).
                    if margin_rank_weight > 0.0 and len(h_exits) > 1:
                        # P0 fix (Quad-RBF head): use the Quad-RBF CE variant so ce_R and
                        # the detached ce_r both include c_det * <q, w2> whenever the quad
                        # head is active (previously the term was silently omitted).
                        use_quad_mr = (
                            bool(getattr(cfg, "use_quad_rbf_head", False))
                            and q_exits is not None
                            and student_quad_c is not None
                        )
                        if final_ce_for_margin is None or step_alpha >= 1.0:
                            if use_quad_mr:
                                ce_R = chunked_quad_rbf_cross_entropy(
                                    h_exits[-1],
                                    q_exits[-1],
                                    raw_student.tok_emb.weight,
                                    y,
                                    chunk_size=args.ce_chunk_size,
                                    backend=args.ce_backend,
                                    bias=student_vocab_bias,
                                    c_det=student_quad_c,
                                )
                            else:
                                ce_R = chunked_linear_cross_entropy(
                                    h_exits[-1],
                                    raw_student.tok_emb.weight,
                                    y,
                                    chunk_size=args.ce_chunk_size,
                                    backend=args.ce_backend,
                                    bias=student_vocab_bias,
                                )
                        else:
                            ce_R = final_ce_for_margin
                        n_early = len(h_exits) - 1
                        mr_sum = torch.zeros((), dtype=torch.float32, device=device)
                        det_vocab_bias = (
                            student_vocab_bias.detach()
                            if student_vocab_bias is not None
                            else None
                        )
                        for e_idx, h_emb_early in enumerate(h_exits[:-1]):
                            with torch.no_grad():
                                if use_quad_mr:
                                    ce_r_det = chunked_quad_rbf_cross_entropy(
                                        h_emb_early.detach(),
                                        q_exits[e_idx].detach(),
                                        raw_student.tok_emb.weight.detach(),
                                        y,
                                        chunk_size=args.ce_chunk_size,
                                        backend=args.ce_backend,
                                        bias=det_vocab_bias,
                                        c_det=student_quad_c.detach(),
                                    )
                                else:
                                    ce_r_det = chunked_linear_cross_entropy(
                                        h_emb_early.detach(),
                                        raw_student.tok_emb.weight.detach(),
                                        y,
                                        chunk_size=args.ce_chunk_size,
                                        backend=args.ce_backend,
                                        bias=det_vocab_bias,
                                    )
                            mr_sum = mr_sum + F.relu(margin_rank_margin + ce_R - ce_r_det)
                        step_total_scaled = step_total_scaled + (
                            margin_rank_weight * (mr_sum / float(n_early)) * mb_ce_w
                        )

                    loss_scaled = step_total_scaled

                if scaler.is_enabled():
                    scaler.scale(loss_scaled).backward()
                else:
                    loss_scaled.backward()

                accum_loss.add_(loss_scaled.detach().float())
                accum_kl.add_(step_kl * mb_kl_w)
                accum_ce.add_(step_ce * mb_ce_w)
                accum_z.add_(step_z * mb_ce_w)

            grad_norm_t: Optional[torch.Tensor] = None
            engram_grad_norm_t: Optional[torch.Tensor] = None
            step_skipped = False
            step_nonfinite: Optional[torch.Tensor] = None
            # P1-11: split Engram vs backbone grad norms via single combined_grad_norms
            # call + cross-group finiteness mask + folded clip_coef into MuonAdamW.
            device_side_skip = _step_takes_found_inf and not scaler.is_enabled()
            if args.grad_clip > 0:
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                clip_groups = [
                    g for g in (backbone_clip_params, engram_clip_params) if g
                ]
                if clip_groups:
                    norms = combined_grad_norms(clip_groups, device)
                    finite = torch.isfinite(torch.stack([n.float() for n in norms])).all()
                    step_nonfinite = ~finite
                    for params, total_norm in zip(clip_groups, norms):
                        clip_coef = args.grad_clip / (total_norm + 1e-6)
                        clip_coef_clamped = torch.clamp(clip_coef, max=1.0)
                        clip_coef_clamped = torch.where(
                            finite,
                            clip_coef_clamped,
                            torch.zeros_like(clip_coef_clamped),
                        )
                        dense_grads = [
                            p.grad
                            for p in params
                            if p.grad is not None and not p.grad.is_sparse
                        ]
                        if _use_folded_clip:
                            for p in params:
                                gi = _param_group_idx.get(id(p))
                                if gi is not None:
                                    optimizer.param_groups[gi]["clip_coef"] = clip_coef_clamped
                        else:
                            if dense_grads:
                                torch._foreach_mul_(dense_grads, clip_coef_clamped)
                            for p in params:
                                if p.grad is not None and p.grad.is_sparse:
                                    p.grad = p.grad.coalesce()
                                    p.grad.values().mul_(clip_coef_clamped)
                        if not device_side_skip:
                            not_finite = ~finite
                            for g in dense_grads:
                                g.masked_fill_(not_finite, 0.0)
                            for p in params:
                                if p.grad is not None and p.grad.is_sparse:
                                    p.grad = p.grad.coalesce()
                                    p.grad.values().masked_fill_(not_finite, 0.0)
                    if backbone_clip_params:
                        grad_norm_t = norms[0]
                    if engram_clip_params:
                        engram_grad_norm_t = norms[-1] if backbone_clip_params else norms[0]
            elif not scaler.is_enabled():
                norm_groups = [
                    g for g in (backbone_clip_params, engram_clip_params) if g
                ]
                if norm_groups:
                    norms = combined_grad_norms(norm_groups, device)
                    finite = torch.isfinite(torch.stack([n.float() for n in norms])).all()
                    step_nonfinite = ~finite
                    if not device_side_skip:
                        not_finite = ~finite
                        for params in norm_groups:
                            for p in params:
                                if p.grad is None:
                                    continue
                                if p.grad.is_sparse:
                                    p.grad = p.grad.coalesce()
                                    p.grad.values().masked_fill_(not_finite, 0.0)
                                else:
                                    p.grad.masked_fill_(not_finite, 0.0)
                    if backbone_clip_params:
                        grad_norm_t = norms[0]
                    if engram_clip_params:
                        engram_grad_norm_t = norms[-1] if backbone_clip_params else norms[0]

            is_log_step = (
                (args.log_every > 0 and step % args.log_every == 0)
                or step == start_step + 1
                or step == total_steps
            )
            cached_log_vals: Optional[tuple[float, float, float, float]] = None
            cached_grad_norm: Optional[float] = None
            cached_engram_grad_norm: Optional[float] = None
            scaler_scale_decreased = False
            if scaler.is_enabled():
                scale_before = float(scaler.get_scale())
                scaler.step(optimizer)
                scaler.update()
                scaler_scale_decreased = float(scaler.get_scale()) < scale_before
                if scaler_scale_decreased:
                    host_scaler_skips += 1
                    skipped_steps += 1
                    step_skipped = True
            else:
                # P1-11 / Wave 4 #18: count EVERY non-finite step on-device (both
                # log and non-log steps, zero host syncs on non-log steps) so we
                # never suffer a 90% skip blindspot.
                if step_nonfinite is not None:
                    skipped_steps_t.add_(step_nonfinite.to(dtype=torch.int64))
                if grad_norm_t is not None or engram_grad_norm_t is not None:
                    if is_log_step:
                        # Fuse grad_norm finiteness check and loss readout into a single D2H sync.
                        gn_src = (
                            grad_norm_t.detach().float()
                            if grad_norm_t is not None
                            else _zero_f32
                        )
                        egn_src = (
                            engram_grad_norm_t.detach().float()
                            if engram_grad_norm_t is not None
                            else _zero_f32
                        )
                        l_v, kl_v, ce_v, z_v, gn_v, egn_v = torch.stack(
                            (accum_loss, accum_kl, accum_ce, accum_z, gn_src, egn_src)
                        ).tolist()
                        cached_log_vals = (float(l_v), float(kl_v), float(ce_v), float(z_v))
                        if grad_norm_t is not None:
                            cached_grad_norm = float(gn_v)
                        if engram_grad_norm_t is not None:
                            cached_engram_grad_norm = float(egn_v)
                        is_finite_grad = math.isfinite(float(gn_v)) and math.isfinite(float(egn_v))
                        if not is_finite_grad:
                            step_skipped = True
                            optimizer.zero_grad(set_to_none=not kd_keep_grads)
                            print(
                                f"[kd] warning: non-finite grad_norm at step {step}; "
                                f"skipping optimizer step (gn={gn_v}, engram_gn={egn_v})",
                                flush=True,
                            )
                        else:
                            if _step_takes_found_inf:
                                optimizer.step(found_inf=step_nonfinite)
                            else:
                                optimizer.step()
                    elif _step_takes_found_inf:
                        # MuonAdamW.step(found_inf=...) gates the whole step device-side
                        # (momentum, weight decay, update), so the per-grad NaN cleaning
                        # here is redundant: the optimizer is the single cleaning point.
                        # Hand the flag straight through, zero syncs.
                        optimizer.step(found_inf=step_nonfinite)
                    else:
                        # P0-9: legacy optimizers (no found_inf) clean non-finite grads
                        # DEVICE-SIDE and step unconditionally.
                        if step_nonfinite is not None:
                            _clean_nonfinite_grads_(student, step_nonfinite.to(dtype=torch.bool))
                        optimizer.step()
                else:
                    optimizer.step()

            # P1-11 / P2-21: unconditionally scrub transient clip_coef post-step
            # (including on GradScaler or host-observed skips) so it never leaks
            # into optimizer.state_dict() or replays on resume.
            for group in optimizer.param_groups:
                group.pop("clip_coef", None)

            # P1-04: when --kd-update-engram-ema is opted in, restore pre-step
            # Engram EMA buffers on skipped steps (host-observed or device-side).
            if ema_buf_snap is not None:
                if step_skipped or scaler_scale_decreased:
                    _restore_engram_ema_buffers(raw_student, ema_buf_snap)
                elif step_nonfinite is not None:
                    _restore_engram_ema_buffers(
                        raw_student, ema_buf_snap, skip_mask=step_nonfinite
                    )

            # Quad-RBF guardrail: project the raw quad_c_det parameter back into
            # the gradient-live open interval after every non-skipped optimizer
            # step (device-side, no host sync). Pass step_nonfinite so device-side
            # skipped steps leave raw quad_c_det untouched.
            if not step_skipped and getattr(raw_student, "quad_c_det", None) is not None:
                if step_nonfinite is not None:
                    raw_student.project_quad_c_det_(skip=step_nonfinite)
                else:
                    raw_student.project_quad_c_det_()

            # P0-5: Output Embedding Centering (arXiv:2601.02031) after every
            # non-skipped optimizer step, before FP8 weight refresh and EMA update.
            if not step_skipped and not scaler_scale_decreased and bool(getattr(cfg, "use_oec", False)):
                if hasattr(raw_student, "center_output_embeddings_"):
                    if _oec_takes_skip:
                        raw_student.center_output_embeddings_(skip=step_nonfinite)
                    else:
                        raw_student.center_output_embeddings_()

            # P0-2: refresh cached FP8/MXFP8 weights after every non-skipped
            # optimizer step (after the quad_c_det projection so caches never go
            # stale). Device-side found_inf skips re-quantize unchanged weights
            # (idempotent); host-observed skips are excluded.
            if args.fp8 and not step_skipped and not scaler_scale_decreased:
                refresh_fp8_weights(student)

            # FP32 EMA shadow update, AFTER the quad_c_det projection so the
            # shadow averages the projected values.
            if ema is not None and not step_skipped and not scaler_scale_decreased:
                ema._step_nonfinite = step_nonfinite
                ema.update(raw_student)
                ema._step_nonfinite = None

            # Accumulate this step's token increment on-device (zero host syncs).
            if has_token_masking and step_real_tokens_t is not None:
                tokens_seen_t += step_real_tokens_t
                real_tokens_seen_t += step_real_tokens_t
                tokens_since_log_t += step_real_tokens_t
            else:
                tokens_seen_t += int(tokens_per_step)
                tokens_since_log_t += int(tokens_per_step)
            # Flush the host mirrors only where the host actually consumes them (log,
            # eval, checkpoint, final step): one fused D2H read per flush point.
            eval_step_now = (args.eval_every > 0 and step % args.eval_every == 0) or step == total_steps
            save_step_now = args.save_every > 0 and step % args.save_every == 0
            if is_log_step or eval_step_now or save_step_now:
                ts_v, rs_v, sl_v, sk_v = torch.stack(
                    (tokens_seen_t, real_tokens_seen_t, tokens_since_log_t, skipped_steps_t)
                ).tolist()
                tokens_seen = int(ts_v)
                real_tokens_seen = int(rs_v)
                tokens_since_log = int(sl_v)
                skipped_steps = host_scaler_skips + int(sk_v)

            if is_log_step:
                if cached_log_vals is not None:
                    loss_val, kl_val, ce_val, z_val = cached_log_vals
                else:
                    loss_val, kl_val, ce_val, z_val = torch.stack(
                        (accum_loss, accum_kl, accum_ce, accum_z)
                    ).tolist()
                loss_history.append(float(loss_val))
                dt = max(1e-6, time.perf_counter() - t_log)
                tok_s = tokens_since_log / dt
                cur_lr = optimizer.param_groups[0]["lr"]
                rec = {
                    "step": step,
                    "tokens_seen": tokens_seen,
                    "kd_loss": round(float(loss_val), 4),
                    "kl_loss": round(float(kl_val), 4),
                    "ce_loss": round(float(ce_val), 4),
                    "z_loss": round(float(z_val), 6),
                    "z_loss_weight": z_loss_weight,
                    "num_loops": step_num_loops if step_num_loops is not None else 1,
                    "lr": cur_lr,
                    "tok_s": round(tok_s, 1),
                    "skipped_steps": skipped_steps,
                }
                if cached_grad_norm is not None and math.isfinite(cached_grad_norm):
                    rec["grad_norm"] = round(cached_grad_norm, 4)
                if cached_engram_grad_norm is not None and math.isfinite(cached_engram_grad_norm):
                    rec["engram_grad_norm"] = round(cached_engram_grad_norm, 4)
                if has_token_masking:
                    rec["real_tokens_seen"] = real_tokens_seen
                if step_skipped:
                    rec["step_skipped"] = True
                print(
                    f"[kd] step {step:6d}/{total_steps} | tok {tokens_seen:11,d} | "
                    f"loss {loss_val:.4f} (kl {kl_val:.4f}, ce {ce_val:.4f}, z {z_val:.6f}) | "
                    f"lr {cur_lr:.2e} | {tok_s:,.0f} tok/s",
                    flush=True,
                )
                with metrics_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                t_log = time.perf_counter()
                tokens_since_log = 0
                tokens_since_log_t.zero_()

            best_improved = False
            if (args.eval_every > 0 and step % args.eval_every == 0) or step == total_steps:
                if val_batches:
                    val_loss, val_ppl = evaluate_val(student, val_batches, device, autocast_ctx)
                    last_val_ppl = val_ppl
                    print(
                        f"[kd-eval] step {step:6d} | val_loss {val_loss:.4f} | val_ppl {val_ppl:.2f}",
                        flush=True,
                    )
                    with metrics_path.open("a", encoding="utf-8") as f:
                        f.write(
                            json.dumps(
                                {
                                    "step": step,
                                    "tokens_seen": tokens_seen,
                                    "val_loss": round(val_loss, 4),
                                    "val_ppl": round(val_ppl, 2),
                                }
                            )
                            + "\n"
                        )
                    if ema is not None and bool(getattr(args, "ema_eval", False)):
                        with ema.applied(raw_student):
                            ema_val_loss, ema_val_ppl = evaluate_val(
                                student, val_batches, device, autocast_ctx
                            )
                        print(
                            f"[kd-eval-ema] step {step:6d} | val_loss_ema {ema_val_loss:.4f} | "
                            f"val_ppl_ema {ema_val_ppl:.2f}",
                            flush=True,
                        )
                        with metrics_path.open("a", encoding="utf-8") as f:
                            f.write(
                                json.dumps(
                                    {
                                        "step": step,
                                        "tokens_seen": tokens_seen,
                                        "val_loss_ema": round(ema_val_loss, 4),
                                        "val_ppl_ema": round(ema_val_ppl, 2),
                                    }
                                )
                                + "\n"
                            )
                    if math.isfinite(val_ppl) and val_ppl < best_val_ppl:
                        best_val_ppl = val_ppl
                        best_improved = True
                else:
                    print(f"[kd-eval] warning: skipping eval at step {step} (val_batches is empty)", flush=True)

            should_save_step = args.save_every > 0 and step % args.save_every == 0
            if should_save_step:
                step_ckpt = out_dir / f"ckpt_step_{step}.pt"
                latest_ckpt = out_dir / "ckpt_latest.pt"
                hardlinks = [latest_ckpt]
                if best_improved:
                    hardlinks.append(out_dir / "ckpt_best.pt")
                in_wsd_decay = (
                    args.lr_schedule == "wsd"
                    and decay_steps > 0
                    and step >= decay_start
                )
                do_rotate = not (getattr(args, "keep_decay_ckpts", False) and in_wsd_decay)
                _save_checkpoint_dispatch(
                    step_ckpt,
                    student,
                    optimizer,
                    cfg,
                    step,
                    tokens_seen,
                    last_val_ppl,
                    param_counts,
                    best_val_ppl=best_val_ppl,
                    data_state=_get_data_state(),
                    scaler=scaler,
                    extra_meta=_kd_ckpt_extra_meta(),
                    hardlink_to=hardlinks,
                    rotate_keep=args.keep_last_ckpts if do_rotate else 0,
                    rotate_dir=out_dir,
                    backup_dir=args.backup_dir,
                    backup_url=args.backup_url,
                    sync=sync_ckpt,
                )
            elif best_improved:
                _save_checkpoint_dispatch(
                    out_dir / "ckpt_best.pt",
                    student,
                    optimizer,
                    cfg,
                    step,
                    tokens_seen,
                    last_val_ppl,
                    param_counts,
                    best_val_ppl=best_val_ppl,
                    data_state=_get_data_state(),
                    scaler=scaler,
                    extra_meta=_kd_ckpt_extra_meta(),
                    backup_dir=args.backup_dir,
                    backup_url=args.backup_url,
                    sync=sync_ckpt,
                )
            if gkd_budget_mode and on_policy_gkd:
                # P1-10/GKD: budget on REAL completion tokens (early EOS shrinks
                # per-step tokens), not the gkd_max_new_tokens upper bound.
                if step_real_tokens_t is not None:
                    gkd_real_tokens_total += int(step_real_tokens_t.item())
                if gkd_real_tokens_total >= int(args.max_tokens):
                    total_steps = step
                    kd_extra_meta["total_steps"] = int(total_steps)
                    print(
                        f"[kd] GKD real-token budget reached at step {step}: "
                        f"{gkd_real_tokens_total:,} >= {int(args.max_tokens):,} "
                        "(real completion tokens)",
                        flush=True,
                    )
                    break
                if step >= total_steps:
                    done_steps = max(1, step - start_step)
                    avg_real = max(1, gkd_real_tokens_total // done_steps)
                    remaining = max(1, int(args.max_tokens) - gkd_real_tokens_total)
                    need = max(1, (remaining + avg_real - 1) // avg_real)
                    total_steps = step + need
                    kd_extra_meta["total_steps"] = int(total_steps)
                    lr_total_steps = total_steps
                    warmup_steps = int(lr_total_steps * args.warmup_frac)
                    decay_steps = int(lr_total_steps * args.decay_frac)
                    decay_start = max(warmup_steps, lr_total_steps - decay_steps)
                    print(
                        f"[kd] GKD real-token budget not yet reached at step {step} "
                        f"({gkd_real_tokens_total:,}/{int(args.max_tokens):,}); "
                        f"extending total_steps -> {total_steps} at "
                        f"{avg_real:,} real tok/step",
                        flush=True,
                    )

        skipped_steps = host_scaler_skips + int(skipped_steps_t.item())
        final_ckpt = out_dir / "ckpt_final.pt"
        if total_steps > start_step or not final_ckpt.exists():
            _ASYNC_CKPT_WRITER.wait_idle()
            save_checkpoint(
                final_ckpt,
                student,
                optimizer,
                cfg,
                max(start_step, total_steps),
                tokens_seen,
                last_val_ppl,
                param_counts,
                best_val_ppl=best_val_ppl,
                data_state=_get_data_state(),
                scaler=scaler,
                extra_meta=_kd_ckpt_extra_meta(),
            )
            if args.backup_dir or args.backup_url:
                _ASYNC_BACKUP.submit(
                    final_ckpt, backup_dir=args.backup_dir, backup_url=args.backup_url
                )
            link_or_copy_checkpoint(final_ckpt, out_dir / "ckpt_latest.pt")
    finally:
        if prefetcher is not None:
            prefetcher.close()
        if vllm_teacher is not None:
            vllm_teacher.close()
        # P2-26 (r2): nest the joins so a writer-join error can never skip
        # draining the backup worker (and vice versa).
        try:
            _ASYNC_CKPT_WRITER.join()
        finally:
            _ASYNC_BACKUP.join()

    return {
        "final_checkpoint": str(final_ckpt),
        "steps": total_steps,
        "tokens_seen": tokens_seen,
        "loss_history": loss_history,
        "last_val_ppl": last_val_ppl,
        "skipped_steps": skipped_steps,
    }


def main() -> None:
    args = parse_args()
    train_kd(args)


if __name__ == "__main__":
    main()
