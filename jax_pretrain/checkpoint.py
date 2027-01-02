"""JAX <-> PyTorch checkpoint conversion, pure-JAX checkpoint save/load, and cp.hkub.us upload/resume.

Part of the pure JAX + Optax Stage 1 pretrain port (see docs/JAX_TPU_PORT_HANDOFF.md).

Design notes:
  - ``jax_params`` is a flat ``dict[str, jax.Array]`` of FP32 master weights whose keys and
    shapes match PyTorch ``LoopedTransformer.state_dict()`` / ``PlainTransformer.state_dict()``
    (trainable float params only; ``engram_table.canon_table`` is NOT part of ``jax_params`` —
    it travels separately as an int64 numpy array).
  - PyTorch is imported lazily inside functions so pure-JAX environments (Kaggle TPU) can use
    every checkpointing feature except direct ``.pt`` export.
  - Optimizer state is serialized via ``jax.tree_util.tree_flatten`` + pickled treedef so ANY
    Optax optimizer state round-trips bit-for-bit.
  - All writes are atomic (unique tmp file + fsync + os.replace) so a Kaggle session kill
    mid-save never corrupts a checkpoint.
  - Credentials for cp.hkub.us are read from env vars (``CP_HKUB_TOKEN`` / ``CP_HKUB_AUTH`` /
    ``CP_HKUB_USER`` + ``CP_HKUB_PASS``) and are NEVER printed to logs.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import pickle
import queue
import shutil
import subprocess
import tarfile
import tempfile
import threading
import time
import urllib.parse
import uuid
import contextlib
from collections import OrderedDict
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np

CHECKPOINT_FORMAT_VERSION = 1

_CKPT_STEP_RE_PREFIX = "ckpt_step_"
_JAX_TAR_SUFFIXES = (".tar.gz", ".tgz", ".tar.zst", ".tzst", ".tar")
_ZSTD_TAR_SUFFIXES = (".tar.zst", ".tzst")


class RemoteCheckpointError(RuntimeError):
    """Raised when remote checkpoint HTTP access fails with auth/5xx/network error."""

    def __init__(self, message: str, *, status_code: Optional[int] = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def _as_contiguous_preserve_0d(value: Any) -> np.ndarray:
    """Keep 0-d scalar arrays at shape () while making >=1-d arrays contiguous."""
    arr = np.asarray(value)
    return arr if arr.ndim == 0 else np.ascontiguousarray(arr)


def align_param_scalar_shapes(
    params: dict[str, Any],
    reference_params: dict[str, Any],
) -> dict[str, Any]:
    """Squeeze legacy (1,) scalar leaves back to () when reference_params expects ()."""
    import jax.numpy as jnp

    out = dict(params)
    for k, ref_v in reference_params.items():
        if k not in out:
            continue
        cur_v = out[k]
        ref_shape = getattr(ref_v, "shape", None)
        cur_shape = getattr(cur_v, "shape", None)
        if ref_shape == () and cur_shape == (1,):
            if isinstance(cur_v, np.ndarray):
                out[k] = cur_v.reshape(())
            else:
                out[k] = jnp.reshape(cur_v, ())
    return out


def validate_param_shapes(
    params: dict[str, Any],
    reference_params: dict[str, Any],
) -> None:
    """Validate that loaded parameter keys and shapes match reference_params exactly."""
    loaded_keys = set(params.keys())
    ref_keys = set(reference_params.keys())
    missing = sorted(ref_keys - loaded_keys)
    extra = sorted(loaded_keys - ref_keys)
    shape_mismatches: list[str] = []
    for k in sorted(loaded_keys & ref_keys):
        cur_shape = tuple(int(s) for s in getattr(params[k], "shape", ()))
        ref_shape = tuple(int(s) for s in getattr(reference_params[k], "shape", ()))
        if cur_shape != ref_shape:
            shape_mismatches.append(f"{k}: ckpt={cur_shape} != expected={ref_shape}")
    if missing or extra or shape_mismatches:
        parts: list[str] = []
        if missing:
            parts.append(f"missing keys ({len(missing)}): {missing[:5]}")
        if extra:
            parts.append(f"unexpected keys ({len(extra)}): {extra[:5]}")
        if shape_mismatches:
            parts.append(f"shape mismatches ({len(shape_mismatches)}): {shape_mismatches[:5]}")
        raise ValueError(
            "Checkpoint parameters do not match expected model structure: " + "; ".join(parts)
        )


def align_pytree_scalar_shapes(tree: Any, reference_tree: Any) -> Any:
    """Squeeze legacy (1,) leaves back to () when matching leaves in reference_tree are ()."""
    import jax
    import jax.numpy as jnp

    if tree is None or reference_tree is None:
        return tree
    try:
        leaves, treedef = jax.tree_util.tree_flatten(tree)
        ref_leaves, ref_treedef = jax.tree_util.tree_flatten(reference_tree)
    except Exception:
        return tree
    if treedef != ref_treedef or len(leaves) != len(ref_leaves):
        return tree
    changed = False
    new_leaves = []
    for cur_v, ref_v in zip(leaves, ref_leaves):
        ref_shape = getattr(ref_v, "shape", None)
        cur_shape = getattr(cur_v, "shape", None)
        if ref_shape == () and cur_shape == (1,):
            changed = True
            if isinstance(cur_v, np.ndarray):
                new_leaves.append(cur_v.reshape(()))
            else:
                new_leaves.append(jnp.reshape(cur_v, ()))
        else:
            new_leaves.append(cur_v)
    if not changed:
        return tree
    return jax.tree_util.tree_unflatten(treedef, new_leaves)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _unique_tmp_path(target: Path) -> Path:
    return target.with_name(f"{target.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")


_ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"


def _sniff_zstd_magic(path: Path) -> bool:
    """True when the file starts with the zstd frame magic bytes (P1-18).

    Name-suffix checks fail for in-flight downloads (``*.tar.zst.<pid>.<uuid>.tmp``)
    and ``tarfile.is_tarfile`` cannot sniff zstd, so verify/read paths must sniff
    the magic bytes instead.
    """
    try:
        with open(path, "rb") as f:
            return f.read(4) == _ZSTD_MAGIC
    except OSError:
        return False


def _is_zstd_tar(path: Path) -> bool:
    """Name-suffix OR magic-byte zstd detection for tar readers/verifiers."""
    return path.name.endswith(_ZSTD_TAR_SUFFIXES) or _sniff_zstd_magic(path)


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _unique_tmp_path(path)
    try:
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _to_jsonable(obj: Any) -> Any:
    """Recursively convert tuples/numpy scalars/arrays to JSON-safe structures."""
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_to_jsonable(v) for v in obj.tolist()]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


def _from_jsonable(obj: Any) -> Any:
    """Inverse of _to_jsonable for structures that must be tuples (e.g. random state)."""
    if isinstance(obj, dict):
        return {k: _from_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return tuple(_from_jsonable(v) for v in obj)
    return obj


def _strip_wrapper_prefixes(key: str) -> str:
    """Strip torch.compile (``_orig_mod.``) / DDP (``module.``) prefixes, repeatedly."""
    changed = True
    while changed:
        changed = False
        for prefix in ("_orig_mod.", "module."):
            if key.startswith(prefix):
                key = key[len(prefix):]
                changed = True
    return key


# ---------------------------------------------------------------------------
# Env credentials (never logged)
# ---------------------------------------------------------------------------

_CRED_ENV_VARS = ("CP_HKUB_TOKEN", "CP_HKUB_AUTH", "CP_HKUB_USER", "CP_HKUB_PASS")


def _env_auth_headers() -> dict[str, str]:
    headers: dict[str, str] = {}
    token = os.environ.get("CP_HKUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    elif os.environ.get("CP_HKUB_AUTH"):
        headers["Authorization"] = os.environ["CP_HKUB_AUTH"]
    return headers


def _env_auth_tuple() -> Optional[tuple[str, str]]:
    user = os.environ.get("CP_HKUB_USER")
    if user:
        return (user, os.environ.get("CP_HKUB_PASS", ""))
    return None


def _sanitize_message(msg: str) -> str:
    """Remove any credential values from a message before logging."""
    for var in _CRED_ENV_VARS:
        val = os.environ.get(var)
        if val:
            msg = msg.replace(val, "***")
    return msg


# ---------------------------------------------------------------------------
# 1. JAX <-> PyTorch state_dict conversion
# ---------------------------------------------------------------------------


def _param_to_numpy(value: Any) -> np.ndarray:
    """Bring a JAX array (or numpy array) to host as a numpy array."""
    if isinstance(value, np.ndarray):
        return value
    import jax

    return np.asarray(jax.device_get(value))


def _normalize_sb_buffers(
    sb_byte_ids: Optional[np.ndarray],
    sb_byte_mask: Optional[np.ndarray],
    vocab_size: Optional[int] = None,
) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Validate/normalize optional Spelling Bee buffers (never silently zeroes mismatched inputs)."""
    if sb_byte_ids is None and sb_byte_mask is None:
        return None, None
    if sb_byte_ids is None and sb_byte_mask is not None:
        raise ValueError("sb_byte_mask was provided without sb_byte_ids")
    raw_ids = np.asarray(sb_byte_ids)
    if raw_ids.ndim != 2 or int(raw_ids.shape[1]) < 1:
        raise ValueError(
            f"sb_byte_ids must be 2D with shape (vocab_size, n_bytes >= 1), got {raw_ids.shape}"
        )
    if vocab_size is not None and int(raw_ids.shape[0]) != int(vocab_size):
        raise ValueError(
            f"sb_byte_ids shape {raw_ids.shape} does not match vocab_size={vocab_size}"
        )
    if sb_byte_mask is not None:
        raw_mask = np.asarray(sb_byte_mask)
        if raw_mask.shape != raw_ids.shape:
            raise ValueError(
                f"sb_byte_mask shape {raw_mask.shape} != sb_byte_ids shape {raw_ids.shape}"
            )
        mask_np = np.ascontiguousarray(raw_mask, dtype=np.bool_).copy()
    elif np.any(raw_ids < 0):
        mask_np = np.ascontiguousarray((raw_ids >= 0) & (raw_ids < 256), dtype=np.bool_).copy()
    else:
        mask_np = np.ascontiguousarray(raw_ids != 0, dtype=np.bool_).copy()
    ids_np = np.ascontiguousarray(np.clip(raw_ids, 0, 255), dtype=np.uint8).copy()
    return ids_np, mask_np


def jax_params_to_torch_state_dict(
    params: dict[str, Any],
    cfg: Any,
    canon_table: Optional[np.ndarray] = None,
    unfused: bool = False,
    dtype: str = "fp32",
    *,
    sb_byte_ids: Optional[np.ndarray] = None,
    sb_byte_mask: Optional[np.ndarray] = None,
    hadasmooth_folded: bool = False,
) -> dict[str, Any]:
    """Convert flat JAX params to a PyTorch ``state_dict`` loadable with ``strict=True``.

    Args:
        params: flat dict of JAX arrays (FP32 master weights + optional FP32 EMA buffers),
            keys matching the PyTorch ``state_dict()`` (no integer buffers).
        cfg: ModelConfig (duck-typed).
        canon_table: optional int64 array of shape ``(vocab_size,)``; defaults to the
            identity table ``arange(1, vocab_size + 1)``.
        unfused: if True, split ``.attn.qkv_proj.weight`` -> q/k/v_proj,
            ``.ffn.gate_up_proj.weight`` -> gate/up_proj, and
            ``engram_table.table.weight`` -> ``tables_2gram.*`` / ``tables_3gram.*``,
            exactly matching ``model.convert_state_dict_to_unfused``.
        dtype: "fp32" or "bf16" for trainable float tensors (EMA buffers stay fp32).
        sb_byte_ids: optional uint8 ``(vocab_size, L)`` Spelling Bee UTF-8 byte table.
        sb_byte_mask: optional bool ``(vocab_size, L)`` Spelling Bee validity mask.
        hadasmooth_folded: whether HadaSmooth weights were folded offline.

    Returns:
        dict[str, torch.Tensor] ready for ``build_model(cfg).load_state_dict(sd, strict=True)``.
    """
    import torch

    if dtype not in ("fp32", "bf16"):
        raise ValueError(f"dtype must be 'fp32' or 'bf16', got {dtype!r}")

    _fp32_buffer_keys = {
        "engram_table.ema_mean_uni",
        "engram_table.ema_mean_hash",
        "engram_table.ema_steps",
    }

    sd: dict[str, torch.Tensor] = {}
    for k, v in params.items():
        if k.endswith("engram_table.canon_table"):
            continue  # canon table is added explicitly below
        arr = _as_contiguous_preserve_0d(_param_to_numpy(v))
        if not np.issubdtype(arr.dtype, np.floating):
            arr = arr.astype(np.float32)
        if not arr.flags.writeable:
            # jax.device_get returns read-only arrays; torch.from_numpy on those is
            # undefined behavior if the tensor is ever written to.
            arr = arr.copy()
        t = torch.from_numpy(arr)
        if k in _fp32_buffer_keys:
            sd[k] = t.to(torch.float32)
        else:
            sd[k] = t.to(torch.bfloat16) if dtype == "bf16" else t.to(torch.float32)

    if bool(getattr(cfg, "use_engram", False)):
        vocab_size = int(cfg.vocab_size)
        if canon_table is None:
            canon = np.arange(1, vocab_size + 1, dtype=np.int64)
        else:
            canon = np.asarray(canon_table, dtype=np.int64)
        if canon.shape != (vocab_size,):
            raise ValueError(f"canon_table shape {canon.shape} != ({vocab_size},)")
        if not canon.flags.writeable:
            canon = canon.copy()
        sd["engram_table.canon_table"] = torch.from_numpy(np.ascontiguousarray(canon))

        # Populate default FP32 EMA buffers if engram_ema_zero_mean=True and missing.
        if (
            int(getattr(cfg, "engram_version", 2)) == 4
            and bool(getattr(cfg, "engram_ema_zero_mean", False))
        ):
            d_head = int(cfg.engram_d_head)
            d_uni = int(getattr(cfg, "engram_d_uni", 0) or 0) or d_head
            n_heads_h = len(cfg.engram_2gram_primes) + len(cfg.engram_3gram_primes)
            sd.setdefault("engram_table.ema_mean_uni", torch.zeros(d_uni, dtype=torch.float32))
            sd.setdefault(
                "engram_table.ema_mean_hash",
                torch.zeros(n_heads_h * d_head, dtype=torch.float32),
            )
            sd.setdefault("engram_table.ema_steps", torch.zeros((), dtype=torch.float32))

    eff_hs_folded = bool(hadasmooth_folded) or bool(getattr(params, "_hadasmooth_folded", False))
    if bool(getattr(cfg, "use_hadasmooth", False)):
        sd["_hadasmooth_folded"] = torch.tensor(eff_hs_folded, dtype=torch.bool)

    if bool(getattr(cfg, "use_spelling_bee", False)):
        vocab_size = int(cfg.vocab_size)
        ids_np, mask_np = _normalize_sb_buffers(sb_byte_ids, sb_byte_mask, vocab_size=vocab_size)
        if ids_np is not None and mask_np is not None:
            sd["_sb_byte_ids"] = torch.from_numpy(ids_np)
            sd["_sb_byte_mask"] = torch.from_numpy(mask_np)
            sd["_sb_has_table"] = torch.tensor(True, dtype=torch.bool)
        else:
            sd["_sb_byte_ids"] = torch.zeros((vocab_size, 16), dtype=torch.uint8)
            sd["_sb_byte_mask"] = torch.zeros((vocab_size, 16), dtype=torch.bool)
            sd["_sb_has_table"] = torch.tensor(False, dtype=torch.bool)

    # Map JAX unfused v4 keys to the canonical PyTorch layout
    # (gate_proj.weight -> attn_gate_proj.weight, gate_proj.bias -> attn_gate_bias,
    # emb_proj_out+emb_proj_quad -> emb_proj_out_quad) so the export loads with
    # strict=True on PyTorch v4/v5.
    sd = _fuse_jax_unfused_v4_keys(sd, cfg)

    if unfused:
        sd = _unfuse_state_dict_torch(sd, cfg)
    return sd


def extract_v5_aux_buffers(state_dict: dict[str, Any]) -> dict[str, Any]:
    """Extract non-floating v5 persistent buffers from a PyTorch ``state_dict``.

    Returns a dict with optional keys: ``sb_byte_ids`` (uint8 ndarray),
    ``sb_byte_mask`` (bool ndarray), ``sb_has_table`` (bool), and
    ``hadasmooth_folded`` (bool).
    """
    stripped = {_strip_wrapper_prefixes(k): v for k, v in state_dict.items()}

    def _to_np(v: Any) -> np.ndarray:
        if hasattr(v, "detach"):
            return v.detach().cpu().numpy().copy()
        return np.array(v, copy=True)

    out: dict[str, Any] = {}
    if "_hadasmooth_folded" in stripped:
        out["hadasmooth_folded"] = bool(_to_np(stripped["_hadasmooth_folded"]).item())
    if "_sb_has_table" in stripped:
        has_tbl = bool(_to_np(stripped["_sb_has_table"]).item())
        out["sb_has_table"] = has_tbl
        if has_tbl and "_sb_byte_ids" in stripped and "_sb_byte_mask" in stripped:
            out["sb_byte_ids"] = _to_np(stripped["_sb_byte_ids"]).astype(np.uint8, copy=False)
            out["sb_byte_mask"] = _to_np(stripped["_sb_byte_mask"]).astype(np.bool_, copy=False)
    return out


def _unfuse_state_dict_torch(sd: dict[str, Any], cfg: Any) -> dict[str, Any]:
    """Mirror of model.convert_state_dict_to_unfused (operates on torch tensors)."""
    q_dim = int(cfg.n_heads) * int(cfg.head_dim)
    kv_dim = int(cfg.n_kv_heads) * int(cfg.head_dim)
    d_ff = int(cfg.d_ff)
    d_emb = int(cfg.d_emb)
    out = dict(sd)
    for k in list(out.keys()):
        if k.endswith(".attn.qkv_proj.weight"):
            prefix = k[: -len("qkv_proj.weight")]
            w_qkv = out.pop(k)
            w_q, w_k, w_v = w_qkv.split((q_dim, kv_dim, kv_dim), dim=0)
            out[prefix + "q_proj.weight"] = w_q.contiguous()
            out[prefix + "k_proj.weight"] = w_k.contiguous()
            out[prefix + "v_proj.weight"] = w_v.contiguous()
        elif k.endswith(".ffn.gate_up_proj.weight"):
            prefix = k[: -len("gate_up_proj.weight")]
            w_gu = out.pop(k)
            w_g, w_u = w_gu.split((d_ff, d_ff), dim=0)
            out[prefix + "gate_proj.weight"] = w_g.contiguous()
            out[prefix + "up_proj.weight"] = w_u.contiguous()
        elif k.endswith("emb_proj_out_quad.weight"):
            prefix = k[: -len("emb_proj_out_quad.weight")]
            w_fused = out.pop(k)
            if w_fused.shape[0] == 2 * d_emb:
                w_out, w_quad = w_fused.split(d_emb, dim=0)
                out[prefix + "emb_proj_out.weight"] = w_out.contiguous()
                out[prefix + "emb_proj_quad.weight"] = w_quad.contiguous()
            else:
                out[prefix + "emb_proj_out.weight"] = w_fused.contiguous()
        elif k.endswith(".attn.attn_gate_proj.weight"):
            # Canonical A1: export attn_gate_proj.weight + attn_gate_bias -> legacy
            # gate_proj.{weight,bias} (mirrors model.convert_state_dict_to_unfused).
            prefix = k[: -len("attn_gate_proj.weight")]
            out[prefix + "gate_proj.weight"] = out.pop(k).contiguous()
            ab_k = prefix + "attn_gate_bias"
            if ab_k in out:
                out[prefix + "gate_proj.bias"] = out.pop(ab_k).contiguous()
        elif k.endswith(".attn.qkv_gate_proj.weight"):
            prefix = k[: -len("qkv_gate_proj.weight")]
            w_fused = out.pop(k)
            qkv_rows = q_dim + 2 * kv_dim
            if w_fused.shape[0] > qkv_rows:
                w_qkv, w_g = w_fused.split((qkv_rows, w_fused.shape[0] - qkv_rows), dim=0)
                out[prefix + "qkv_proj.weight"] = w_qkv.contiguous()
                out[prefix + "gate_proj.weight"] = w_g.contiguous()
                gb_new = prefix + "attn_gate_bias"
                gb_old = prefix + "qkv_gate_proj.bias"
                if gb_new in out:
                    out[prefix + "gate_proj.bias"] = out.pop(gb_new).contiguous()
                elif gb_old in out:
                    b_fused = out.pop(gb_old)
                    out[prefix + "gate_proj.bias"] = b_fused[qkv_rows:].contiguous()
            else:
                out[prefix + "qkv_proj.weight"] = w_fused.contiguous()
                out.pop(prefix + "qkv_gate_proj.bias", None)
                out.pop(prefix + "attn_gate_bias", None)

    for k in list(out.keys()):
        if k == "engram_table.table.weight" or k.endswith(".engram_table.table.weight"):
            ep = k[: -len("engram_table.table.weight")]
            w_tbl = out.pop(k)
            sizes = list(cfg.engram_2gram_primes) + list(cfg.engram_3gram_primes)
            if sum(sizes) != w_tbl.shape[0]:
                raise ValueError(
                    f"Cannot unfuse {k}: sum(engram primes)={sum(sizes)} != rows={w_tbl.shape[0]}"
                )
            chunks = w_tbl.split(sizes, dim=0)
            n2 = len(cfg.engram_2gram_primes)
            for i in range(n2):
                out[f"{ep}engram_table.tables_2gram.{i}.weight"] = chunks[i].contiguous()
            for j in range(len(cfg.engram_3gram_primes)):
                out[f"{ep}engram_table.tables_3gram.{j}.weight"] = chunks[n2 + j].contiguous()
    return out


def _fuse_state_dict_torch(sd: dict[str, Any]) -> dict[str, Any]:
    """Mirror of model.convert_state_dict_to_fused (operates on torch tensors)."""
    import torch

    out = dict(sd)
    for k in list(out.keys()):
        if k.endswith(".attn.q_proj.weight"):
            prefix = k[: -len("q_proj.weight")]
            kk = prefix + "k_proj.weight"
            vk = prefix + "v_proj.weight"
            qkv_k = prefix + "qkv_proj.weight"
            if qkv_k not in out and kk in out and vk in out:
                out[qkv_k] = torch.cat((out.pop(k), out.pop(kk), out.pop(vk)), dim=0)
        elif k.endswith(".ffn.gate_proj.weight"):
            prefix = k[: -len("gate_proj.weight")]
            uk = prefix + "up_proj.weight"
            gu_k = prefix + "gate_up_proj.weight"
            if gu_k not in out and uk in out:
                out[gu_k] = torch.cat((out.pop(k), out.pop(uk)), dim=0)

    # Fuse legacy 8-table Engram embeddings (tables_2gram.*, tables_3gram.*) -> table.weight
    eng_prefixes: set[str] = set()
    for k in out:
        for marker in ("engram_table.tables_2gram.", "engram_table.tables_3gram."):
            idx = k.find(marker)
            if idx != -1 and k.endswith(".weight"):
                eng_prefixes.add(k[:idx])
    for ep in sorted(eng_prefixes):
        fused_k = f"{ep}engram_table.table.weight"
        p2 = f"{ep}engram_table.tables_2gram."
        p3 = f"{ep}engram_table.tables_3gram."
        t2_keys = sorted(
            (
                k
                for k in out
                if k.startswith(p2)
                and k.endswith(".weight")
                and k[len(p2): -len(".weight")].isdigit()
            ),
            key=lambda s: int(s[len(p2): -len(".weight")]),
        )
        t3_keys = sorted(
            (
                k
                for k in out
                if k.startswith(p3)
                and k.endswith(".weight")
                and k[len(p3): -len(".weight")].isdigit()
            ),
            key=lambda s: int(s[len(p3): -len(".weight")]),
        )
        legacy_eng = t2_keys + t3_keys
        if not legacy_eng:
            continue
        if fused_k in out:
            for k in legacy_eng:
                out.pop(k, None)
        else:
            out[fused_k] = torch.cat([out.pop(k) for k in legacy_eng], dim=0)
    return out


def _split_pt_fused_v4_keys(sd: dict[str, Any], cfg: Any = None) -> dict[str, Any]:
    """Split PyTorch fused v4/v5 keys into the JAX unfused layout (PT -> JAX direction).

    PyTorch v4/v5 uses ``attn_gate_proj.weight`` + ``attn_gate_bias`` (or legacy
    fused ``qkv_gate_proj.weight``) and fused ``emb_proj_out_quad.weight``. JAX
    keeps ``gate_proj.{weight,bias}`` and ``emb_proj_out`` / ``emb_proj_quad``
    unfused. Works cleanly even when ``cfg=None`` by inspecting tensor shapes.
    """
    q_dim = int(cfg.n_heads) * int(cfg.head_dim) if cfg is not None else None
    kv_dim = int(cfg.n_kv_heads) * int(cfg.head_dim) if cfg is not None else None
    n_heads = int(cfg.n_heads) if cfg is not None else None
    d_emb = int(cfg.d_emb) if cfg is not None else None
    if d_emb is None and "tok_emb.weight" in sd:
        tok_shape = getattr(sd["tok_emb.weight"], "shape", None)
        if tok_shape is not None and len(tok_shape) == 2:
            d_emb = int(tok_shape[1])

    def _slice_contig(t: Any, start: int, end: Optional[int] = None) -> Any:
        s = t[start:end] if end is not None else t[start:]
        return s.contiguous() if hasattr(s, "contiguous") else np.ascontiguousarray(s)

    out = dict(sd)
    for k in list(out.keys()):
        if k.endswith(".attn.qkv_gate_proj.weight"):
            prefix = k[: -len("qkv_gate_proj.weight")]
            w = out[k]
            if q_dim is not None and kv_dim is not None and n_heads is not None:
                qkv_rows = q_dim + 2 * kv_dim
                g_rows = n_heads
            else:
                bias_k = prefix + "attn_gate_bias"
                if bias_k not in out:
                    bias_k = prefix + "gate_proj.bias"
                if bias_k in out:
                    g_rows = int(out[bias_k].shape[0])
                    qkv_rows = int(w.shape[0]) - g_rows
                else:
                    raise ValueError(
                        f"Cannot split legacy fused {k} without cfg or {prefix}attn_gate_bias"
                    )
            out.pop(k)
            out[prefix + "qkv_proj.weight"] = _slice_contig(w, 0, qkv_rows)
            out[prefix + "gate_proj.weight"] = _slice_contig(w, qkv_rows, qkv_rows + g_rows)
        elif k.endswith(".attn.attn_gate_bias"):
            prefix = k[: -len("attn_gate_bias")]
            out[prefix + "gate_proj.bias"] = out.pop(k)
        elif k.endswith(".attn.attn_gate_proj.weight"):
            # #752 split the fused qkv_gate_proj into qkv_proj + a separate
            # attn_gate_proj (shape (n_heads, dim), same as the JAX gate_proj).
            prefix = k[: -len("attn_gate_proj.weight")]
            out[prefix + "gate_proj.weight"] = out.pop(k)
        elif k == "emb_proj_out_quad.weight":
            w = out.pop(k)
            split_d = d_emb if d_emb is not None else (int(w.shape[0]) // 2)
            out["emb_proj_out.weight"] = _slice_contig(w, 0, split_d)
            out["emb_proj_quad.weight"] = _slice_contig(w, split_d)
    return out


def _fuse_jax_unfused_v4_keys(sd: dict[str, Any], cfg: Any) -> dict[str, Any]:
    """Map JAX unfused v4 keys to the canonical PyTorch layout (JAX -> PT direction).

    P2-33: exports the CANONICAL A1 keys -- `qkv_proj.weight` stays separate,
    `gate_proj.weight` -> `attn_gate_proj.weight`, `gate_proj.bias` ->
    `attn_gate_bias` -- instead of the legacy fused `qkv_gate_proj.weight`.
    `emb_proj_out` + `emb_proj_quad` are still fused into
    `emb_proj_out_quad.weight` (that fusion is canonical on the PT side).
    Reverse of `_split_pt_fused_v4_keys`. Only applies when the unfused keys
    are present (v4/gated-attn/quad configs).
    """
    import torch

    out = dict(sd)
    # Pass 1: rename attn gate_proj.weight -> attn_gate_proj.weight (canonical A1).
    for k in list(out.keys()):
        if k.endswith(".attn.gate_proj.weight"):
            prefix = k[: -len("gate_proj.weight")]
            canon_k = prefix + "attn_gate_proj.weight"
            if canon_k not in out:
                out[canon_k] = out.pop(k)
    # Pass 2: rename attn gate_proj.bias -> attn_gate_bias (canonical A1).
    for k in list(out.keys()):
        if k.endswith(".attn.gate_proj.bias"):
            prefix = k[: -len("gate_proj.bias")]
            bias_k = prefix + "attn_gate_bias"
            if bias_k not in out:
                out[bias_k] = out.pop(k)
    # Pass 3: fuse emb_proj_out + emb_proj_quad -> emb_proj_out_quad (canonical).
    if "emb_proj_out.weight" in out and "emb_proj_quad.weight" in out and "emb_proj_out_quad.weight" not in out:
        out["emb_proj_out_quad.weight"] = torch.cat(
            (out.pop("emb_proj_out.weight"), out.pop("emb_proj_quad.weight")), dim=0
        )
    return out


def torch_state_dict_to_jax_params(
    state_dict: dict[str, Any],
    cfg: Any = None,
) -> tuple[dict[str, Any], Optional[np.ndarray]]:
    """Convert a PyTorch ``state_dict`` to flat FP32 JAX params + optional canon table.

    Handles ``_orig_mod.`` / ``module.`` wrapper prefixes, fuses legacy unfused keys
    (q/k/v_proj -> qkv_proj, gate/up_proj -> gate_up_proj, tables_2gram/3gram ->
    engram_table.table.weight), extracts ``engram_table.canon_table`` as int64 numpy,
    and keeps only floating-point tensors (trainable params).

    Returns:
        ``(jax_params_fp32, canon_table_np_or_None)``.
    """
    import jax.numpy as jnp

    stripped: dict[str, Any] = {}
    for k, v in state_dict.items():
        stripped[_strip_wrapper_prefixes(k)] = v

    fused = _fuse_state_dict_torch(stripped)
    # Always split PyTorch fused/canonical v4/v5 keys (attn_gate_proj,
    # attn_gate_bias, emb_proj_out_quad, legacy qkv_gate_proj) into JAX layout
    # even when cfg=None so PT->JAX conversion is symmetric.
    fused = _split_pt_fused_v4_keys(fused, cfg)

    def _tensor_to_np(v: Any) -> np.ndarray:
        if hasattr(v, "detach"):
            import torch

            v_cpu = v.detach().cpu()
            if v_cpu.dtype == torch.bfloat16:
                return v_cpu.float().numpy().copy()
            return v_cpu.numpy().copy()
        return np.array(v, copy=True)

    canon_table: Optional[np.ndarray] = None
    params: dict[str, Any] = {}
    for k, v in fused.items():
        if k.endswith("engram_table.canon_table"):
            arr = _tensor_to_np(v)
            canon_table = np.array(arr, dtype=np.int64, copy=True)
            continue
        arr = _tensor_to_np(v)
        if not np.issubdtype(arr.dtype, np.floating):
            continue  # skip non-trainable integer buffers
        params[k] = jnp.array(_as_contiguous_preserve_0d(arr), dtype=jnp.float32, copy=True)
    return params, canon_table


# ---------------------------------------------------------------------------
# 2. PyTorch .pt export (lazy torch import)
# ---------------------------------------------------------------------------


def export_pytorch_checkpoint(
    path: str | Path,
    params: dict[str, Any],
    cfg: Any,
    *,
    step: int,
    tokens_seen: int,
    val_ppl: Optional[float] = None,
    best_val_ppl: Optional[float] = None,
    param_counts: Optional[dict[str, int]] = None,
    canon_table: Optional[np.ndarray] = None,
    sb_byte_ids: Optional[np.ndarray] = None,
    sb_byte_mask: Optional[np.ndarray] = None,
    hadasmooth_folded: bool = False,
    unfused: bool = False,
    dtype: str = "fp32",
    optimizer_state_dict: Any = None,
    data_state: Optional[dict[str, Any]] = None,
    rng_state: Any = None,
    extra_meta: Optional[dict[str, Any]] = None,
    backup_dir: str = "",
    backup_url: str = "",
) -> Path:
    """Atomically write a PyTorch ``.pt`` weights + metadata checkpoint from JAX params.

    Exports model weights, config, and training metadata compatible with downstream
    PyTorch consumers: Stage 2 KD, Stage 3 SFT, Stage 4 GRPO, ``eval_mc.py``, and
    ``eval_reasoning.py`` (via ``build_model(cfg).load_state_dict(ckpt["model_state_dict"], strict=True)``).

    Note: By default (``optimizer_state_dict=None``), this export does NOT include
    PyTorch optimizer state and is therefore NOT intended for full PyTorch
    optimizer-state resume via ``train.py --resume``. For Stage 1 JAX/TPU resume
    with full Optax state, use ``save_jax_checkpoint`` (``.tar`` / directory).

    Payload schema::

        {"config": cfg.to_dict(), "model_state_dict": sd, "step": step,
         "tokens_seen": tokens_seen, "val_ppl": val_ppl, "best_val_ppl": best_val_ppl,
         "param_counts": param_counts, ...}

    ``torch`` is imported lazily inside this function. Returns the written path.
    """
    import torch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sd = jax_params_to_torch_state_dict(
        params,
        cfg,
        canon_table=canon_table,
        unfused=unfused,
        dtype=dtype,
        sb_byte_ids=sb_byte_ids,
        sb_byte_mask=sb_byte_mask,
        hadasmooth_folded=hadasmooth_folded,
    )
    payload: dict[str, Any] = {
        "config": cfg.to_dict() if hasattr(cfg, "to_dict") else dict(cfg),
        "model_state_dict": sd,
        "step": int(step),
        "tokens_seen": int(tokens_seen),
        "val_ppl": val_ppl,
        "best_val_ppl": best_val_ppl,
        "param_counts": param_counts or {},
    }
    if optimizer_state_dict is not None:
        payload["optimizer_state_dict"] = optimizer_state_dict
    if data_state is not None:
        payload["data_state"] = data_state
    if rng_state is not None:
        payload["rng_state"] = rng_state
    if extra_meta:
        payload.update(extra_meta)

    tmp_path = _unique_tmp_path(path)
    try:
        with open(tmp_path, "wb") as f:
            torch.save(payload, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise

    if backup_dir or backup_url:
        backup_checkpoint(path, backup_dir=backup_dir, backup_url=backup_url)
    return path


def backup_checkpoint(path: Path, backup_dir: str = "", backup_url: str = "") -> None:
    """Optionally copy checkpoint to backup_dir or HTTP PUT to backup_url (non-fatal).

    Mirrors ``train.backup_checkpoint``; credentials come from env vars and are never logged.
    """
    path = Path(path)
    if backup_dir:
        tmp_dst: Optional[Path] = None
        try:
            dst_dir = Path(backup_dir)
            dst_dir.mkdir(parents=True, exist_ok=True)
            final_dst = dst_dir / path.name
            tmp_dst = _unique_tmp_path(final_dst)
            shutil.copy2(path, tmp_dst)
            os.replace(tmp_dst, final_dst)
        except Exception as err:
            if tmp_dst is not None:
                try:
                    tmp_dst.unlink(missing_ok=True)
                except OSError:
                    pass
            print(f"[backup-dir] warning: failed to copy {path.name}: {err}", flush=True)

    if backup_url:
        try:
            _http_put_file(path, _join_url(backup_url, path.name), timeout=1800)
        except Exception as err:
            print(
                f"[backup-url] warning: failed to upload {path.name}: "
                f"{_sanitize_message(str(err))}",
                flush=True,
            )


def _join_url(base_url: str, name: str) -> str:
    parts = urllib.parse.urlsplit(base_url)
    new_path = parts.path.rstrip("/") + "/" + urllib.parse.quote(name)
    return urllib.parse.urlunsplit((parts.scheme, parts.netloc, new_path, parts.query, parts.fragment))


# ---------------------------------------------------------------------------
# 3. Optimizer state (Optax pytree) serialization
# ---------------------------------------------------------------------------


def _opt_state_arrays(opt_state: Any) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Flatten an Optax state pytree to npz leaf arrays + restore metadata."""
    import jax

    leaves, treedef = jax.tree_util.tree_flatten(opt_state)
    # ONE batched host transfer for all leaves (was one blocking device_get per leaf).
    leaves = jax.device_get(leaves)
    arrays: dict[str, np.ndarray] = {}
    leaf_meta: list[dict[str, Any]] = []
    for i, leaf in enumerate(leaves):
        py_type: Optional[str] = None
        if isinstance(leaf, bool):
            arr, py_type = np.asarray(leaf), "bool"
        elif isinstance(leaf, int):
            arr, py_type = np.asarray(leaf), "int"
        elif isinstance(leaf, float):
            arr, py_type = np.asarray(leaf), "float"
        elif isinstance(leaf, complex):
            arr, py_type = np.asarray(leaf), "complex"
        else:
            arr = np.asarray(_param_to_numpy(leaf))
        arrays[f"leaf_{i:06d}"] = arr
        leaf_meta.append(
            {
                "dtype": str(arr.dtype),
                "shape": list(arr.shape),
                "py_type": py_type,
            }
        )
    treedef_bytes = pickle.dumps(treedef)
    arrays["__treedef__"] = np.frombuffer(treedef_bytes, dtype=np.uint8)
    arrays["__leaf_meta__"] = np.frombuffer(
        json.dumps(leaf_meta).encode("utf-8"), dtype=np.uint8
    )
    info = {
        "num_leaves": len(leaves),
        "treedef_pickle_sha256": hashlib.sha256(treedef_bytes).hexdigest(),
        "treedef_pickle_bytes": len(treedef_bytes),
    }
    return arrays, info


def _save_opt_state(path: Path, opt_state: Any) -> dict[str, Any]:
    """Flatten an Optax state pytree to npz leaves + pickled treedef (bit-for-bit restore)."""
    arrays, info = _opt_state_arrays(opt_state)
    tmp = _unique_tmp_path(path)
    try:
        with open(tmp, "wb") as f:
            np.savez(f, **arrays)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return info


def _restore_leaf_dtype(arr: np.ndarray, dtype_str: str) -> np.ndarray:
    """Reinterpret a raw npz leaf as the dtype recorded at save time.

    ``np.savez`` cannot represent extended dtypes (``ml_dtypes.bfloat16`` etc.):
    it writes them as raw opaque bytes (``|V2``) and ``np.load`` hands them back
    with that void dtype, which ``jnp.asarray`` rejects. ``leaf_meta`` recorded
    the true dtype string at save time, so view the buffer back as that dtype.
    """
    if dtype_str in ("bfloat16", "float8_e4m3fn", "float8_e5m2", "float4_e2m1fn"):
        try:
            import ml_dtypes

            target = np.dtype(dtype_str)
        except (ImportError, TypeError):
            target = None
        if target is not None and arr.dtype != target:
            if arr.dtype.kind == "V" and arr.dtype.itemsize == target.itemsize:
                return arr.view(target)
            return arr.astype(target)
    elif arr.dtype.kind == "V":
        # Unknown void dtype: try the recorded dtype string directly.
        try:
            target = np.dtype(dtype_str)
        except TypeError:
            return arr
        if arr.dtype.itemsize == target.itemsize:
            return arr.view(target)
        return arr.astype(target)
    return arr


def _load_opt_state(path: Path) -> Any:
    """Restore an Optax state pytree saved by ``_save_opt_state``."""
    import jax
    import jax.numpy as jnp

    with np.load(path, allow_pickle=False) as data:
        treedef = pickle.loads(data["__treedef__"].tobytes())
        leaf_meta = json.loads(data["__leaf_meta__"].tobytes().decode("utf-8"))
        leaves: list[Any] = []
        for i, meta in enumerate(leaf_meta):
            arr = data[f"leaf_{i:06d}"]
            py_type = meta.get("py_type")
            if py_type == "bool":
                leaves.append(bool(arr))
            elif py_type == "int":
                leaves.append(int(arr))
            elif py_type == "float":
                leaves.append(float(arr))
            elif py_type == "complex":
                leaves.append(complex(arr))
            else:
                arr = _restore_leaf_dtype(arr, str(meta.get("dtype", "")))
                leaves.append(jnp.asarray(arr))
    return jax.tree_util.tree_unflatten(treedef, leaves)


# ---------------------------------------------------------------------------
# 4. RNG key serialization
# ---------------------------------------------------------------------------


def _serialize_rng_key(rng_key: Any) -> Optional[dict[str, Any]]:
    if rng_key is None:
        return None
    import jax

    typed = False
    try:
        typed = bool(jax.dtypes.issubdtype(rng_key.dtype, jax.dtypes.prng_key))
    except Exception:
        typed = False
    if typed:
        data = np.asarray(jax.device_get(jax.random.key_data(rng_key)))
    else:
        data = np.asarray(_param_to_numpy(rng_key))
    return {
        "typed": typed,
        "dtype": str(data.dtype),
        "shape": list(data.shape),
        "data": _to_jsonable(data),
    }


def _deserialize_rng_key(spec: Optional[dict[str, Any]]) -> Any:
    if not spec:
        return None
    import jax
    import jax.numpy as jnp

    data = jnp.asarray(np.asarray(spec["data"], dtype=np.uint32)).reshape(tuple(spec["shape"]))
    if spec.get("typed"):
        return jax.random.wrap_key_data(data)
    return data


# ---------------------------------------------------------------------------
# 5. Full JAX training checkpoint save & load
# ---------------------------------------------------------------------------


def _save_params_file(dir_path: Path, params: dict[str, Any]) -> str:
    """Save params as safetensors (preferred) or npz fallback. Returns the filename used."""
    arrays = {k: _as_contiguous_preserve_0d(_param_to_numpy(v)) for k, v in params.items()}
    st_path = dir_path / "params.safetensors"
    try:
        from safetensors.numpy import save_file as st_save_file

        tmp = _unique_tmp_path(st_path)
        try:
            st_save_file(arrays, str(tmp))
            os.replace(tmp, st_path)
        except Exception:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        return "params.safetensors"
    except Exception:
        npz_path = dir_path / "params.npz"
        tmp = _unique_tmp_path(npz_path)
        try:
            with open(tmp, "wb") as f:
                np.savez(f, **arrays)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, npz_path)
        except Exception:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        return "params.npz"


def _load_params_file(dir_path: Path, meta: dict[str, Any]) -> dict[str, np.ndarray]:
    name = meta.get("files", {}).get("params", "params.safetensors")
    path = dir_path / name
    if not path.exists():
        # Fall back to whichever file is present.
        for candidate in ("params.safetensors", "params.npz"):
            if (dir_path / candidate).exists():
                path = dir_path / candidate
                break
    if path.name.endswith(".safetensors"):
        from safetensors.numpy import load_file as st_load_file

        return dict(st_load_file(str(path)))
    with np.load(path, allow_pickle=False) as data:
        out: dict[str, np.ndarray] = {}
        for k in data.files:
            arr = data[k]
            if arr.dtype.kind == "V":
                raise ValueError(
                    f"params.npz leaf {k!r} has unsupported void dtype {arr.dtype} "
                    "(npz cannot store bfloat16/float8); re-save the checkpoint so "
                    "params go through the safetensors path"
                )
            out[k] = arr
        return out


def _save_jax_checkpoint_dir(
    dir_path: Path,
    params: dict[str, Any],
    opt_state: Any,
    cfg: Any,
    *,
    step: int,
    tokens_seen: int,
    val_ppl: Optional[float],
    best_val_ppl: Optional[float],
    rng_key: Any,
    data_state: Optional[dict[str, Any]],
    param_counts: Optional[dict[str, int]],
    canon_table: Optional[np.ndarray],
    sb_byte_ids: Optional[np.ndarray] = None,
    sb_byte_mask: Optional[np.ndarray] = None,
    hadasmooth_folded: bool = False,
    export_pt: bool,
    pt_filename: str,
    pt_unfused: bool,
    pt_dtype: str,
    optimizer_state_dict: Any,
    extra_meta: Optional[dict[str, Any]],
) -> None:
    dir_path.mkdir(parents=True, exist_ok=True)

    eff_hs_folded = bool(hadasmooth_folded) or bool(getattr(params, "_hadasmooth_folded", False))
    sb_vocab = int(cfg.vocab_size) if (cfg is not None and hasattr(cfg, "vocab_size")) else None
    sb_ids_norm, sb_mask_norm = _normalize_sb_buffers(sb_byte_ids, sb_byte_mask, vocab_size=sb_vocab)
    meta: dict[str, Any] = {
        "format": "jax_pretrain_checkpoint",
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "config": cfg.to_dict() if (cfg is not None and hasattr(cfg, "to_dict")) else None,
        "step": int(step),
        "tokens_seen": int(tokens_seen),
        "val_ppl": val_ppl,
        "best_val_ppl": best_val_ppl,
        "param_counts": param_counts or {},
        "rng_key": _serialize_rng_key(rng_key),
        "data_state": _to_jsonable(data_state) if data_state is not None else None,
        "hadasmooth_folded": eff_hs_folded,
        "files": {},
    }

    meta["files"]["params"] = _save_params_file(dir_path, params)

    if opt_state is not None:
        opt_info = _save_opt_state(dir_path / "opt_state.npz", opt_state)
        meta["files"]["opt_state"] = "opt_state.npz"
        meta["opt_treedef_spec"] = opt_info
    else:
        meta["opt_treedef_spec"] = None

    if canon_table is not None:
        canon = np.asarray(canon_table, dtype=np.int64)
        tmp = _unique_tmp_path(dir_path / "canon_table.npy")
        try:
            with open(tmp, "wb") as f:
                np.save(f, canon)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, dir_path / "canon_table.npy")
        except Exception:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        meta["files"]["canon_table"] = "canon_table.npy"

    if sb_ids_norm is not None and sb_mask_norm is not None:
        for _fname, _arr in (
            ("sb_byte_ids.npy", sb_ids_norm),
            ("sb_byte_mask.npy", sb_mask_norm),
        ):
            tmp = _unique_tmp_path(dir_path / _fname)
            try:
                with open(tmp, "wb") as f:
                    np.save(f, _arr)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp, dir_path / _fname)
            except Exception:
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass
                raise
        meta["files"]["sb_byte_ids"] = "sb_byte_ids.npy"
        meta["files"]["sb_byte_mask"] = "sb_byte_mask.npy"

    if export_pt:
        if cfg is None:
            raise ValueError("export_pt=True requires cfg")
        try:
            export_pytorch_checkpoint(
                dir_path / pt_filename,
                params,
                cfg,
                step=step,
                tokens_seen=tokens_seen,
                val_ppl=val_ppl,
                best_val_ppl=best_val_ppl,
                param_counts=param_counts,
                canon_table=canon_table,
                sb_byte_ids=sb_ids_norm,
                sb_byte_mask=sb_mask_norm,
                hadasmooth_folded=eff_hs_folded,
                unfused=pt_unfused,
                dtype=pt_dtype,
                optimizer_state_dict=optimizer_state_dict,
                data_state=data_state,
            )
            meta["files"]["model_pt"] = pt_filename
        except ImportError as err:
            meta["files"]["model_pt"] = None
            meta["pt_export_error"] = _sanitize_message(str(err))
            print(
                f"[ckpt] warning: PyTorch not available, skipping {pt_filename} export: "
                f"{_sanitize_message(str(err))}",
                flush=True,
            )

    if extra_meta:
        meta["extra"] = _to_jsonable(extra_meta)

    # P1-5: per-member sha256 in meta.json so payload bit-flips are detected
    # at load/verification time (legacy checkpoints without this map still load).
    member_sha256: dict[str, str] = {}
    for _logical, _fname in (meta.get("files") or {}).items():
        if _logical in (
            "params",
            "opt_state",
            "canon_table",
            "sb_byte_ids",
            "sb_byte_mask",
        ) and isinstance(_fname, str):
            _p = dir_path / _fname
            if _p.is_file():
                member_sha256[_fname] = _sha256_file(_p)
    meta["member_sha256"] = member_sha256

    _atomic_write_bytes(
        dir_path / "meta.json",
        json.dumps(meta, indent=2, sort_keys=True).encode("utf-8"),
    )


@contextlib.contextmanager
def _open_tar_writer(tmp_path: Path, name: str):
    """Yield a writable TarFile for ``name`` (.tar / .tar.gz / .tgz / .tar.zst / .tzst).

    zstd archives are written in ONE streaming pass through a zstandard compressor
    straight into the destination file (no intermediate uncompressed archive), so
    multi-GB checkpoints never need 2x disk. The caller owns atomic replace.
    """
    if name.endswith(_ZSTD_TAR_SUFFIXES):
        import zstandard

        raw_f = open(tmp_path, "wb")
        try:
            cctx = zstandard.ZstdCompressor(level=3)
            compressed_f = cctx.stream_writer(raw_f, closefd=False)
            try:
                with tarfile.open(fileobj=compressed_f, mode="w|") as tf:
                    yield tf
            finally:
                compressed_f.close()  # flushes the zstd frame; closefd=False keeps raw_f open
            raw_f.flush()
            os.fsync(raw_f.fileno())
        finally:
            raw_f.close()
    else:
        mode = "w:gz" if name.endswith((".tar.gz", ".tgz")) else "w"
        with tarfile.open(tmp_path, mode) as tf:
            yield tf


@contextlib.contextmanager
def _open_tar_reader(tar_path: Path):
    """Yield a readable TarFile for .tar / .tar.gz / .tgz / .tar.zst / .tzst archives.

    zstd archives are decompressed as a stream (constant RAM, any archive size).
    P1-18: zstd detection sniffs the frame magic bytes too, so in-flight
    ``*.tar.zst.<pid>.<uuid>.tmp`` downloads open correctly despite the name.
    """
    if _is_zstd_tar(tar_path):
        import zstandard

        with open(tar_path, "rb") as raw_f:
            dctx = zstandard.ZstdDecompressor()
            with dctx.stream_reader(raw_f, closefd=False) as reader:
                with tarfile.open(fileobj=reader, mode="r|") as tf:
                    yield tf
    else:
        with tarfile.open(tar_path) as tf:
            yield tf


def _tar_directory(src_dir: Path, tar_path: Path) -> None:
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _unique_tmp_path(tar_path)
    try:
        with _open_tar_writer(tmp, tar_path.name) as tf:
            for f in sorted(src_dir.rglob("*")):
                if f.is_file():
                    tf.add(f, arcname=str(f.relative_to(src_dir)))
        os.replace(tmp, tar_path)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _extract_tar_single_pass(tf: tarfile.TarFile, dst_dir: Path) -> None:
    """Validate + extract every member in one forward pass (streaming-safe).

    P1-19: streaming (``r|``) zstd tars cannot seek backwards, so
    ``getmembers()`` + ``extractall()`` raises ``StreamError``; iterate members
    and extract each one instead.

    P1-6: this is the Python <3.12 fallback (no ``filter="data"``), so it must
    enforce the safety checks itself: reject symlink/hardlink/device members and
    verify the resolved destination path stays strictly inside ``dst_dir``
    (defends against a symlink member followed by a write through that link).
    """
    dst_real = os.path.realpath(dst_dir)
    for m in tf:
        parts = m.name.split("/")
        if m.name.startswith("/") or ".." in parts:
            raise ValueError(f"Unsafe tar member path: {m.name!r}")
        if m.issym() or m.islnk() or m.isdev():
            raise ValueError(
                f"Unsafe tar member type (link/device not allowed): {m.name!r}"
            )
        target_real = os.path.realpath(os.path.join(dst_real, m.name))
        if target_real != dst_real and not target_real.startswith(dst_real + os.sep):
            raise ValueError(
                f"Tar member escapes destination directory: {m.name!r}"
            )
        tf.extract(m, dst_dir)


def _extract_tar(tar_path: Path, dst_dir: Path) -> None:
    with _open_tar_reader(tar_path) as tf:
        try:
            tf.extractall(dst_dir, filter="data")
        except TypeError:  # Python < 3.12 has no filter argument
            _extract_tar_single_pass(tf, dst_dir)


def pack_directory_to_tar(src_dir: str | Path, tar_path: str | Path) -> Path:
    """Stream-pack a directory into one .tar/.tar.gz/.tar.zst archive (atomic replace).

    Used for the persistent ``xla_cache.tar`` that survives ephemeral Kaggle leases.
    """
    src_dir = Path(src_dir)
    tar_path = Path(tar_path)
    _tar_directory(src_dir, tar_path)
    return tar_path


def extract_tar_to_directory(tar_path: str | Path, dst_dir: str | Path) -> None:
    """Extract a .tar/.tar.gz/.tar.zst archive into ``dst_dir`` (zstd streams)."""
    _extract_tar(Path(tar_path), Path(dst_dir))


def download_file(
    url: str,
    dst_path: str | Path,
    *,
    timeout: float = 300,
    verify_tar: bool = False,
) -> Path:
    """Stream-download an arbitrary file (e.g. ``xla_cache.tar``) atomically with retries.

    Env credentials (CP_HKUB_*) are used when present and never logged. Raises
    ``FileNotFoundError`` on HTTP 404 so callers can treat "no cache yet" cleanly.
    """
    return _http_download_to_file(
        url, Path(dst_path), timeout=timeout, verify_tar=verify_tar
    )


def _tar_add_bytes(tf: tarfile.TarFile, name: str, data: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(data)
    info.mtime = int(time.time())
    tf.addfile(info, io.BytesIO(data))


def _save_jax_checkpoint_tar_streaming(
    path: Path,
    params: dict[str, Any],
    opt_state: Any,
    cfg: Any,
    *,
    step: int,
    tokens_seen: int,
    val_ppl: Optional[float],
    best_val_ppl: Optional[float],
    rng_key: Any,
    data_state: Optional[dict[str, Any]],
    param_counts: Optional[dict[str, int]],
    canon_table: Optional[np.ndarray],
    sb_byte_ids: Optional[np.ndarray] = None,
    sb_byte_mask: Optional[np.ndarray] = None,
    hadasmooth_folded: bool = False,
    extra_meta: Optional[dict[str, Any]],
) -> Path:
    """Write a .tar checkpoint in ONE pass, streaming members straight into the archive.

    Serializes and writes one archive member at a time (params, then opt_state, then
    canon_table, then meta.json) and releases each member buffer before building the
    next, keeping peak host RAM bounded to a single member instead of holding both
    params and optimizer state serialized in memory simultaneously. ``.tar.zst`` /
    ``.tzst`` paths stream through a zstd compressor in the same single pass.
    """
    eff_hs_folded = bool(hadasmooth_folded) or bool(getattr(params, "_hadasmooth_folded", False))
    sb_vocab = int(cfg.vocab_size) if (cfg is not None and hasattr(cfg, "vocab_size")) else None
    sb_ids_norm, sb_mask_norm = _normalize_sb_buffers(sb_byte_ids, sb_byte_mask, vocab_size=sb_vocab)
    meta: dict[str, Any] = {
        "format": "jax_pretrain_checkpoint",
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "config": cfg.to_dict() if (cfg is not None and hasattr(cfg, "to_dict")) else None,
        "step": int(step),
        "tokens_seen": int(tokens_seen),
        "val_ppl": val_ppl,
        "best_val_ppl": best_val_ppl,
        "param_counts": param_counts or {},
        "rng_key": _serialize_rng_key(rng_key),
        "data_state": _to_jsonable(data_state) if data_state is not None else None,
        "hadasmooth_folded": eff_hs_folded,
        "files": {},
        "opt_treedef_spec": None,
    }
    if extra_meta:
        meta["extra"] = _to_jsonable(extra_meta)
    member_sha256: dict[str, str] = {}

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _unique_tmp_path(path)
    try:
        with _open_tar_writer(tmp, path.name) as tf:
            # 1. Model parameters (ONE batched device_get for the whole dict)
            import jax

            params = jax.device_get(params)
            arrays = {k: _as_contiguous_preserve_0d(_param_to_numpy(v)) for k, v in params.items()}
            try:
                from safetensors.numpy import save as st_save_bytes

                params_bytes = st_save_bytes(arrays)
                params_name = "params.safetensors"
            except Exception:
                buf = io.BytesIO()
                np.savez(buf, **arrays)
                params_bytes = buf.getvalue()
                params_name = "params.npz"
            del arrays
            meta["files"]["params"] = params_name
            member_sha256[params_name] = _sha256_bytes(params_bytes)
            _tar_add_bytes(tf, params_name, params_bytes)
            del params_bytes

            # 2. Optimizer state (serialized only after params buffer is freed)
            if opt_state is not None:
                opt_arrays, opt_info = _opt_state_arrays(opt_state)
                buf = io.BytesIO()
                np.savez(buf, **opt_arrays)
                del opt_arrays
                opt_bytes = buf.getvalue()
                del buf
                member_sha256["opt_state.npz"] = _sha256_bytes(opt_bytes)
                _tar_add_bytes(tf, "opt_state.npz", opt_bytes)
                del opt_bytes
                meta["files"]["opt_state"] = "opt_state.npz"
                meta["opt_treedef_spec"] = opt_info

            # 3. Optional canonicalization table
            if canon_table is not None:
                buf = io.BytesIO()
                np.save(buf, np.asarray(canon_table, dtype=np.int64))
                canon_bytes = buf.getvalue()
                del buf
                member_sha256["canon_table.npy"] = _sha256_bytes(canon_bytes)
                _tar_add_bytes(tf, "canon_table.npy", canon_bytes)
                del canon_bytes
                meta["files"]["canon_table"] = "canon_table.npy"

            # 3b. Optional Spelling Bee UTF-8 byte tables
            if sb_ids_norm is not None and sb_mask_norm is not None:
                for _logical, _fname, _arr in (
                    ("sb_byte_ids", "sb_byte_ids.npy", sb_ids_norm),
                    ("sb_byte_mask", "sb_byte_mask.npy", sb_mask_norm),
                ):
                    buf = io.BytesIO()
                    np.save(buf, _arr)
                    b_bytes = buf.getvalue()
                    del buf
                    member_sha256[_fname] = _sha256_bytes(b_bytes)
                    _tar_add_bytes(tf, _fname, b_bytes)
                    del b_bytes
                    meta["files"][_logical] = _fname

            # 4. Metadata written last once all member filenames are finalized
            meta["member_sha256"] = member_sha256
            meta_bytes = json.dumps(meta, indent=2, sort_keys=True).encode("utf-8")
            _tar_add_bytes(tf, "meta.json", meta_bytes)
        os.replace(tmp, path)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return path


def save_jax_checkpoint(
    path: str | Path,
    params: dict[str, Any],
    opt_state: Any = None,
    cfg: Any = None,
    *,
    step: int,
    tokens_seen: int,
    val_ppl: Optional[float] = None,
    best_val_ppl: Optional[float] = None,
    rng_key: Any = None,
    data_state: Optional[dict[str, Any]] = None,
    param_counts: Optional[dict[str, int]] = None,
    canon_table: Optional[np.ndarray] = None,
    sb_byte_ids: Optional[np.ndarray] = None,
    sb_byte_mask: Optional[np.ndarray] = None,
    hadasmooth_folded: bool = False,
    export_pt: bool = False,
    pt_filename: str = "model.pt",
    pt_unfused: bool = False,
    pt_dtype: str = "fp32",
    optimizer_state_dict: Any = None,
    extra_meta: Optional[dict[str, Any]] = None,
) -> Path:
    """Save a full JAX training checkpoint (params + Optax state + meta) atomically.

    ``path`` may be:
      - a directory (created if missing): writes ``params.safetensors`` (or ``params.npz``),
        ``opt_state.npz``, ``canon_table.npy`` (if given), ``meta.json``, and optionally
        ``model.pt`` (PyTorch export) inside it;
      - a ``.tar`` / ``.tar.gz`` file: builds the same file set in a temp dir and packs
        it into a single archive ( convenient for cp.hkub.us upload as
        ``ckpt_latest_jax.tar``).

    Returns the path written.
    """
    path = Path(path)
    is_tar = path.name.endswith(_JAX_TAR_SUFFIXES)
    if is_tar:
        if not export_pt:
            # Single-pass streaming tar (no mkdtemp build dir + re-read): 1x disk IO
            # instead of 3x for multi-GB checkpoints.
            return _save_jax_checkpoint_tar_streaming(
                path,
                params,
                opt_state,
                cfg,
                step=step,
                tokens_seen=tokens_seen,
                val_ppl=val_ppl,
                best_val_ppl=best_val_ppl,
                rng_key=rng_key,
                data_state=data_state,
                param_counts=param_counts,
                canon_table=canon_table,
                sb_byte_ids=sb_byte_ids,
                sb_byte_mask=sb_byte_mask,
                hadasmooth_folded=hadasmooth_folded,
                extra_meta=extra_meta,
            )
        tmp_dir = Path(tempfile.mkdtemp(prefix="jax_ckpt_build_"))
        try:
            _save_jax_checkpoint_dir(
                tmp_dir, params, opt_state, cfg,
                step=step, tokens_seen=tokens_seen, val_ppl=val_ppl,
                best_val_ppl=best_val_ppl, rng_key=rng_key, data_state=data_state,
                param_counts=param_counts, canon_table=canon_table,
                sb_byte_ids=sb_byte_ids, sb_byte_mask=sb_byte_mask,
                hadasmooth_folded=hadasmooth_folded, export_pt=export_pt,
                pt_filename=pt_filename, pt_unfused=pt_unfused, pt_dtype=pt_dtype,
                optimizer_state_dict=optimizer_state_dict, extra_meta=extra_meta,
            )
            _tar_directory(tmp_dir, path)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
    else:
        if path.exists() and path.is_file():
            raise ValueError(f"Checkpoint path {path} exists and is a file (not a .tar)")
        _save_jax_checkpoint_dir(
            path, params, opt_state, cfg,
            step=step, tokens_seen=tokens_seen, val_ppl=val_ppl,
            best_val_ppl=best_val_ppl, rng_key=rng_key, data_state=data_state,
            param_counts=param_counts, canon_table=canon_table,
            sb_byte_ids=sb_byte_ids, sb_byte_mask=sb_byte_mask,
            hadasmooth_folded=hadasmooth_folded, export_pt=export_pt,
            pt_filename=pt_filename, pt_unfused=pt_unfused, pt_dtype=pt_dtype,
            optimizer_state_dict=optimizer_state_dict, extra_meta=extra_meta,
        )
    return path


def load_jax_checkpoint(
    path: str | Path,
    *,
    load_opt_state: bool = True,
    device: Any = None,
    reference_params: Optional[dict[str, Any]] = None,
    strict_reference: bool = False,
    numpy_only: bool = False,
) -> dict[str, Any]:
    """Load a checkpoint written by ``save_jax_checkpoint`` (directory or .tar archive).

    Returns a dict with keys: ``params`` (dict[str, jax.Array]), ``opt_state`` (restored
    Optax pytree or None), ``canon_table`` (int64 numpy or None), ``rng_key`` (restored
    JAX PRNG key or None), ``meta`` (raw meta.json dict), ``config``, ``step``,
    ``tokens_seen``, ``val_ppl``, ``best_val_ppl``, ``param_counts``, ``data_state``,
    and ``path``.
    """
    path = Path(path)
    tmp_dir: Optional[Path] = None
    if path.is_file() and path.name.endswith(_JAX_TAR_SUFFIXES):
        tmp_dir = Path(tempfile.mkdtemp(prefix="jax_ckpt_extract_"))
        try:
            _extract_tar(path, tmp_dir)
            root = tmp_dir
            # Support archives that wrap everything in a single top-level directory.
            children = [c for c in root.iterdir()]
            if len(children) == 1 and children[0].is_dir():
                root = children[0]
            return _load_jax_checkpoint_dir(
                root, path, load_opt_state, device, reference_params, strict_reference,
                numpy_only=numpy_only,
            )
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
    if not path.is_dir():
        raise FileNotFoundError(f"JAX checkpoint not found or unsupported: {path}")
    return _load_jax_checkpoint_dir(
        path, path, load_opt_state, device, reference_params, strict_reference,
        numpy_only=numpy_only,
    )


def load_checkpoint_for_export(path: str | Path) -> dict[str, Any]:
    """Load a JAX checkpoint as pure numpy (never initializes a TPU/JAX backend).

    Used by the isolated ``.pt`` export subprocess so it cannot lock or probe the
    TPU owned by the training process (P1-2).
    """
    return load_jax_checkpoint(path, load_opt_state=False, numpy_only=True)


def _verify_member_hashes(root: Path, meta: dict[str, Any]) -> None:
    expected_map = meta.get("member_sha256")
    if not isinstance(expected_map, dict) or not expected_map:
        return  # backwards-compatible with legacy checkpoints lacking hashes
    files_map = meta.get("files") if isinstance(meta.get("files"), dict) else {}
    for key, expected in expected_map.items():
        candidates = [str(key)]
        mapped = files_map.get(key)
        if isinstance(mapped, str):
            candidates.append(mapped)
        found: Optional[Path] = None
        for name in candidates:
            p = root / name
            if p.is_file():
                found = p
                break
        if found is None:
            raise ValueError(
                f"Checkpoint member {key!r} listed in member_sha256 is missing from {root}"
            )
        actual = _sha256_file(found)
        if actual.lower() != str(expected).lower():
            raise ValueError(
                f"Checkpoint member {found.name!r} sha256 mismatch: "
                f"expected {expected}, got {actual}"
            )


def _load_jax_checkpoint_dir(
    root: Path,
    original_path: Path,
    load_opt_state: bool,
    device: Any,
    reference_params: Optional[dict[str, Any]] = None,
    strict_reference: bool = False,
    *,
    numpy_only: bool = False,
) -> dict[str, Any]:
    meta_path = root / "meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"meta.json not found in checkpoint {root}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if not isinstance(meta, dict):
        raise ValueError(f"Invalid meta.json in checkpoint {root}")
    _verify_member_hashes(root, meta)

    params_np = _load_params_file(root, meta)
    if reference_params is not None:
        params_np = align_param_scalar_shapes(params_np, reference_params)
        if strict_reference:
            validate_param_shapes(params_np, reference_params)
    if numpy_only:
        params = {k: np.asarray(v) for k, v in params_np.items()}
    else:
        import jax
        import jax.numpy as jnp

        if device is not None:
            params = {k: jax.device_put(jnp.asarray(v), device) for k, v in params_np.items()}
        else:
            params = {k: jnp.asarray(v) for k, v in params_np.items()}

    opt_state = None
    if load_opt_state and (root / "opt_state.npz").is_file():
        opt_state = _load_opt_state(root / "opt_state.npz")

    canon_table = None
    if (root / "canon_table.npy").is_file():
        canon_table = np.load(root / "canon_table.npy", allow_pickle=False)

    sb_byte_ids = None
    sb_byte_mask = None
    if (root / "sb_byte_ids.npy").is_file() and (root / "sb_byte_mask.npy").is_file():
        sb_byte_ids = np.load(root / "sb_byte_ids.npy", allow_pickle=False)
        sb_byte_mask = np.load(root / "sb_byte_mask.npy", allow_pickle=False)

    return {
        "params": params,
        "opt_state": opt_state,
        "canon_table": canon_table,
        "sb_byte_ids": sb_byte_ids,
        "sb_byte_mask": sb_byte_mask,
        "hadasmooth_folded": bool(meta.get("hadasmooth_folded", False)),
        "rng_key": (
            meta.get("rng_key") if numpy_only else _deserialize_rng_key(meta.get("rng_key"))
        ),
        "meta": meta,
        "config": meta.get("config"),
        "step": meta.get("step"),
        "tokens_seen": meta.get("tokens_seen"),
        "val_ppl": meta.get("val_ppl"),
        "best_val_ppl": meta.get("best_val_ppl"),
        "param_counts": meta.get("param_counts"),
        "data_state": meta.get("data_state"),
        "path": str(original_path),
    }


# ---------------------------------------------------------------------------
# 6. HTTP transport (upload / download) — credentials from env, never logged
# ---------------------------------------------------------------------------


def _is_transient_http_status(status: int) -> bool:
    return status == 429 or 500 <= status < 600


def _verify_tar_checkpoint(tar_path: Path) -> None:
    """Validate that a downloaded tar archive is readable and contains valid meta.json.

    P1-5: the whole archive is consumed (every member header + payload is read
    through to the end-of-archive marker), so a truncated tar -- where the
    leading ``meta.json`` is intact but the tail is cut off -- is detected here
    instead of passing verification and failing later in ``load_jax_checkpoint``.
    """
    try:
        # P1-18: sniff zstd magic bytes so in-flight `*.tar.zst.*.tmp` downloads
        # verify cleanly (name suffixes and tarfile.is_tarfile both miss them).
        if not _is_zstd_tar(tar_path) and not tarfile.is_tarfile(tar_path):
            raise ValueError(f"Downloaded file is not a valid tar archive: {tar_path.name}")
        with _open_tar_reader(tar_path) as tf:
            meta_bytes: Optional[bytes] = None
            member_hashes: dict[str, str] = {}
            # Stream-safe full pass: reading every member's payload forces the
            # reader through the entire archive, so truncation anywhere (including
            # the tail after meta.json) raises tarfile.ReadError here.
            for m in tf:
                norm = m.name.lstrip("./")
                if norm == "meta.json" or norm.endswith("/meta.json"):
                    if not m.isfile():
                        raise ValueError(f"Downloaded tar archive has a non-file meta.json: {tar_path.name}")
                    fobj = tf.extractfile(m)
                    if fobj is None:
                        raise ValueError(f"Failed to read meta.json from tar archive: {tar_path.name}")
                    meta_bytes = fobj.read()
                elif m.isfile():
                    # Consume + hash the payload so truncation mid-archive and
                    # payload bit-flips are both detected (P1-5).
                    fobj = tf.extractfile(m)
                    if fobj is not None:
                        hasher = hashlib.sha256()
                        while True:
                            chunk = fobj.read(1 << 20)
                            if not chunk:
                                break
                            hasher.update(chunk)
                        member_hashes[norm] = hasher.hexdigest()
            if meta_bytes is None:
                raise ValueError(f"Downloaded tar archive missing meta.json: {tar_path.name}")
            meta = json.loads(meta_bytes.decode("utf-8"))
            if not isinstance(meta, dict):
                raise ValueError(f"Invalid meta.json payload in tar archive: {tar_path.name}")
            expected_map = meta.get("member_sha256")
            if isinstance(expected_map, dict) and expected_map:
                files_map = meta.get("files") if isinstance(meta.get("files"), dict) else {}
                for key, expected in expected_map.items():
                    actual = member_hashes.get(str(key))
                    if actual is None:
                        mapped = files_map.get(key)
                        if isinstance(mapped, str):
                            actual = member_hashes.get(mapped.lstrip("./"))
                    if actual is None:
                        raise ValueError(
                            f"Downloaded tar archive missing hashed member {key!r}: {tar_path.name}"
                        )
                    if actual.lower() != str(expected).lower():
                        raise ValueError(
                            f"Downloaded tar archive member {key!r} sha256 mismatch "
                            f"(expected {expected}, got {actual}): {tar_path.name}"
                        )
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(
            f"Invalid tar archive {tar_path.name}: {type(exc).__name__}: {exc}"
        ) from exc


def _verify_dir_checkpoint(dir_path: Path) -> None:
    meta_path = dir_path / "meta.json"
    if not meta_path.is_file():
        raise ValueError(f"meta.json not found in checkpoint directory {dir_path.name}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if not isinstance(meta, dict):
        raise ValueError(f"Invalid meta.json in checkpoint directory {dir_path.name}")
    _verify_member_hashes(dir_path, meta)


def quarantine_unreadable_checkpoints(out_dir: str | Path) -> list[Path]:
    """Rename ``ckpt*`` tar archives / dirs that fail verification to ``*.quarantine``.

    P1-21: used by the ``--resume auto`` fallback so a truncated/abandoned
    upload cannot kill the next lease before step 1. Only files that look like
    checkpoint archives are considered (never ``xla_cache.tar``, ``*.tmp``,
    ``*.pt`` or already-quarantined files). Returns the quarantined paths.
    """
    out_dir = Path(out_dir)
    quarantined: list[Path] = []
    if not out_dir.is_dir():
        return quarantined
    for p in sorted(out_dir.iterdir()):
        name = p.name
        if not name.startswith("ckpt"):
            continue
        if name.endswith((".tmp", ".quarantine", ".pt")):
            continue
        is_tar = p.is_file() and name.endswith((".tar", ".tar.gz", ".tgz", ".tar.zst", ".tzst"))
        is_dir = p.is_dir()
        if not (is_tar or is_dir):
            continue
        try:
            if is_dir:
                _verify_dir_checkpoint(p)
            else:
                _verify_tar_checkpoint(p)
        except Exception:
            dst = p.with_name(name + ".quarantine")
            try:
                os.replace(p, dst)
                quarantined.append(dst)
            except OSError:
                pass
    return quarantined


def _http_put_file(
    local_path: str | Path,
    remote_url: str,
    timeout: float = 600,
    max_retries: int = 3,
    backoff_s: float = 1.0,
) -> None:
    """HTTP PUT a local file to remote_url with retries on transient errors.

    Credentials are read from CP_HKUB_TOKEN / CP_HKUB_AUTH / CP_HKUB_USER+CP_HKUB_PASS
    and passed via headers or curl stdin config (never via command-line arguments).
    Auth failures (401/403) fail immediately without retry.
    """
    local_path = Path(local_path)
    attempts = max(1, int(max_retries))
    try:
        import requests
    except ImportError:
        last_err: Optional[Exception] = None
        for attempt in range(attempts):
            try:
                _curl_put_file(local_path, remote_url, timeout)
                return
            except Exception as exc:
                last_err = exc
                if attempt + 1 < attempts:
                    time.sleep(backoff_s * (2**attempt))
        assert last_err is not None
        raise RemoteCheckpointError(
            _sanitize_message(f"HTTP PUT failed for {local_path.name}: {last_err}")
        ) from last_err

    headers = _env_auth_headers()
    auth = _env_auth_tuple()
    last_exc: Optional[Exception] = None
    for attempt in range(attempts):
        try:
            with open(local_path, "rb") as f:
                resp = requests.put(remote_url, data=f, headers=headers, auth=auth, timeout=timeout)
            status = int(getattr(resp, "status_code", 0) or 0)
            if status in (401, 403):
                raise RemoteCheckpointError(
                    _sanitize_message(
                        f"HTTP {status} authentication/authorization error uploading {local_path.name} to {remote_url}"
                    ),
                    status_code=status,
                )
            if _is_transient_http_status(status):
                last_exc = RemoteCheckpointError(
                    _sanitize_message(
                        f"HTTP {status} transient error uploading {local_path.name} to {remote_url}"
                    ),
                    status_code=status,
                )
                if attempt + 1 < attempts:
                    time.sleep(backoff_s * (2**attempt))
                    continue
                raise last_exc
            resp.raise_for_status()
            return
        except RemoteCheckpointError:
            raise
        except requests.HTTPError as exc:
            status = int(getattr(getattr(exc, "response", None), "status_code", 0) or 0)
            if status in (401, 403) or not _is_transient_http_status(status):
                raise RemoteCheckpointError(
                    _sanitize_message(f"HTTP {status or 'error'} uploading {local_path.name}: {exc}"),
                    status_code=status or None,
                ) from exc
            last_exc = exc
            if attempt + 1 < attempts:
                time.sleep(backoff_s * (2**attempt))
        except Exception as exc:
            last_exc = exc
            if attempt + 1 < attempts:
                time.sleep(backoff_s * (2**attempt))
    assert last_exc is not None
    raise RemoteCheckpointError(
        _sanitize_message(f"HTTP PUT failed after {attempts} attempts for {local_path.name}: {last_exc}")
    ) from last_exc


def _curl_put_file(local_path: Path, remote_url: str, timeout: float) -> None:
    cfg_lines: list[str] = []
    token = os.environ.get("CP_HKUB_TOKEN")
    if token:
        cfg_lines.append(f'header = "Authorization: Bearer {token}"')
    elif os.environ.get("CP_HKUB_AUTH"):
        cfg_lines.append(f'header = "Authorization: {os.environ["CP_HKUB_AUTH"]}"')
    user = os.environ.get("CP_HKUB_USER")
    if user:
        cfg_lines.append(f'user = "{user}:{os.environ.get("CP_HKUB_PASS", "")}"')
    cmd = [
        "curl", "-fsS", "-T", str(local_path), "-o", "/dev/null",
        "--max-time", str(int(timeout)), remote_url,
    ]
    stdin_data: Optional[bytes] = None
    if cfg_lines:
        cmd += ["--config", "-"]
        stdin_data = ("\n".join(cfg_lines) + "\n").encode("utf-8")
    subprocess.run(
        cmd,
        input=stdin_data,
        check=True,
        timeout=timeout + 30,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )


def _http_download_to_file(
    url: str,
    dst_path: Path,
    auth_headers: Optional[dict[str, str]] = None,
    timeout: float = 300,
    chunk_size: int = 1 << 20,
    max_retries: int = 3,
    backoff_s: float = 1.0,
    verify_tar: Optional[bool] = None,
) -> Path:
    """Stream-download url to dst_path atomically with retries and tar integrity check.

    Raises:
      - ``FileNotFoundError`` on HTTP 404 (genuinely absent remote object).
      - ``RemoteCheckpointError`` on 401/403 auth errors or persistent 5xx/network errors.
      - ``ValueError`` if a tar checkpoint fails integrity validation.
    """
    import requests

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    headers = dict(auth_headers) if auth_headers else _env_auth_headers()
    auth = None if auth_headers else _env_auth_tuple()
    want_tar_check = (
        dst_path.name.endswith(_JAX_TAR_SUFFIXES)
        if verify_tar is None
        else bool(verify_tar)
    )
    attempts = max(1, int(max_retries))
    last_exc: Optional[Exception] = None

    for attempt in range(attempts):
        tmp = _unique_tmp_path(dst_path)
        try:
            with requests.get(url, stream=True, headers=headers, auth=auth, timeout=timeout) as resp:
                status = int(getattr(resp, "status_code", 0) or 0)
                if status == 404:
                    raise FileNotFoundError(f"Remote checkpoint not found (HTTP 404): {url}")
                if status in (401, 403):
                    raise RemoteCheckpointError(
                        _sanitize_message(
                            f"HTTP {status} authentication/authorization error downloading {url}"
                        ),
                        status_code=status,
                    )
                if _is_transient_http_status(status):
                    last_exc = RemoteCheckpointError(
                        _sanitize_message(f"HTTP {status} transient error downloading {url}"),
                        status_code=status,
                    )
                    if attempt + 1 < attempts:
                        time.sleep(backoff_s * (2**attempt))
                        continue
                    raise last_exc
                resp.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=chunk_size):
                        if chunk:
                            f.write(chunk)
                    f.flush()
                    os.fsync(f.fileno())
            if want_tar_check:
                _verify_tar_checkpoint(tmp)
            os.replace(tmp, dst_path)
            return dst_path
        except (FileNotFoundError, RemoteCheckpointError, ValueError, tarfile.TarError) as exc:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            if isinstance(exc, tarfile.TarError):
                raise ValueError(
                    f"Invalid tar checkpoint from {url}: {type(exc).__name__}: {exc}"
                ) from exc
            raise
        except requests.HTTPError as exc:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            status = int(getattr(getattr(exc, "response", None), "status_code", 0) or 0)
            if status == 404:
                raise FileNotFoundError(f"Remote checkpoint not found (HTTP 404): {url}") from exc
            if status in (401, 403) or not _is_transient_http_status(status):
                raise RemoteCheckpointError(
                    _sanitize_message(f"HTTP {status or 'error'} downloading {url}: {exc}"),
                    status_code=status or None,
                ) from exc
            last_exc = exc
            if attempt + 1 < attempts:
                time.sleep(backoff_s * (2**attempt))
        except Exception as exc:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            last_exc = exc
            if attempt + 1 < attempts:
                time.sleep(backoff_s * (2**attempt))
    assert last_exc is not None
    raise RemoteCheckpointError(
        _sanitize_message(f"Failed to download {url} after {attempts} attempts: {last_exc}")
    ) from last_exc


class AsyncCheckpointUploader:
    """Background-thread HTTP PUT uploader for cp.hkub.us (Kaggle 20 GB disk safe).

    Coalesces queued uploads targeting the same ``remote_url`` so superseded
    ``ckpt_latest_jax.tar`` pointers are dropped before hitting the network and
    their local files are immediately released for disk rotation.

    Credentials come from env vars (CP_HKUB_TOKEN / CP_HKUB_AUTH / CP_HKUB_USER +
    CP_HKUB_PASS) and are never printed to logs.
    """

    def __init__(self, max_workers: int = 1, upload_timeout: float = 1800) -> None:
        if max_workers < 1:
            raise ValueError("max_workers must be >= 1")
        self._upload_timeout = float(upload_timeout)
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._queued_by_url: OrderedDict[str, tuple[str, Path, str]] = OrderedDict()
        self._pending = 0
        self._pending_path_counts: dict[Path, int] = {}
        self._errors: list[str] = []
        self._failed_urls: dict[str, str] = {}
        self._idle = threading.Event()
        self._idle.set()
        self._closed = False
        self._threads = [
            threading.Thread(target=self._worker, daemon=True, name=f"ckpt-upload-{i}")
            for i in range(max_workers)
        ]
        for t in self._threads:
            t.start()

    def submit(self, local_path: str | Path, remote_url: str) -> None:
        """Queue a file for background upload (non-blocking), coalescing same-URL entries."""
        resolved = Path(local_path).resolve()
        url_key = str(remote_url)
        with self._cond:
            if self._closed:
                raise RuntimeError("AsyncCheckpointUploader is closed")
            existing = self._queued_by_url.get(url_key)
            if existing is not None:
                # Supersede the queued upload for this remote URL and release the old path.
                _, old_resolved, _ = existing
                old_cnt = self._pending_path_counts.get(old_resolved, 0) - 1
                if old_cnt <= 0:
                    self._pending_path_counts.pop(old_resolved, None)
                else:
                    self._pending_path_counts[old_resolved] = old_cnt
                self._pending_path_counts[resolved] = (
                    self._pending_path_counts.get(resolved, 0) + 1
                )
                self._queued_by_url[url_key] = (str(local_path), resolved, url_key)
                self._queued_by_url.move_to_end(url_key)
            else:
                self._queued_by_url[url_key] = (str(local_path), resolved, url_key)
                self._pending += 1
                self._pending_path_counts[resolved] = (
                    self._pending_path_counts.get(resolved, 0) + 1
                )
                self._idle.clear()
            self._cond.notify()

    def pending_paths(self) -> set[Path]:
        """Return resolved local file paths currently queued or in-flight for upload."""
        with self._lock:
            return set(self._pending_path_counts.keys())

    def _worker(self) -> None:
        while True:
            with self._cond:
                while not self._queued_by_url and not self._closed:
                    self._cond.wait()
                if not self._queued_by_url and self._closed:
                    return
                _, item = self._queued_by_url.popitem(last=False)
            local_path, resolved_path, remote_url = item
            try:
                _http_put_file(local_path, remote_url, timeout=self._upload_timeout)
            except Exception as exc:
                msg = _sanitize_message(
                    f"upload failed for {Path(local_path).name} -> {remote_url}: {exc}"
                )
                with self._lock:
                    self._errors.append(msg)
                    self._failed_urls[remote_url] = msg
                print(f"[ckpt-upload] warning: {msg}", flush=True)
            else:
                with self._lock:
                    self._failed_urls.pop(remote_url, None)
            finally:
                with self._lock:
                    cnt = self._pending_path_counts.get(resolved_path, 0) - 1
                    if cnt <= 0:
                        self._pending_path_counts.pop(resolved_path, None)
                    else:
                        self._pending_path_counts[resolved_path] = cnt
                    self._pending -= 1
                    if self._pending <= 0:
                        self._pending = 0
                        self._idle.set()

    def wait_all(self, timeout: Optional[float] = None) -> bool:
        """Block until all submitted uploads finish. Returns True iff no unrecovered errors."""
        finished = self._idle.wait(timeout)
        with self._lock:
            has_errors = bool(self._failed_urls)
        return bool(finished and not has_errors)

    def clear_errors(self) -> None:
        with self._lock:
            self._errors.clear()
            self._failed_urls.clear()

    @property
    def errors(self) -> list[str]:
        with self._lock:
            return list(self._errors)

    @property
    def pending(self) -> int:
        with self._lock:
            return self._pending

    def close(self, timeout: float = 30.0) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()
        deadline = time.monotonic() + max(0.1, float(timeout))
        for t in self._threads:
            rem = max(0.0, deadline - time.monotonic())
            t.join(timeout=rem)

    def __enter__(self) -> "AsyncCheckpointUploader":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()


# ---------------------------------------------------------------------------
# 7. Resume download & local cleanup
# ---------------------------------------------------------------------------


def _numeric_step_checkpoints(out_dir: Path) -> list[tuple[int, Path]]:
    """Find finalized JAX ``ckpt_step_<N>`` checkpoints and return ``[(step, path)]`` sorted.

    Only matches valid finalized JAX checkpoint artifacts:
      - ``ckpt_step_<N>.tar``, ``ckpt_step_<N>.tar.gz``, ``ckpt_step_<N>.tgz`` files
      - ``ckpt_step_<N>`` directories

    Never matches ``.tmp`` partial files or PyTorch ``.pt`` exports.
    """
    out: list[tuple[int, Path, float]] = []
    if not out_dir.is_dir():
        return []
    for p in out_dir.iterdir():
        name = p.name
        if not name.startswith(_CKPT_STEP_RE_PREFIX):
            continue
        rest = name[len(_CKPT_STEP_RE_PREFIX):]
        step_str: Optional[str] = None
        if p.is_dir():
            if rest.isdigit():
                step_str = rest
        elif p.is_file():
            for sfx in _JAX_TAR_SUFFIXES:
                if rest.endswith(sfx):
                    cand = rest[: -len(sfx)]
                    if cand.isdigit():
                        step_str = cand
                    break
        if step_str is not None:
            try:
                mtime = p.stat().st_mtime
            except OSError:
                continue
            out.append((int(step_str), p, mtime))
    out.sort(key=lambda tup: (tup[0], tup[2]))
    return [(tup[0], tup[1]) for tup in out]


def _read_checkpoint_step(path: Path) -> Optional[int]:
    """Read the integer ``step`` from a local JAX checkpoint's ``meta.json``, or None if unreadable."""
    try:
        if path.is_dir():
            meta_file = path / "meta.json"
            if not meta_file.is_file():
                return None
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
        elif path.is_file():
            # P1-18: sniff zstd magic so .tar.zst checkpoints (and in-flight
            # .tmp downloads) are readable; iterate members stream-safely.
            if not _is_zstd_tar(path) and not tarfile.is_tarfile(path):
                return None
            with _open_tar_reader(path) as tf:
                meta = None
                for m in tf:  # single forward pass; no getmembers() on streams
                    norm = m.name.lstrip("./")
                    if norm == "meta.json" or norm.endswith("/meta.json"):
                        if not m.isfile():
                            return None
                        fobj = tf.extractfile(m)
                        if fobj is None:
                            return None
                        meta = json.loads(fobj.read().decode("utf-8"))
                        break
                if meta is None:
                    return None
        else:
            return None
        if isinstance(meta, dict) and meta.get("step") is not None:
            return int(meta["step"])
    except Exception:
        return None
    return None


def find_latest_checkpoint(out_dir: str | Path) -> Optional[Path]:
    """Return the newest local JAX checkpoint by comparing ``meta.json`` step metadata.

    Compares ``ckpt_latest_jax*`` / ``ckpt_latest`` against finalized ``ckpt_step_N``
    checkpoints so a newer finalized ``ckpt_step_N`` is never shadowed by a stale or
    corrupt ``ckpt_latest_jax.tar`` (e.g. if a crash interrupted the link/rename).
    Ties break in favor of ``ckpt_latest_jax*``. Never returns ``.pt`` or ``.tmp`` files.
    """
    out_dir = Path(out_dir)
    latest_candidates: list[Path] = []
    for name in (
        "ckpt_latest_jax.tar",
        "ckpt_latest_jax.tar.gz",
        "ckpt_latest_jax.tgz",
    ):
        p = out_dir / name
        if p.is_file():
            latest_candidates.append(p)
    latest_dir = out_dir / "ckpt_latest"
    if latest_dir.is_dir():
        latest_candidates.append(latest_dir)

    step_ckpts = _numeric_step_checkpoints(out_dir)

    # Build ranked entries: (has_valid_meta, step_value, is_latest_alias, mtime, path)
    # Valid meta.json beats corrupt/unreadable files; higher step always wins;
    # exact step ties prefer the canonical ckpt_latest_jax* alias.
    ranked: list[tuple[int, int, int, float, Path]] = []
    for p in latest_candidates:
        try:
            mtime = p.stat().st_mtime
        except OSError:
            continue
        meta_step = _read_checkpoint_step(p)
        if meta_step is not None:
            ranked.append((1, meta_step, 1, mtime, p))
        else:
            ranked.append((0, -1, 1, mtime, p))

    for fname_step, p in step_ckpts:
        try:
            mtime = p.stat().st_mtime
        except OSError:
            continue
        meta_step = _read_checkpoint_step(p)
        if meta_step is not None:
            ranked.append((1, meta_step, 0, mtime, p))
        else:
            # Non-tar / mock placeholder files in unit tests fall back to filename step
            # only when no valid-metadata checkpoint exists.
            ranked.append((0, int(fname_step), 0, mtime, p))

    if not ranked:
        return None
    # When no candidate has valid meta.json (mock placeholder files), preserve
    # legacy precedence: ckpt_latest_jax* alias first, else highest filename step,
    # but skip structurally unreadable directories / empty files so --resume auto
    # does not pick a candidate that immediately fails with FileNotFoundError (P2-9).
    def _fallback_usable(candidate: Path) -> bool:
        try:
            if candidate.is_dir():
                meta_file = candidate / "meta.json"
                if not meta_file.is_file():
                    return False
                parsed = json.loads(meta_file.read_text(encoding="utf-8"))
                return isinstance(parsed, dict)
            if candidate.is_file():
                return candidate.stat().st_size > 0
        except Exception:
            return False
        return False

    if not any(r[0] == 1 for r in ranked):
        usable_latest = [p for p in latest_candidates if _fallback_usable(p)]
        if usable_latest:
            return usable_latest[0]
        usable_steps = [p for _, p in step_ckpts if _fallback_usable(p)]
        if usable_steps:
            return usable_steps[-1]
        return None

    ranked.sort(key=lambda r: (r[0], r[1], r[2], r[3]))
    return ranked[-1][4]


def _join_url_path(base_url: str, name: str) -> str:
    """Append a path segment to a URL, preserving query string / fragment (P2-49).

    The old ``base.rstrip("/") + "/" + name`` mangled URLs carrying a query
    string (``https://h/put?token=abc`` became ``...?token=abc/ckpt.tar``).
    """
    parts = urllib.parse.urlsplit(base_url)
    new_path = parts.path.rstrip("/") + "/" + urllib.parse.quote(name)
    return urllib.parse.urlunsplit(
        (parts.scheme, parts.netloc, new_path, parts.query, parts.fragment)
    )


def download_checkpoint(
    url_or_path: str,
    dst_dir: str | Path,
    auth_headers: Optional[dict[str, str]] = None,
    backup_url: Optional[str] = None,
    timeout: float = 300,
) -> Optional[Path]:
    """Resolve ``--resume <url_or_path>`` to a local JAX checkpoint Path (or None for ``"auto"``).

    - ``http(s)://...``: stream-download atomically into ``dst_dir`` (env credentials
      used when ``auth_headers`` is None; never logged).
    - ``"auto"``: search ``dst_dir`` for ``ckpt_latest_jax.tar`` / ``ckpt_latest_jax.tar.gz`` /
      ``ckpt_latest_jax.tgz`` / ``ckpt_latest`` dir / newest finalized ``ckpt_step_*``;
      if nothing local and ``backup_url`` is given, try ``<backup_url>/ckpt_latest_jax.tar``,
      ``.tar.gz``, and ``.tgz``. Returns ``None`` if no checkpoint exists locally or remotely
      (never falls back to ``.pt`` files).
    - otherwise: treated as a local path (raises ``FileNotFoundError`` if missing).
    """
    dst_dir = Path(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    s = str(url_or_path).strip()

    if s.startswith("http://") or s.startswith("https://"):
        name = Path(urllib.parse.urlsplit(s).path).name or "checkpoint.tar"
        return _http_download_to_file(s, dst_dir / name, auth_headers=auth_headers, timeout=timeout)

    if s.lower() == "auto":
        found = find_latest_checkpoint(dst_dir)
        if found is not None:
            return found
        if backup_url:
            last_verify_exc: Optional[Exception] = None
            for name in ("ckpt_latest_jax.tar", "ckpt_latest_jax.tar.gz", "ckpt_latest_jax.tgz"):
                try:
                    return _http_download_to_file(
                        _join_url_path(backup_url, name), dst_dir / name,
                        auth_headers=auth_headers, timeout=timeout,
                    )
                except FileNotFoundError:
                    continue
                except (ValueError, tarfile.TarError) as exc:
                    # P2-10: a corrupt/truncated remote name must fall through to
                    # the remaining candidate names (and finally clean fallback to
                    # a fresh start) instead of killing --resume auto.
                    last_verify_exc = exc
                    print(
                        f"[ckpt] warning: remote checkpoint {name} failed verification "
                        f"({_sanitize_message(str(exc))}); trying next name",
                        flush=True,
                    )
                    continue
            if last_verify_exc is not None:
                print(
                    "[ckpt] warning: no valid remote checkpoint found under backup_url "
                    f"({_sanitize_message(str(last_verify_exc))}); starting fresh",
                    flush=True,
                )
        return None

    p = Path(s).expanduser()
    if not p.exists():
        raise FileNotFoundError(f"Resume checkpoint not found: {p}")
    return p.resolve()


def cleanup_old_checkpoints(
    out_dir: str | Path,
    keep_last: int = 1,
    protected_paths: Optional[Iterable[str | Path]] = None,
) -> list[Path]:
    """Delete all but the newest ``keep_last`` finalized ``ckpt_step_*`` checkpoints in ``out_dir``.

    Keeps ``ckpt_latest*`` files untouched (they are the resume pointers), ignores
    ``.pt`` files, prunes stale orphaned ``ckpt_*.tmp`` and ``*.quarantine``
    artifacts (P2-12), and never deletes any path in ``protected_paths``
    (e.g. files queued or in-flight in ``AsyncCheckpointUploader``). Returns the
    list of deleted paths. Keeps /kaggle/working well under the 20 GB limit.
    """
    out_dir = Path(out_dir)
    if keep_last <= 0:
        return []
    protected: set[Path] = set()
    if protected_paths:
        for pp in protected_paths:
            protected.add(Path(pp).resolve())
    step_ckpts = _numeric_step_checkpoints(out_dir)
    deleted: list[Path] = []

    def _delete_path(p: Path) -> None:
        if p.resolve() in protected:
            return
        try:
            if p.is_dir():
                shutil.rmtree(p)
            else:
                p.unlink()
            deleted.append(p)
        except OSError as err:
            print(f"[ckpt-rotate] warning: failed to delete {p.name}: {err}", flush=True)

    # P2-12: prune stale tmp / quarantine artifacts even when no old step
    # checkpoint is being rotated out (e.g. after a SIGKILL).
    if out_dir.is_dir():
        cur_pid = os.getpid()
        for p in sorted(out_dir.iterdir()):
            name = p.name
            if not name.startswith("ckpt"):
                continue
            if name.endswith(".quarantine"):
                _delete_path(p)
                continue
            if not name.endswith(".tmp") or not p.is_file():
                continue
            # Protect in-flight temp files owned by THIS process (pid or host tag).
            segs = name.split(".")
            if any(seg == str(cur_pid) or seg.startswith(f"{cur_pid}.pi") for seg in segs):
                continue
            _delete_path(p)

    if len(step_ckpts) > keep_last:
        for _, p in step_ckpts[:-keep_last]:
            _delete_path(p)
    return deleted


# ---------------------------------------------------------------------------
# Isolated .pt export CLI (run as a subprocess so torch never enters the
# JAX training process — torch/torch_xla conflicts with JAX on Kaggle TPU VMs)
# ---------------------------------------------------------------------------


def _export_pt_cli_main(argv: Optional[list[str]] = None) -> int:
    """CLI: ``python -m jax_pretrain.checkpoint --export-pt-from <jax_ckpt.tar> --out <model.pt>``.

    Loads a JAX checkpoint (``.tar`` or directory) and writes a PyTorch ``.pt``
    export. Runs in its own process so ``import torch`` here never pollutes the
    JAX training process.
    """
    import argparse

    # P1-2: this export process must never initialize a TPU backend (it runs
    # while the trainer owns the TPU) and loads checkpoints as pure numpy.
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ.setdefault("JAX_PLATFORM_NAME", "cpu")

    p = argparse.ArgumentParser(description="Export a JAX checkpoint to PyTorch .pt (isolated subprocess).")
    p.add_argument("--export-pt-from", required=True, help="Path to JAX checkpoint (.tar or dir)")
    p.add_argument("--out", required=True, help="Output .pt path")
    p.add_argument("--unfused", action="store_true", help="Export unfused state dict")
    p.add_argument("--dtype", default="fp32", choices=["fp32", "bf16"])
    args = p.parse_args(argv)

    from config import ModelConfig

    data = load_checkpoint_for_export(args.export_pt_from)
    cfg_dict = data.get("config")
    if isinstance(cfg_dict, dict):
        cfg = ModelConfig.from_dict(cfg_dict)
    else:
        cfg = cfg_dict
    meta = data.get("meta") or {}
    export_pytorch_checkpoint(
        args.out,
        data["params"],
        cfg,
        step=int(meta.get("step") or 0),
        tokens_seen=int(meta.get("tokens_seen") or 0),
        val_ppl=meta.get("val_ppl"),
        best_val_ppl=meta.get("best_val_ppl"),
        param_counts=meta.get("param_counts"),
        canon_table=data.get("canon_table"),
        sb_byte_ids=data.get("sb_byte_ids"),
        sb_byte_mask=data.get("sb_byte_mask"),
        hadasmooth_folded=bool(data.get("hadasmooth_folded", False)),
        unfused=args.unfused,
        dtype=args.dtype,
    )
    print(f"[ckpt-export] wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    import sys as _sys

    _sys.exit(_export_pt_cli_main())
