"""Fast PyTorch trainer for plain_50m, looped_50m, and looped_engram_50m.

Features:
  - bf16/fp16 mixed precision on CUDA (fp32 fallback on CPU).
  - Optional torch.compile (disable with --no-compile for safe GPU compatibility).
  - Gradient checkpointing and gradient accumulation.
  - Warmup-Stable-Decay (WSD) or Cosine learning rate schedule (saves ckpt_stable_end.pt).
  - AdamW or Muon+AdamW hybrid optimizer (--optimizer adamw|muon).
  - Pre-tokenized uint32 .bin memmap shard loader (--data-path) with weighted multi-source
    mixing & async prefetching, plus HF streaming fallback and --synthetic smoke mode.
  - Atomic checkpointing, --resume auto, and optional --backup-url / --backup-dir hooks.
"""

from __future__ import annotations

import argparse
import errno
import inspect
import json
import math
import os
import random
import shutil
import subprocess
import threading
import time
import urllib.parse
import uuid
import warnings
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any, Callable, Optional

import torch
import torch.nn as nn

from config import (
    ModelConfig,
    get_preset_config,
    loop_curriculum_num_loops,
    resolve_loop_curriculum,
)
from data import BinShardStream, CUDAStreamPrefetcher, parse_source_weights
from fp8_utils import apply_fp8_training, refresh_fp8_weights
from model import (
    QUAD_C_DET_PROJ_MAX,
    QUAD_C_DET_PROJ_MIN,
    build_model,
    count_parameters,
)
from optim import (
    build_optimizer,
    combined_grad_norms,
    load_optimizer_state_compat,
    resolve_fp8_ce_flag,
)
from tokenizer_utils import load_qwen_tokenizer


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def wsd_lr_multiplier(
    step: int,
    total_steps: int,
    warmup_steps: int,
    decay_steps: int,
    min_lr_ratio: float = 0.0,
    decay_shape: str = "linear",
) -> float:
    """Warmup-Stable-Decay (WSD) LR schedule multiplier in [min_lr_ratio, 1.0]."""
    if total_steps <= 1:
        return 1.0
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    decay_start = max(warmup_steps, total_steps - decay_steps)
    if step < decay_start or decay_steps <= 0:
        return 1.0
    if decay_steps == 1:
        progress = 1.0
    else:
        progress = min(1.0, float(step - decay_start) / float(decay_steps - 1))
    if decay_shape == "linear":
        factor = 1.0 - progress
    elif decay_shape == "cosine":
        factor = 0.5 * (1.0 + math.cos(math.pi * progress))
    else:
        raise ValueError(f"Unknown wsd decay_shape {decay_shape!r}. Expected 'linear' or 'cosine'.")
    return min_lr_ratio + (1.0 - min_lr_ratio) * factor


def cosine_lr_multiplier(
    step: int,
    total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float = 0.0,
) -> float:
    """Linear warmup + cosine decay LR multiplier in [min_lr_ratio, 1.0]."""
    if total_steps <= 1:
        return 1.0
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    decay_len = total_steps - warmup_steps
    if decay_len <= 1:
        progress = 1.0
    else:
        progress = min(1.0, float(step - warmup_steps) / float(decay_len - 1))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr_ratio + (1.0 - min_lr_ratio) * cosine


def get_lr_multiplier(
    schedule: str,
    step: int,
    total_steps: int,
    warmup_steps: int,
    decay_steps: int,
    min_lr_ratio: float = 0.0,
    wsd_decay_shape: str = "linear",
) -> float:
    if schedule == "cosine":
        return cosine_lr_multiplier(step, total_steps, warmup_steps, min_lr_ratio)
    if schedule == "wsd":
        return wsd_lr_multiplier(
            step, total_steps, warmup_steps, decay_steps, min_lr_ratio, decay_shape=wsd_decay_shape
        )
    raise ValueError(f"Unknown lr_schedule {schedule!r}. Expected 'wsd' or 'cosine'.")


def get_curriculum_seq_batch(
    step: int,
    total_steps: int,
    target_seq_len: int,
    target_batch_size: int,
    seq_warmup_frac: float = 0.0,
    min_seq_len: int = 512,
) -> tuple[int, int]:
    """Return (cur_seq_len, cur_batch_size) keeping constant tokens/micro-batch.

    When seq_warmup_frac > 0, ramps sequence length through power-of-2 stages
    (e.g. 512 -> 1024 -> 2048 for target_seq_len=2048) during the first
    `seq_warmup_frac` of steps while scaling batch_size inversely so
    cur_batch_size * cur_seq_len == target_batch_size * target_seq_len.
    """
    if seq_warmup_frac <= 0.0 or total_steps <= 1:
        return target_seq_len, target_batch_size
    warmup_steps = int(round(total_steps * seq_warmup_frac))
    if warmup_steps <= 0 or step > warmup_steps:
        return target_seq_len, target_batch_size

    stages: list[int] = []
    for div in (4, 2):
        if target_seq_len % div == 0:
            cand = target_seq_len // div
            if cand >= min_seq_len:
                stages.append(cand)
    if not stages:
        return target_seq_len, target_batch_size

    stage_idx = max(0, min(len(stages) - 1, ((step - 1) * len(stages)) // warmup_steps))
    cur_seq = stages[stage_idx]
    cur_bs = target_batch_size * (target_seq_len // cur_seq)
    return cur_seq, cur_bs


class StaticStepCUDAGraphRunner:
    """Static CUDA Graph capture/replay for micro-step forward + backward accumulation.

    Captures one CUDA graph per `(shape, aux_exit)` signature (e.g. at most 4 graphs for
    R=4 stochastic deep supervision: aux=-1, 0, 1, 2) sharing a single CUDA graph memory
    pool so activation memory does not multiply across exits. Requires pre-allocated static
    parameter `.grad` buffers (`optimizer.zero_grad(set_to_none=False)`).
    """

    def __init__(
        self,
        model: nn.Module,
        is_looped: bool,
        deep_supervision: str,
        device: torch.device,
        autocast_ctx,
        warmup_iters: int = 3,
        enable_split_events: bool = False,
    ) -> None:
        self.model = model
        self.is_looped = bool(is_looped)
        self.deep_supervision = str(deep_supervision)
        self.device = device
        self.autocast_ctx = autocast_ctx
        self.warmup_iters = max(1, int(warmup_iters))
        self.use_cuda_graphs = device.type == "cuda"
        # P0-6 (bench e1/e2 fix): when enabled, per-key CUDA events are recorded
        # INSIDE the captured graph (after forward / after backward). On replay
        # they re-record, giving a true fwd/bwd time split of the graph
        # micro-step instead of back-to-back outer events (bwd_ms == 0).
        self.enable_split_events = bool(enable_split_events) and self.use_cuda_graphs
        self._split_events: dict[
            tuple[tuple[int, int], torch.dtype, int, Optional[int]],
            tuple[Any, Any],
        ] = {}

        self._pool = None
        self._static_io: dict[tuple[tuple[int, int], torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}
        self._static_scale = torch.ones((), dtype=torch.float32, device=device)
        self._last_scale_val: Optional[float] = None
        self._grads_initialized = False
        # Graph/warmup keys include the input dtype: replaying a graph captured
        # under bf16 with fp32 inputs would read stale static buffers.
        self._warmup_counts: dict[
            tuple[tuple[int, int], torch.dtype, int, Optional[int]], int
        ] = {}
        self._graphs: dict[
            tuple[tuple[int, int], torch.dtype, int, Optional[int]],
            tuple[Any, torch.Tensor, torch.Tensor],
        ] = {}

    def ensure_static_grads(self) -> None:
        """Pre-allocate permanent `.grad` buffers so backward always accumulates in-place."""
        if self._grads_initialized:
            return
        raw = unwrap_model(self.model)
        for p in raw.parameters():
            if p.requires_grad and p.grad is None:
                p.grad = torch.zeros_like(p)
        self._grads_initialized = True

    def clear(self) -> None:
        """Release all captured graphs and static buffers (e.g. on curriculum shape change)."""
        self._graphs.clear()
        self._static_io.clear()
        self._warmup_counts.clear()
        self._split_events.clear()
        self._last_scale_val = None
        self._grads_initialized = False
        self._pool = None

    def _get_static_io(self, shape: tuple[int, int], dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        io_key = (shape, dtype)
        if io_key not in self._static_io:
            sx = torch.empty(shape, dtype=dtype, device=self.device)
            sy = torch.empty(shape, dtype=dtype, device=self.device)
            self._static_io[io_key] = (sx, sy)
        return self._static_io[io_key]

    def _forward_backward(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        aux_exit: int,
        loss_scale: torch.Tensor,
        num_loops: Optional[int] = None,
        split_key: Optional[tuple] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        evs: Optional[tuple[Any, Any]] = None
        if split_key is not None and self.enable_split_events:
            evs = self._split_events.get(split_key)
            if evs is None:
                evs = (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                self._split_events[split_key] = evs
        with self.autocast_ctx():
            if self.is_looped:
                out = self.model(
                    x,
                    targets=y,
                    num_loops=num_loops,
                    deep_supervision=self.deep_supervision,
                    aux_exit=aux_exit,
                )
            else:
                out = self.model(x, targets=y)
            scaled_loss = out.loss * loss_scale
        if evs is not None:
            evs[0].record()  # end of forward (inside the graph when capturing)
        scaled_loss.backward()
        if evs is not None:
            evs[1].record()  # end of backward
        loss_det = out.loss.detach().float()
        final_det = (
            out.final_loss.detach().float()
            if out.final_loss is not None
            else loss_det
        )
        return loss_det, final_det

    def run_micro_step(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        aux_exit: int,
        loss_scale_val: float,
        num_loops: Optional[int] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.ensure_static_grads()
        shape = (int(x.shape[0]), int(x.shape[1]))
        key = (shape, x.dtype, int(aux_exit), None if num_loops is None else int(num_loops))

        sx, sy = self._get_static_io(shape, x.dtype)
        sx.copy_(x, non_blocking=self.use_cuda_graphs)
        sy.copy_(y, non_blocking=self.use_cuda_graphs)
        scale_f = float(loss_scale_val)
        if self._last_scale_val != scale_f:
            self._static_scale.fill_(scale_f)
            self._last_scale_val = scale_f

        if not self.use_cuda_graphs:
            return self._forward_backward(
                sx, sy, aux_exit, self._static_scale, num_loops=num_loops, split_key=key
            )

        if key in self._graphs:
            g, static_loss, static_final = self._graphs[key]
            g.replay()
            return static_loss, static_final

        seen = self._warmup_counts.get(key, 0)
        if seen < self.warmup_iters:
            self._warmup_counts[key] = seen + 1
            return self._forward_backward(
                sx, sy, aux_exit, self._static_scale, num_loops=num_loops, split_key=key
            )

        # Capture static forward+backward graph on shared pool after warmup (Triton autotune/compile done).
        if self._pool is None:
            self._pool = torch.cuda.graph_pool_handle()

        static_loss = torch.zeros((), dtype=torch.float32, device=self.device)
        static_final = torch.zeros((), dtype=torch.float32, device=self.device)
        torch.cuda.synchronize(self.device)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self._pool):
            l_det, f_det = self._forward_backward(
                sx, sy, aux_exit, self._static_scale, num_loops=num_loops, split_key=key
            )
            static_loss.copy_(l_det)
            static_final.copy_(f_det)
        self._graphs[key] = (g, static_loss, static_final)
        g.replay()
        return static_loss, static_final

    def get_split_events(
        self,
        x: torch.Tensor,
        aux_exit: int,
        num_loops: Optional[int] = None,
    ) -> Optional[tuple[Any, Any]]:
        """Return (ev_after_fwd, ev_after_bwd) for this micro-step key, or None.

        Only populated when `enable_split_events=True` and the key has run at
        least once (eager warmup or graph replay both record them).
        """
        if not self.enable_split_events:
            return None
        shape = (int(x.shape[0]), int(x.shape[1]))
        key = (shape, x.dtype, int(aux_exit), None if num_loops is None else int(num_loops))
        return self._split_events.get(key)


class SyntheticTokenStream:
    """Deterministic offline token batch generator for CPU smoke tests."""

    def __init__(
        self,
        vocab_size: int,
        seq_len: int,
        batch_size: int,
        seed: int = 42,
        pin_memory: bool = False,
    ) -> None:
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.pin_memory = bool(pin_memory)
        self.gen = torch.Generator().manual_seed(seed)

    def set_shape(self, batch_size: int, seq_len: int) -> None:
        self.batch_size = int(batch_size)
        self.seq_len = int(seq_len)

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        # Produce length seq_len + 1 so x = [:-1], y = [1:]
        tokens = torch.randint(
            0, self.vocab_size, (self.batch_size, self.seq_len + 1), generator=self.gen
        )
        x = tokens[:, :-1].contiguous()
        y = tokens[:, 1:].contiguous()
        if self.pin_memory and torch.cuda.is_available():
            x = x.pin_memory()
            y = y.pin_memory()
        return x, y

    def state_dict(self) -> dict[str, Any]:
        return {"generator_state": self.gen.get_state()}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state and "generator_state" in state:
            self.gen.set_state(state["generator_state"])


class FineWebEduStream:
    """Deterministic streaming loader for HuggingFaceFW/fineweb-edu with fixed val split."""

    def __init__(
        self,
        tokenizer,
        seq_len: int,
        batch_size: int,
        seed: int = 42,
        dataset_name: str = "HuggingFaceFW/fineweb-edu",
        dataset_config: str = "sample-10BT",
        val_batches: int = 16,
        shuffle_buffer: int = 10_000,
    ) -> None:
        self.tokenizer = tokenizer
        self.eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
        self.seq_len = seq_len
        self.batch_size = batch_size
        self._seed = int(seed)
        self._dataset_name = dataset_name
        self._dataset_config = dataset_config
        self._shuffle_buffer = int(shuffle_buffer)
        self._epoch = 0
        self._docs_consumed = 0
        self._doc_iter = self._make_iter(self._epoch)
        self._token_buf: list[int] = []

        # Materialize a fixed, deterministic validation set from the front of the stream
        # before training begins so train and val have strictly zero document overlap.
        self.val_data: list[tuple[torch.Tensor, torch.Tensor]] = []
        for _ in range(val_batches):
            self.val_data.append(self.next_batch())

    def _make_iter(self, epoch: int):
        from datasets import load_dataset

        ds = load_dataset(
            self._dataset_name,
            name=self._dataset_config,
            split="train",
            streaming=True,
        )
        ds = ds.shuffle(seed=self._seed + epoch, buffer_size=self._shuffle_buffer)
        return iter(ds)

    def _fill_buffer(self, needed: int) -> None:
        while len(self._token_buf) < needed:
            try:
                doc = next(self._doc_iter)
                self._docs_consumed += 1
            except StopIteration:
                self._epoch += 1
                self._docs_consumed = 0
                self._doc_iter = self._make_iter(self._epoch)
                doc = next(self._doc_iter)
                self._docs_consumed += 1
            text = doc.get("text", "")
            if not text:
                continue
            ids = self.tokenizer.encode(text, add_special_tokens=False)
            if ids:
                self._token_buf.extend(ids)
                self._token_buf.append(self.eos_id)

    def set_shape(self, batch_size: int, seq_len: int) -> None:
        self.batch_size = int(batch_size)
        self.seq_len = int(seq_len)

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        chunk_len = self.seq_len + 1
        needed = self.batch_size * chunk_len
        self._fill_buffer(needed)
        raw = self._token_buf[:needed]
        del self._token_buf[:needed]
        t = torch.tensor(raw, dtype=torch.long).view(self.batch_size, chunk_len)
        return t[:, :-1].contiguous(), t[:, 1:].contiguous()

    def state_dict(self) -> dict[str, Any]:
        return {
            "epoch": self._epoch,
            "docs_consumed": self._docs_consumed,
            "token_buf": list(self._token_buf),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if not state or "docs_consumed" not in state:
            return
        self._epoch = int(state.get("epoch", 0))
        target_docs = int(state["docs_consumed"])
        self._doc_iter = self._make_iter(self._epoch)
        self._docs_consumed = 0
        for _ in range(target_docs):
            try:
                next(self._doc_iter)
                self._docs_consumed += 1
            except StopIteration:
                break
        self._token_buf = [int(x) for x in state.get("token_buf", [])]


def unwrap_model(model: nn.Module) -> nn.Module:
    return model._orig_mod if hasattr(model, "_orig_mod") else model


def _enable_powlu_selective_remat(model: nn.Module) -> Callable[[], None]:
    """Enable `ckpt=powlu` selective remat for model.py versions without native support.

    Newer model.py accepts "powlu" in VALID_CKPT_MODES natively; older ones reject it.
    This trainer-side fallback wraps model.py's module-level PowLU activation functions
    (`powlu_m3_gated`, `fused_powlu_m3`) with non-reentrant checkpoint wrappers that are
    active only while the unwrapped model is training with gradients enabled, so backward
    recomputes ONLY the PowLU activation instead of storing its [B, T, 2*d_ff] output
    (~40% of MLP activation memory at ~2% extra FLOPs). Eval/no_grad calls pass through
    untouched. Returns a restore() callable that undoes the patch.
    """
    import model as model_mod
    from torch.utils.checkpoint import checkpoint

    raw = unwrap_model(model)
    orig_gated = model_mod.powlu_m3_gated
    orig_fused = getattr(model_mod, "fused_powlu_m3", None)

    def _maybe_ckpt(fn: Callable, *args: torch.Tensor) -> torch.Tensor:
        if (
            raw.training
            and torch.is_grad_enabled()
            and any(isinstance(a, torch.Tensor) and a.requires_grad for a in args)
        ):
            return checkpoint(fn, *args, use_reentrant=False, preserve_rng_state=False)
        return fn(*args)

    def gated_wrapper(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        return _maybe_ckpt(orig_gated, gate, up)

    model_mod.powlu_m3_gated = gated_wrapper  # type: ignore[assignment]
    fused_wrapper: Optional[Callable] = None
    if callable(orig_fused):
        def fused_wrapper_fn(gate_up: torch.Tensor) -> torch.Tensor:
            return _maybe_ckpt(orig_fused, gate_up)

        fused_wrapper = fused_wrapper_fn
        model_mod.fused_powlu_m3 = fused_wrapper_fn  # type: ignore[assignment]

    def restore() -> None:
        model_mod.powlu_m3_gated = orig_gated  # type: ignore[assignment]
        if fused_wrapper is not None:
            model_mod.fused_powlu_m3 = orig_fused  # type: ignore[assignment]

    return restore


def _unique_tmp_path(target: Path) -> Path:
    return target.with_name(f"{target.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")


def _curl_config_quote(value: str) -> str:
    """Escape one value for a curl `--config -` double-quoted string (P1-23).

    curl config files treat `\\` and `\"` as escapes inside double quotes; a raw
    quote truncated the header (repro: `X-Test: a"b` arrived at the server as
    `a`) and a raw newline injects extra config lines. CR/LF are rejected.
    """
    if "\n" in value or "\r" in value:
        raise ValueError(f"refusing to put a newline in a curl config value: {value!r}")
    return value.replace("\\", "\\\\").replace('"', '\\"')


def _cp_hkub_auth_headers() -> dict[str, str]:
    """Resolve CP_HKUB_* backup auth without ever exposing secrets in argv.

    Reads CP_HKUB_USER + CP_HKUB_TOKEN, or CP_HKUB_TOKEN_FILE (read by this
    process; the secret never appears on a command line where ps shows it).
    CP_HKUB_HEADER allows one extra raw header ("Name: value"). Returns {}
    when unconfigured.
    """
    import base64

    user = os.environ.get("CP_HKUB_USER", "").strip()
    token = os.environ.get("CP_HKUB_TOKEN", "").strip()
    token_file = os.environ.get("CP_HKUB_TOKEN_FILE", "").strip()
    if not token and token_file:
        try:
            token = Path(token_file).read_text(encoding="utf-8").strip()
        except OSError as err:
            print(f"[backup-url] warning: cannot read CP_HKUB_TOKEN_FILE: {err}", flush=True)
    headers: dict[str, str] = {}
    if user or token:
        raw = f"{user}:{token}".encode("utf-8")
        headers["Authorization"] = "Basic " + base64.b64encode(raw).decode("ascii")
    extra = os.environ.get("CP_HKUB_HEADER", "").strip()
    if extra and ":" in extra:
        k, v = extra.split(":", 1)
        k = k.strip()
        v = v.strip()
        if not k or any(c in k or c in v for c in ("\n", "\r")):
            # P1-23: reject header injection via CP_HKUB_HEADER instead of
            # passing it through to the curl config stream.
            print(f"[backup-url] warning: ignoring invalid CP_HKUB_HEADER {extra!r}", flush=True)
        else:
            headers[k] = v
    return headers


def backup_checkpoint(
    path: Path,
    backup_dir: str = "",
    backup_url: str = "",
) -> None:
    """Optionally copy checkpoint to backup_dir or HTTP PUT to backup_url (non-fatal).

    P0-9 hardening: CP_HKUB_* auth (env or token file; passed to curl via its
    stdin config so secrets never appear in argv), curl retries, and
    timeout=1800 (was 300) so large uploads on slow links are not dropped.
    """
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
            parts = urllib.parse.urlsplit(backup_url)
            new_path = parts.path.rstrip("/") + "/" + urllib.parse.quote(path.name)
            url = urllib.parse.urlunsplit(
                (parts.scheme, parts.netloc, new_path, parts.query, parts.fragment)
            )
            headers = _cp_hkub_auth_headers()
            # NB: keep the URL as the LAST argv element (tests and operators
            # rely on cmd[-1] being the upload target); all flags precede it.
            cmd = [
                "curl",
                "-fsS",
                "--max-time",
                "1800",
                "--retry",
                "3",
                "--retry-delay",
                "2",
                "--retry-connrefused",
            ]
            stdin_data: Optional[str] = None
            if headers:
                # curl --config - reads options from stdin: the auth header never
                # appears in the process argument list. P1-23: escape backslashes
                # and quotes (curl config string syntax) so a value can neither
                # truncate the header nor inject extra config lines.
                stdin_data = "\n".join(
                    f'header = "{_curl_config_quote(k)}: {_curl_config_quote(v)}"'
                    for k, v in headers.items()
                ) + "\n"
                cmd += ["--config", "-"]
            cmd += ["-T", str(path), url]
            subprocess.run(
                cmd,
                check=True,
                timeout=1830,
                input=stdin_data,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
            )
        except subprocess.CalledProcessError as err:
            detail = (err.stderr or "").strip()
            print(
                f"[backup-url] warning: failed to upload {path.name}: {err}"
                + (f" ({detail})" if detail else ""),
                flush=True,
            )
        except Exception as err:
            print(f"[backup-url] warning: failed to upload {path.name}: {err}", flush=True)


class _AsyncBackupManager:
    """Non-blocking background checkpoint backup with clean join at end of training.

    P0-9 hardening (previously: one thread per submit, unbounded):
      - a SINGLE persistent worker thread drains a depth-1 pending slot;
      - COALESCING: a submit that arrives while an older backup is still queued
        (picked up but not finished, or not yet started) REPLACES the queued one
        -- only the newest checkpoint matters, so intermediate uploads are
        skipped instead of queueing without bound (`dropped` counts them);
      - backup_checkpoint carries CP_HKUB_* auth, retries and timeout=1800;
      - join() at end of training blocks until the final backup completes and
        re-raises any background error.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._pending: Optional[tuple[Path, str, str]] = None
        self._busy: bool = False
        self._thread: Optional[threading.Thread] = None
        self._error: Optional[BaseException] = None
        self._stop: bool = False
        self.dropped: int = 0

    def submit(self, path: Path, backup_dir: str = "", backup_url: str = "") -> None:
        if not backup_dir and not backup_url:
            return
        with self._cond:
            if self._error is not None:
                print(
                    f"[backup] warning: earlier background backup failed: {self._error}",
                    flush=True,
                )
            if self._pending is not None:
                # Coalesce: the still-queued backup is superseded by this newer
                # checkpoint (the worker may also be mid-upload of an older one;
                # that one finishes, this one becomes the new pending slot).
                self.dropped += 1
            self._pending = (path, backup_dir, backup_url)
            if self._thread is None or not self._thread.is_alive():
                self._stop = False  # P1-22: restarting after close() clears the sentinel
                self._thread = threading.Thread(
                    target=self._run, daemon=True, name="ckpt-backup"
                )
                self._thread.start()
            self._cond.notify_all()

    def _run(self) -> None:
        while True:
            with self._cond:
                while self._pending is None and not self._stop:
                    self._cond.wait()
                if self._pending is None and self._stop:
                    return  # P1-22: stop sentinel -- exit the worker loop
                item = self._pending
                self._pending = None
                self._busy = True
            path, backup_dir, backup_url = item
            try:
                backup_checkpoint(path, backup_dir=backup_dir, backup_url=backup_url)
            except BaseException as err:  # noqa: BLE001 - record and re-raise on join
                with self._cond:
                    if self._error is None:
                        self._error = err
            finally:
                with self._cond:
                    self._busy = False
                    self._cond.notify_all()
            # P1-22: drop payload references so the idle worker frame does not
            # retain the last checkpoint while it waits for the next submit.
            del item, path, backup_dir, backup_url

    def join(self) -> None:
        """Block until idle, stop the worker thread, re-raise background errors.

        P1-22: join() now also terminates the worker (stop sentinel + thread
        join) so no daemon thread or payload reference outlives training.
        """
        error: Optional[BaseException] = None
        with self._cond:
            while self._pending is not None or self._busy:
                self._cond.wait()
            if self._error is not None:
                error = self._error
                self._error = None
        self.close()
        if error is not None:
            raise RuntimeError(f"background checkpoint backup failed: {error}") from error

    def close(self) -> None:
        """Stop the worker thread after any in-flight/pending item completes (P1-22)."""
        with self._cond:
            self._stop = True
            self._cond.notify_all()
        thread = self._thread
        if (
            thread is not None
            and thread.is_alive()
            and thread is not threading.current_thread()
        ):
            thread.join()
        self._thread = None


_ASYNC_BACKUP = _AsyncBackupManager()


class _AsyncCheckpointWriter:
    """Depth-1 background checkpoint writer: training loop never blocks on disk I/O.

    The caller snapshots the checkpoint payload to CPU (pinned when CUDA is
    available) at the step boundary, then hands it to `submit()`. A single
    daemon thread performs torch.save + fsync + atomic os.replace + hardlink +
    rotation + backup dispatch. `join()` at end of training blocks until the
    final save completes and re-raises any background error.

    Depth 1 means a second submit() blocks until the first save finishes,
    bounding host RAM to one staged payload. Same-step ckpt_best + ckpt_step
    are coalesced by the caller into one serialization + hardlink.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._thread: Optional[threading.Thread] = None
        self._error: Optional[BaseException] = None
        # Depth-1 handoff: (payload, path, hardlinks, rotate_keep, rotate_dir, backup_dir, backup_url)
        self._pending: Optional[tuple] = None
        self._busy: bool = False
        self._stop: bool = False

    def wait_idle(self) -> None:
        """Wait until any in-flight save completes; re-raise recorded background errors."""
        with self._cond:
            while self._pending is not None or self._busy:
                self._cond.wait()
            if self._error is not None:
                err = self._error
                self._error = None
                raise RuntimeError(f"background checkpoint save failed: {err}") from err

    def submit(
        self,
        payload: dict[str, Any],
        path: Path,
        *,
        hardlink_to: Optional[Path | list[Path]] = None,
        rotate_keep: int = 0,
        rotate_dir: Optional[Path] = None,
        backup_dir: str = "",
        backup_url: str = "",
    ) -> None:
        """Hand a CPU payload to the persistent background writer. Blocks if one is active."""
        hardlinks: list[Path]
        if hardlink_to is None:
            hardlinks = []
        elif isinstance(hardlink_to, (list, tuple)):
            hardlinks = [p for p in hardlink_to if p is not None]
        else:
            hardlinks = [hardlink_to]
        with self._cond:
            while self._pending is not None or self._busy:
                self._cond.wait()
            if self._error is not None:
                err = self._error
                self._error = None
                raise RuntimeError(f"background checkpoint save failed: {err}") from err
            self._pending = (
                payload, path, hardlinks, rotate_keep, rotate_dir, backup_dir, backup_url,
            )
            self._busy = True
            if self._thread is None or not self._thread.is_alive():
                self._stop = False  # P1-22: restarting after close() clears the sentinel
                self._thread = threading.Thread(
                    target=self._run, daemon=True, name="ckpt-writer"
                )
                self._thread.start()
            self._cond.notify_all()

    def _run(self) -> None:
        while True:
            with self._cond:
                while self._pending is None and not self._stop:
                    self._cond.wait()
                if self._pending is None and self._stop:
                    return  # P1-22: stop sentinel -- exit the worker loop
                item = self._pending
                self._pending = None
            payload, path, hardlinks, rotate_keep, rotate_dir, backup_dir, backup_url = item
            try:
                self._write(payload, path, hardlinks, rotate_keep, rotate_dir, backup_dir, backup_url)
            except BaseException as err:  # noqa: BLE001 - record and re-raise on join/submit
                with self._cond:
                    if self._error is None:
                        self._error = err
            finally:
                with self._cond:
                    self._busy = False
                    self._cond.notify_all()
            # P1-22: drop payload references so the idle worker frame does not
            # retain the last checkpoint payload while it waits for work.
            del item, payload, path, hardlinks, rotate_keep, rotate_dir, backup_dir, backup_url

    def _write(
        self,
        payload: dict[str, Any],
        path: Path,
        hardlinks: list[Path],
        rotate_keep: int,
        rotate_dir: Optional[Path],
        backup_dir: str,
        backup_url: str,
    ) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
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
        for dst in hardlinks:
            link_or_copy_checkpoint(path, dst)
        if rotate_keep > 0 and rotate_dir is not None:
            rotate_step_checkpoints(rotate_dir, rotate_keep)
        if backup_dir or backup_url:
            _ASYNC_BACKUP.submit(path, backup_dir=backup_dir, backup_url=backup_url)

    def join(self) -> None:
        """Block until idle, stop the writer thread, re-raise background errors.

        P1-22: join() now also terminates the worker (stop sentinel + thread
        join) so no daemon thread or payload reference outlives training.
        """
        error: Optional[BaseException] = None
        with self._cond:
            while self._pending is not None or self._busy:
                self._cond.wait()
            if self._error is not None:
                error = self._error
                self._error = None
        self.close()
        if error is not None:
            raise RuntimeError(f"background checkpoint save failed: {error}") from error

    def close(self) -> None:
        """Stop the writer thread after any in-flight save completes (P1-22)."""
        with self._cond:
            self._stop = True
            self._cond.notify_all()
        thread = self._thread
        if (
            thread is not None
            and thread.is_alive()
            and thread is not threading.current_thread()
        ):
            thread.join()
        self._thread = None


class EmaShadow:
    """FP32 exponential-moving-average shadow of model parameters (one run/mix only).

    Updated after every non-skipped optimizer step:
    `ema <- decay * ema + (1 - decay) * param` (foreach mul+add, ~0 extra flops; the
    shadow itself costs one fp32 param copy, e.g. ~400MB at 100M params). The shadow is
    always fp32 regardless of param dtype. State travels inside checkpoints under the
    `ema_state_dict` key (passed via save_checkpoint's extra_meta) and is restored on
    resume, so leased runs keep the exact shadow. Averaging across disjoint runs/mixes
    is NOT supported (disjoint merges destroy exclusive facts); use the offline soup
    path (scripts/merge_wise_ft.py) for cross-checkpoint averaging. When
    `--ema-decay 0.0` (default) no EmaShadow is constructed and the training loop pays
    zero overhead (only `is not None` checks).
    """

    def __init__(self, model: nn.Module, decay: float) -> None:
        decay = float(decay)
        if not (0.0 < decay < 1.0):
            raise ValueError(f"ema decay must be in (0, 1), got {decay}")
        self.decay = decay
        self.shadow: dict[str, torch.Tensor] = {
            name: p.detach().to(torch.float32).clone() for name, p in model.named_parameters()
        }
        # Cache param references and foreach lists so update() never rebuilds
        # dict(model.named_parameters()) on the hot path.
        self._names: list[str] = list(self.shadow.keys())
        self._param_refs: list[torch.Tensor] = [
            p for _, p in model.named_parameters()
        ]
        self._emas: list[torch.Tensor] = [self.shadow[n] for n in self._names]
        self._step_nonfinite: Optional[torch.Tensor] = None

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        """Zero-sync EMA update via a single _foreach_lerp_.

        When `self._step_nonfinite` is set (0-d device tensor, 1.0 = skip), the
        lerp weight becomes 0 on skipped steps so the shadow stays bit-exact and
        no host readback is needed. GradScaler scale-decrease skips are still
        handled host-side by the caller (they are rare and host-visible already).
        The caller sets `ema._step_nonfinite` before calling update() and clears
        it after, keeping the call signature stable for source-order checks.
        """
        if not self._names:
            return
        step_nonfinite = getattr(self, "_step_nonfinite", None)
        # Refresh cached param refs if the model's tensors were replaced since
        # __init__ (e.g. FP8 conversion, compile wrappers). Cheap identity check.
        current = dict(model.named_parameters())
        if any(current[n] is not ref for n, ref in zip(self._names, self._param_refs)):
            self._param_refs = [current[n] for n in self._names]
        ps = [ref.detach().to(torch.float32) for ref in self._param_refs]
        emas = self._emas

        if step_nonfinite is not None:
            finite = 1.0 - step_nonfinite.reshape(()).to(dtype=torch.float32)
            w_tensor = finite * (1.0 - self.decay)
            if emas[0].is_cuda:
                try:
                    torch._foreach_lerp_(emas, ps, w_tensor)
                    return
                except (RuntimeError, TypeError):
                    pass
            # Fallback: gate each update with torch.where (no NaN*0 leak, no sync).
            skip = step_nonfinite.reshape(()).to(dtype=torch.bool)
            w = 1.0 - self.decay
            for e, p in zip(emas, ps):
                updated = e + w * (p - e)
                e.copy_(torch.where(skip, e, updated))
            return
        torch._foreach_lerp_(emas, ps, 1.0 - self.decay)

    def state_dict(self) -> dict[str, Any]:
        return {
            "decay": self.decay,
            "shadow": {k: v.detach().cpu() for k, v in self.shadow.items()},
        }

    def load_state_dict(self, state: dict[str, Any], model: nn.Module) -> None:
        """Restore shadow params from a checkpoint.

        The CLI --ema-decay always wins: the constructor decay (from the CLI) is
        kept and a mismatch with the checkpoint's decay only warns, so an
        explicitly passed decay is never silently overwritten. Only the shadow
        params are restored.
        """
        saved = state.get("shadow") or {}
        missing = [n for n in self.shadow if n not in saved]
        if missing:
            raise KeyError(
                f"ema_state_dict missing {len(missing)} params, e.g. {missing[:3]} "
                f"(checkpoint architecture mismatch)"
            )
        saved_decay = state.get("decay")
        if saved_decay is not None and abs(float(saved_decay) - self.decay) > 1e-12:
            warnings.warn(
                f"ema decay mismatch: checkpoint has decay={float(saved_decay)} but "
                f"--ema-decay {self.decay} was passed; keeping the CLI value and "
                f"restoring shadow params only.",
                UserWarning,
                stacklevel=2,
            )
        with torch.no_grad():
            for name, ema in self.shadow.items():
                ema.copy_(saved[name].to(device=ema.device, dtype=torch.float32))

    @torch.no_grad()
    def copy_to(self, model: nn.Module) -> dict[str, torch.Tensor]:
        """Swap EMA weights into the model in place; returns a backup for restore()."""
        params = dict(model.named_parameters())
        backup = {name: p.detach().clone() for name, p in params.items()}
        for name, ema in self.shadow.items():
            params[name].copy_(ema.to(device=params[name].device, dtype=params[name].dtype))
        return backup

    @torch.no_grad()
    def restore(self, model: nn.Module, backup: dict[str, torch.Tensor]) -> None:
        params = dict(model.named_parameters())
        for name, p in params.items():
            p.copy_(backup[name].to(device=p.device, dtype=p.dtype))

    @contextmanager
    def applied(self, model: nn.Module):
        """Context manager: evaluate/export with EMA weights swapped in, then restore.

        P1-2: copy_to/restore mutate weights in place, which invalidates every
        cached FP8/MXFP8 quantization; refresh after BOTH so a compiled model
        never reads a stale FP8 cache inside or after the EMA window.
        P2-24 (r2): the post-copy refresh runs INSIDE the try so an OOM during
        refresh still restores the original weights -- previously a refresh
        failure left the model EMA-swapped with no way back.
        """
        backup = self.copy_to(model)
        try:
            refresh_fp8_weights(model)
            yield
        finally:
            self.restore(model, backup)
            refresh_fp8_weights(model)


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    cfg: ModelConfig,
    step: int,
    tokens_seen: int,
    val_ppl: Optional[float],
    param_counts: dict[str, int],
    best_val_ppl: Optional[float] = None,
    data_state: Optional[dict[str, Any]] = None,
    scaler: Optional[torch.amp.GradScaler] = None,
    backup_dir: str = "",
    backup_url: str = "",
    extra_meta: Optional[dict[str, Any]] = None,
    weights_only: bool = False,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _build_checkpoint_payload(
        model,
        optimizer,
        cfg,
        step,
        tokens_seen,
        val_ppl,
        param_counts,
        best_val_ppl=best_val_ppl,
        data_state=data_state,
        scaler=scaler,
        extra_meta=extra_meta,
        weights_only=weights_only,
    )

    # Atomic write + fsync so Colab disconnects mid-save never corrupt checkpoints.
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
        # Synchronous here so sibling trainers (train_kd.py, train_sft.py, train_grpo.py)
        # that call save_checkpoint keep their original blocking-backup behavior.
        # train.py's own loop dispatches backups via _ASYNC_BACKUP.submit instead.
        backup_checkpoint(path, backup_dir=backup_dir, backup_url=backup_url)


def _build_checkpoint_payload(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    cfg: ModelConfig,
    step: int,
    tokens_seen: int,
    val_ppl: Optional[float],
    param_counts: dict[str, int],
    best_val_ppl: Optional[float] = None,
    data_state: Optional[dict[str, Any]] = None,
    scaler: Optional[torch.amp.GradScaler] = None,
    extra_meta: Optional[dict[str, Any]] = None,
    weights_only: bool = False,
) -> dict[str, Any]:
    """Build the checkpoint payload dict (shared by sync and async save paths)."""
    raw_model = unwrap_model(model)
    if weights_only:
        payload: dict[str, Any] = {
            "config": cfg.to_dict(),
            "model_state_dict": raw_model.state_dict(),
            "step": step,
            "tokens_seen": tokens_seen,
            "val_ppl": val_ppl,
            "best_val_ppl": best_val_ppl,
            "param_counts": param_counts,
            "weights_only_checkpoint": True,
        }
        if extra_meta:
            for meta_k, meta_v in extra_meta.items():
                if meta_k != "var_r_rng_state":
                    payload[meta_k] = meta_v
        return payload

    payload = {
        "config": cfg.to_dict(),
        "model_state_dict": raw_model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "step": step,
        "tokens_seen": tokens_seen,
        "val_ppl": val_ppl,
        "best_val_ppl": best_val_ppl,
        "param_counts": param_counts,
        "rng_state": {
            "python": random.getstate(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
    }
    if data_state is not None:
        payload["data_state"] = data_state
    if scaler is not None and scaler.is_enabled():
        payload["scaler_state_dict"] = scaler.state_dict()
    if extra_meta:
        payload.update(extra_meta)
    return payload


def _snapshot_payload_to_cpu(payload: dict[str, Any]) -> dict[str, Any]:
    """Deep-copy every tensor in the payload to independent pageable CPU memory.

    state_dict() returns live references to GPU/CPU tensors; without an
    independent copy, the background writer would serialize tensors mid-mutation
    by the next optimizer.step. CUDA tensors are copied on a side stream and
    synchronized via a CUDA event scoped to the copies.
    """

    def _copy(obj: Any) -> Any:
        if isinstance(obj, torch.Tensor):
            det = obj.detach()
            if det.is_cuda:
                # P0-9: pinned destination makes the D2H copy genuinely async
                # (pageable .to("cpu", non_blocking=True) still stalls the
                # producing stream). Falls back to pageable if pinning fails.
                try:
                    buf = torch.empty(
                        det.shape, dtype=det.dtype, device="cpu", pin_memory=True
                    )
                    buf.copy_(det, non_blocking=True)
                    return buf
                except (RuntimeError, OSError):
                    return det.to("cpu", non_blocking=True)
            return det.clone()
        if isinstance(obj, dict):
            return {k: _copy(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return type(obj)(_copy(v) for v in obj)
        return obj

    def _probe_cuda(obj: Any) -> bool:
        if isinstance(obj, torch.Tensor):
            return bool(obj.is_cuda)
        if isinstance(obj, dict):
            return any(_probe_cuda(v) for v in obj.values())
        if isinstance(obj, (list, tuple)):
            return any(_probe_cuda(v) for v in obj)
        return False

    if _probe_cuda(payload) and torch.cuda.is_available():
        # Queue the D2H copies on a dedicated side stream that only waits for the
        # producing stream, then wait on an event recorded there. This scopes the
        # sync to the snapshot copies instead of draining the entire device queue
        # (a full device synchronize would also stall on unrelated prior work and
        # async prefetch streams).
        cur_stream = torch.cuda.current_stream()
        copy_stream = torch.cuda.Stream(device=cur_stream.device)
        copy_stream.wait_stream(cur_stream)
        with torch.cuda.stream(copy_stream):
            snap = _copy(payload)
            evt = torch.cuda.Event()
            evt.record(copy_stream)
        evt.synchronize()
        return snap
    return _copy(payload)


_ASYNC_CKPT_WRITER = _AsyncCheckpointWriter()


def _save_checkpoint_dispatch(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    cfg: ModelConfig,
    step: int,
    tokens_seen: int,
    val_ppl: Optional[float],
    param_counts: dict[str, int],
    *,
    best_val_ppl: Optional[float] = None,
    data_state: Optional[dict[str, Any]] = None,
    scaler: Optional[torch.amp.GradScaler] = None,
    extra_meta: Optional[dict[str, Any]] = None,
    hardlink_to: Optional[Path | list[Path]] = None,
    rotate_keep: int = 0,
    rotate_dir: Optional[Path] = None,
    backup_dir: str = "",
    backup_url: str = "",
    sync: bool = False,
) -> None:
    """Save a checkpoint synchronously or via the background writer.

    When `sync` is False (default), waits for any prior in-flight write to
    complete before snapshotting to CPU (bounding host RAM to 1x payload) and
    hands the snapshot to the persistent background writer. When `sync` is True
    (--sync-checkpoints), writes inline via save_checkpoint.
    """
    hardlinks: list[Path]
    if hardlink_to is None:
        hardlinks = []
    elif isinstance(hardlink_to, (list, tuple)):
        hardlinks = [p for p in hardlink_to if p is not None]
    else:
        hardlinks = [hardlink_to]
    if sync:
        _ASYNC_CKPT_WRITER.wait_idle()
        save_checkpoint(
            path, model, optimizer, cfg, step, tokens_seen, val_ppl, param_counts,
            best_val_ppl=best_val_ppl, data_state=data_state, scaler=scaler,
            backup_dir=backup_dir, backup_url=backup_url, extra_meta=extra_meta,
        )
        for dst in hardlinks:
            link_or_copy_checkpoint(path, dst)
        if rotate_keep > 0 and rotate_dir is not None:
            rotate_step_checkpoints(rotate_dir, rotate_keep)
        return
    # Wait for prior background write BEFORE snapshotting so we never hold 2x host RAM.
    _ASYNC_CKPT_WRITER.wait_idle()
    payload = _build_checkpoint_payload(
        model, optimizer, cfg, step, tokens_seen, val_ppl, param_counts,
        best_val_ppl=best_val_ppl, data_state=data_state, scaler=scaler,
        extra_meta=extra_meta,
    )
    snapshot = _snapshot_payload_to_cpu(payload)
    _ASYNC_CKPT_WRITER.submit(
        snapshot,
        path,
        hardlink_to=hardlinks,
        rotate_keep=rotate_keep,
        rotate_dir=rotate_dir,
        backup_dir=backup_dir,
        backup_url=backup_url,
    )


def link_or_copy_checkpoint(src: Path, dst: Path) -> None:
    """Atomically hardlink src -> dst (falling back to copy across filesystems)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = _unique_tmp_path(dst)
    try:
        try:
            os.link(src, tmp_dst)
        except OSError as err:
            if err.errno not in (errno.EXDEV, errno.EPERM, errno.EMLINK, errno.EACCES, errno.EOPNOTSUPP):
                raise
            shutil.copy2(src, tmp_dst)
            if tmp_dst.stat().st_size != src.stat().st_size:
                raise IOError(f"Short copy from {src} to {tmp_dst}")
        os.replace(tmp_dst, dst)
    except Exception:
        try:
            tmp_dst.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _numeric_step_checkpoints(out_dir: Path) -> list[Path]:
    ckpts = []
    for p in out_dir.glob("ckpt_step_*.pt"):
        suffix = p.stem[len("ckpt_step_") :]
        if suffix.isdigit():
            ckpts.append((int(suffix), p))
    ckpts.sort(key=lambda pair: pair[0])
    return [p for _, p in ckpts]


def rotate_step_checkpoints(out_dir: Path, keep_last: int) -> None:
    """Keep only the newest `keep_last` ckpt_step_<N>.pt files when keep_last > 0."""
    if keep_last <= 0:
        return
    step_ckpts = _numeric_step_checkpoints(out_dir)
    if len(step_ckpts) <= keep_last:
        return
    for old_ckpt in step_ckpts[:-keep_last]:
        try:
            old_ckpt.unlink()
        except OSError as err:
            print(f"[ckpt-rotate] warning: failed to delete {old_ckpt.name}: {err}", flush=True)


def find_resume_checkpoint(out_dir: Path, resume: str) -> Optional[Path]:
    """Resolve --resume auto|<path> to a checkpoint Path if available."""
    if not resume:
        return None
    if resume != "auto":
        if resume in ("stable_end", "pre_decay"):
            p = out_dir / "ckpt_stable_end.pt"
        else:
            p = Path(resume)
        if not p.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {p}")
        return p
    latest = out_dir / "ckpt_latest.pt"
    if latest.exists():
        return latest
    step_ckpts = _numeric_step_checkpoints(out_dir)
    if step_ckpts:
        return step_ckpts[-1]
    return None


@torch.no_grad()
def evaluate_val(
    model: nn.Module,
    val_batches: list[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    autocast_ctx,
    num_loops: Optional[int] = None,
) -> tuple[float, float]:
    """Compute validation cross-entropy loss (final exit) and perplexity.

    ``num_loops`` follows the training loop's current curriculum phase so train
    and eval always measure the same loop count (None = cfg.default_num_loops).
    """
    if not val_batches:
        print("[eval] warning: val_batches is empty; returning NaN loss/ppl", flush=True)
        return float("nan"), float("nan")
    prev_training = {m: m.training for m in model.modules()}
    is_looped = bool(getattr(getattr(unwrap_model(model), "cfg", None), "is_looped", False))
    model.eval()
    try:
        total_loss = torch.zeros((), dtype=torch.float32, device=device)
        n = 0
        for x, y in val_batches:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            if device.type == "cuda" and hasattr(torch, "compiler") and hasattr(torch.compiler, "cudagraph_mark_step_begin"):
                torch.compiler.cudagraph_mark_step_begin()
            with autocast_ctx():
                if is_looped:
                    out = model(x, targets=y, num_loops=num_loops, deep_supervision="final_only")
                else:
                    out = model(x, targets=y)
            loss_t = out.final_loss if out.final_loss is not None else out.loss
            total_loss.add_(loss_t.detach().float())
            n += 1
        mean_loss = float(total_loss.item()) / max(1, n)
        ppl = math.exp(min(mean_loss, 20.0))
        return mean_loss, ppl
    finally:
        for m, was_train in prev_training.items():
            m.train(was_train)


# ---------------------------------------------------------------------------
# FLOPs estimator (B8 MFU logging). Moved here from bench_g4_turbo.py so the
# trainer can log achieved TFLOPS/MFU in metrics.jsonl without a circular
# import (bench imports train). bench_g4_turbo re-exports it via import.
# ---------------------------------------------------------------------------
def _estimate_looped_flops_per_token(
    cfg, seq_len: int, deep_supervision: str, ckpt_mode: str = "none",
    num_loops: Optional[int] = None,
    ckpt_trigger_r: int = 4,
    ckpt_from_loop: int = 3,
) -> float:
    """Estimate fwd+bwd (+ activation recompute) FLOPs/token for accurate MFU reporting.

    P2-43: ``num_loops`` overrides ``cfg.default_num_loops`` when the trainer runs
    a loop curriculum -- the estimator must score the loops actually executed in
    the window, not the preset default.
    """
    # Effective loop count for this estimate (P2-43).
    R = float(num_loops) if num_loops is not None else float(cfg.default_num_loops)
    valid_ds = ("full", "stochastic", "final_only")
    if deep_supervision not in valid_ds:
        # model.py raises ValueError on unknown modes; the estimator must not silently
        # score a typo (e.g. "stoch") as "full" -- that misreports MFU by ~2-3x.
        raise ValueError(
            f"Unknown deep_supervision {deep_supervision!r} in FLOP estimate. "
            f"Expected one of {valid_ds}."
        )
    d = cfg.dim
    d_kv = cfg.n_kv_heads * cfg.head_dim
    gated_attn_params = (d * cfg.n_heads) if bool(getattr(cfg, "use_gated_attn", False)) else 0
    attn_linear_params = 2 * d * d + 2 * d * d_kv + gated_attn_params
    ffn_linear_params = 3 * d * cfg.d_ff
    layer_linear_params = attn_linear_params + ffn_linear_params
    use_quad = bool(getattr(cfg, "use_quad_rbf_head", False))
    head_mult = 2.0 if use_quad else 1.0

    if not cfg.is_looped:
        eff_layers = float(cfg.n_layers)
        n_supervised_exits = 1.0
        gate_params_eff = 0.0
    else:
        r_min_sup = max(0, int(getattr(cfg, "r_min_sup", 0)))
        if deep_supervision == "final_only":
            n_supervised_exits = 1.0
        elif deep_supervision == "stochastic":
            n_aux_choices = max(0, int(R) - 1 - r_min_sup)
            n_supervised_exits = 1.25 if n_aux_choices > 0 else 1.0
        else:  # "full" (validated above)
            n_supervised_exits = float(max(1, int(R) - r_min_sup))

        coda_free = bool(getattr(cfg, "coda_free_intermediate_exits", False))
        n_coda_runs = 1.0 if coda_free else n_supervised_exits
        eff_layers = (
            cfg.n_prelude_layers
            + cfg.n_core_layers * R
            + cfg.n_coda_layers * n_coda_runs
        )

        prelude_gate_params = (
            0.0
            if getattr(cfg, "step_cond_type", "learned") == "conformal_g2"
            else float(R * (2 * d * d))
        )
        engram_gate_params = 0.0
        if bool(getattr(cfg, "use_engram", False)):
            if int(getattr(cfg, "engram_version", 2)) == 4:
                has_pre_coda = bool(getattr(cfg, "engram_pre_coda_site", True))
                n_ple_invocations = (
                    1.0
                    + (R if cfg.engram_in_core else 0.0)
                    + (n_supervised_exits if has_pre_coda else 0.0)
                )
                if bool(getattr(cfg, "engram_pre_proj_ple", False)):
                    # v5 pre-projection PLE: gate_proj (d -> e) + out_proj (e -> d) per invocation.
                    engram_gate_params = n_ple_invocations * (2.0 * cfg.engram_dim * d)
                else:
                    # v4 PLE: hoisted out_proj (e -> d) per active site + gate_proj (d -> d) per invocation.
                    n_ple_out = (
                        1.0
                        + (1.0 if cfg.engram_in_core else 0.0)
                        + (1.0 if has_pre_coda else 0.0)
                    )
                    engram_gate_params = n_ple_out * (cfg.engram_dim * d) + n_ple_invocations * (d * d)
            else:
                engram_gate_params = (1.0 + R) * (2 * cfg.engram_dim * d)
        gate_params_eff = prelude_gate_params + engram_gate_params

    head_params_eff = cfg.d_emb * d + n_supervised_exits * head_mult * (
        d * cfg.d_emb + cfg.vocab_size * cfg.d_emb
    )

    active_params = eff_layers * layer_linear_params + gate_params_eff + head_params_eff
    attn_flops = 6.0 * eff_layers * d * seq_len
    base_flops = 6.0 * active_params + attn_flops

    # Add forward recomputation FLOPs for checkpointed layers. "loop" recomputes the
    # whole core-loop body once in backward (model.py checkpoints _run_core_loop);
    # "tail_loop" recomputes only core loops r >= ckpt_from_loop when R > ckpt_trigger_r;
    # "powlu" recomputes only the elementwise PowLU activation. Unknown modes raise
    # instead of silently scoring as "none" (the old else-branch hid "loop" entirely).
    if ckpt_mode == "full":
        recompute = 2.0 * eff_layers * layer_linear_params + 2.0 * eff_layers * d * seq_len
    elif ckpt_mode == "every2":
        recompute = 1.0 * eff_layers * layer_linear_params + 1.0 * eff_layers * d * seq_len
    elif ckpt_mode == "mlp":
        recompute = 2.0 * eff_layers * ffn_linear_params
    elif ckpt_mode == "loop":
        n_core_passes = (
            float(cfg.n_core_layers) * R
            if cfg.is_looped
            else float(cfg.n_layers)
        )
        recompute = 2.0 * n_core_passes * layer_linear_params + 2.0 * n_core_passes * d * seq_len
    elif ckpt_mode == "tail_loop":
        if cfg.is_looped and int(R) > int(ckpt_trigger_r):
            n_ckpt_loops = max(0, int(R) - max(0, int(ckpt_from_loop)))
            n_core_passes = float(cfg.n_core_layers * n_ckpt_loops)
            recompute = (
                2.0 * n_core_passes * layer_linear_params
                + 2.0 * n_core_passes * d * seq_len
            )
        else:
            recompute = 0.0
    elif ckpt_mode == "powlu":
        # PowLU checkpointing replays BOTH the elementwise PowLU over the
        # (2*d_ff) gate/up activation (~20 * d_ff FLOPs/token/layer) AND the
        # down_proj GEMM (2 * d * d_ff FLOPs/token/layer, model.py PowLU
        # checkpoint saves PowLU+down_proj and recomputes down_proj in bwd).
        # Omitting the GEMM understated ckpt=powlu FLOPs by 3.74% (50m) /
        # 5.56% (100m).
        recompute = eff_layers * (
            2.0 * float(d) * float(cfg.d_ff) + 20.0 * float(cfg.d_ff)
        )
    elif ckpt_mode == "none":
        recompute = 0.0
    else:
        raise ValueError(f"Unknown ckpt_mode {ckpt_mode!r} in FLOP estimate.")
    return base_flops + recompute


_FP8_DW_MODE_ALIASES = {"fp8": "fp8_sr"}


def resolve_fp8_dw_mode(mode: str) -> str:
    """Resolve a CLI ``--fp8-dw-mode`` value to a ``fp8_utils.VALID_FP8_DW_MODES`` entry.

    P1-1: the legacy alias ``fp8`` maps to ``fp8_sr`` (Stage-B dW with stochastic
    rounding); ``bf16``/``fp8_sr``/``fp8_rne`` pass through unchanged.
    """
    mode = str(mode)
    return _FP8_DW_MODE_ALIASES.get(mode, mode)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train plain_50m / looped_50m / looped_engram_50m")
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
    )
    p.add_argument("--out-dir", type=str, default="runs/default")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--max-tokens", type=int, default=1_000_000_000)
    p.add_argument("--max-steps", type=int, default=0, help="Override step count if > 0")

    # Optimization & LR schedule
    p.add_argument("--optimizer", type=str, default="adamw", choices=["adamw", "muon"])
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--muon-lr", type=float, default=2e-3)
    p.add_argument("--muon-wd", type=float, default=0.03)
    p.add_argument("--muon-momentum", type=float, default=0.95)
    p.add_argument(
        "--muon-hybrid-polar",
        action="store_true",
        help="Wire use_hybrid_polar (HybridPolarGradM) on the Muon 2D group (opt-in).",
    )
    p.add_argument("--lr-schedule", type=str, default="wsd", choices=["wsd", "cosine"])
    p.add_argument(
        "--wsd-decay-shape",
        type=str,
        default="linear",
        choices=["linear", "cosine"],
        help="Decay curve shape for WSD schedule (default: linear; use with --min-lr-ratio 0.0)",
    )
    p.add_argument(
        "--min-lr-ratio",
        type=float,
        default=0.0,
        help="Floor of the LR schedule multiplier in [0, 1] (default: 0.0 so WSD/cosine "
        "decay cleanly to a zero LR at the final step; CLI override preserved)",
    )
    p.add_argument(
        "--ema-decay",
        type=float,
        default=0.0,
        help="FP32 EMA shadow of model weights updated after each optimizer step "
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
    p.add_argument("--engram-lr-mult", type=float, default=5.0)
    p.add_argument("--engram-wd", type=float, default=0.0)
    p.add_argument("--engram-dropout", type=float, default=0.1)
    p.add_argument(
        "--engram-sparse-adamw",
        action="store_true",
        help="Use RowSparseAdamW for engram_table.* parameters (updates active rows only)",
    )
    p.add_argument(
        "--engram-lazy-lion",
        action="store_true",
        help="Use zero-sync BF16 Row-Sparse Lazy Lion for engram_table.* (-75%% opt VRAM, arXiv:2612.13575)",
    )
    p.add_argument(
        "--engram-beta2",
        type=float,
        default=0.99,
        help="Lazy Lion beta2 for engram tables (default 0.99, matching the JAX/TPU port; NOT the AdamW 0.95)",
    )
    p.add_argument(
        "--muon-gs",
        action="store_true",
        help="Use MuonGS Gram-Schmidt radial projection (wd=0, arXiv:2610.37647)",
    )
    p.add_argument(
        "--muon-pe6",
        action="store_true",
        help="Use 6-step Polar Express orthogonalization instead of NS5 in Muon",
    )
    p.add_argument(
        "--samuon-gamma",
        type=float,
        default=1.0,
        help="SAMuon-lite bulk spectral boost gamma (>1.0, e.g. 2.5, arXiv:2608.25990)",
    )
    p.add_argument(
        "--strict-opt-resume",
        action="store_true",
        help="Fail-closed on optimizer state mismatch during resume (arXiv:2612.40610)",
    )
    p.add_argument(
        "--z-loss-weight",
        type=float,
        default=None,
        help="Optional logit z-loss weight override (default: keep preset config value)",
    )
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument(
        "--check-finite-grads",
        action="store_true",
        help="Deprecated compatibility flag (non-finite grad_norm checks now run on every step)",
    )
    p.add_argument("--warmup-frac", type=float, default=0.05)
    p.add_argument("--decay-frac", type=float, default=0.15)
    p.add_argument(
        "--warmup-steps",
        type=int,
        default=None,
        help="Optional exact integer warmup step count overriding --warmup-frac (>=0; None/-1 uses --warmup-frac)",
    )
    p.add_argument(
        "--decay-steps",
        type=int,
        default=None,
        help="Optional exact integer WSD decay step count overriding --decay-frac (>=0; None/-1 uses --decay-frac)",
    )
    p.add_argument(
        "--stop-before-decay",
        action="store_true",
        help="For WSD schedule, save ckpt_stable_end.pt at the end of the stable plateau and stop before decay",
    )
    p.add_argument(
        "--save-before-decay",
        action="store_true",
        help="For WSD schedule, synchronously flush ckpt_stable_end.pt right before decay begins (for clean branch/resume without stopping)",
    )

    # Precision & performance
    p.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--no-compile", action="store_true", help="Disable torch.compile")
    p.add_argument(
        "--compile-mode",
        type=str,
        default="default",
        choices=["default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"],
        help="torch.compile optimization mode on CUDA",
    )
    p.add_argument("--compile-optimizer", action="store_true", help="Compile batched Muon Newton-Schulz on CUDA")
    p.add_argument(
        "--cudagraphs",
        action="store_true",
        help="Capture static CUDA graphs per (shape, aux_exit) micro-step to eliminate CPU launch overhead",
    )
    p.add_argument(
        "--no-fused-ops",
        action="store_true",
        help="Disable custom fused Triton QK-Norm+RoPE and SwiGLU kernels (use PyTorch/Inductor fusion)",
    )
    p.add_argument(
        "--seq-warmup-frac",
        type=float,
        default=0.0,
        help="Optional fraction of steps for sequence-length warmup (e.g. 0.2 -> 512/1024 -> 2048 at constant tokens/step; 0=off)",
    )
    p.add_argument(
        "--seq-warmup-min-len",
        type=int,
        default=512,
        help="Minimum sequence length stage when --seq-warmup-frac > 0",
    )
    p.add_argument("--grad-checkpoint", action="store_true", help="Enable full gradient checkpointing")
    p.add_argument(
        "--grad-checkpoint-mode",
        type=str,
        default="none",
        choices=["none", "mlp", "every2", "loop", "tail_loop", "full", "powlu"],
        help="Selective activation checkpointing mode (none|mlp|every2|loop|tail_loop|full|powlu)",
    )
    p.add_argument(
        "--ckpt-trigger-r",
        type=int,
        default=4,
        help="Loop count threshold R > trigger_r enabling tail_loop checkpointing (default: 4)",
    )
    p.add_argument(
        "--ckpt-from-loop",
        type=int,
        default=3,
        help="First 0-based core loop index checkpointed under tail_loop when R > --ckpt-trigger-r (default: 3)",
    )
    p.add_argument("--ce-chunk-size", type=int, default=1024, help="Chunk size for linear CE loss")
    p.add_argument(
        "--ce-backend",
        type=str,
        default="auto",
        choices=["auto", "triton", "cce", "cce_torch_compile", "chunked", "liger"],
        help="Linear cross-entropy backend (auto prefers specialized D<=256 Triton kernel on CUDA)",
    )
    p.add_argument(
        "--sdpa-backend",
        type=str,
        default="auto",
        choices=["auto", "cudnn", "flash", "efficient", "math", "triton"],
        help="SDPA kernel backend hint on CUDA ('triton' enables the opt-in triton_attn.py path)",
    )
    p.add_argument(
        "--use-triton-attn",
        action="store_true",
        help="[B3/Wave-2] Opt-in triton_attn.py GQA-native fused-gate attention (default off; A/B first)",
    )
    p.add_argument(
        "--use-triton-powlu-gemm",
        action="store_true",
        help="[B3/Wave-2] Opt-in dual-acc Triton PowLU GEMM path (default off; A/B first)",
    )
    p.add_argument(
        "--use-fused-conformal-g2",
        action="store_true",
        help="[B3/Wave-2] Opt-in ConformalG2 pointwise blend/rot fusion (default off; A/B first)",
    )
    p.add_argument("--fp8", dest="fp8", action="store_true", help="Enable Blackwell FP8 linear training via torchao.float8")
    p.add_argument(
        "--no-fp8",
        dest="fp8",
        action="store_false",
        default=argparse.SUPPRESS,
        help="Explicitly disable FP8 linear training (BF16/FP16/FP32 default)",
    )
    p.set_defaults(fp8=False)
    p.add_argument(
        "--fp8-recipe",
        type=str,
        default="auto",
        choices=["auto", "tensorwise", "rowwise"],
        help=(
            "torchao Float8LinearConfig recipe when --fp8 is enabled. "
            "'auto' (default) picks rowwise for looped models (R>1, more stable under "
            "looped weight sharing) and tensorwise otherwise."
        ),
    )
    p.add_argument(
        "--fp8-backend",
        type=str,
        default="torchao",
        choices=["torchao", "native", "mxfp8"],
        help=(
            "FP8 linear backend when --fp8 is enabled (P0-2 wiring): 'torchao' "
            "(default, Float8Linear), 'native' (NativeCachedFP8Linear: fused Triton "
            "rowwise quant, Stage-A BF16 dW, refresh_fp8_weights after every "
            "non-skipped step), 'mxfp8' (MXFP8Linear 1x32 e8m0 via tl.dot_scaled)."
        ),
    )
    p.add_argument(
        "--fp8-dw-mode",
        type=str,
        default="bf16",
        choices=["bf16", "fp8_sr", "fp8_rne", "fp8"],
        help=(
            "dW computation mode for the native/mxfp8 backends: 'bf16' (default, "
            "sawtooth-safe Stage A), 'fp8_sr' (Stage B with stochastic rounding), "
            "'fp8_rne' (Stage B with round-to-nearest-even), or the legacy alias "
            "'fp8' (resolved to 'fp8_sr')."
        ),
    )
    p.add_argument(
        "--fp8-ce",
        action="store_true",
        default=False,
        help=(
            "Enable FP8 for the cross-entropy / logit path (passes fp8_ce=True into "
            "the model config and checkpoint metadata). Requires an FP8-capable CE "
            "backend; ignored with a warning when the active ce_backend does not "
            "support FP8 logits. WARNING: FP8 e4m3 backward grad quantization was the "
            "root cause of val_loss/gn sawtooth instability on RTX 5090 (#347). "
            "Keep disabled (default) unless verified stable on your workload."
        ),
    )
    p.add_argument(
        "--no-fp8-ce",
        action="store_true",
        default=False,
        help=(
            "Disable FP8 CE even when resuming from a checkpoint that was saved "
            "with --fp8-ce (for bf16 cooldown transitions)."
        ),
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
        "--deep-supervision",
        type=str,
        default="full",
        choices=["full", "stochastic", "final_only"],
        help="Multi-exit supervision mode for looped models (full|stochastic|final_only)",
    )
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])

    # Data, checkpointing & logging
    p.add_argument("--synthetic", action="store_true", help="Use offline synthetic tokens")
    p.add_argument(
        "--data-path",
        type=str,
        default="",
        help="Path to manifest.json, shard dir, or glob of uint32 .bin shards (HF streaming if empty)",
    )
    p.add_argument(
        "--source-weights",
        type=str,
        default="",
        help="Optional comma-separated source weights override (e.g. fineweb=0.6,math=0.2,code=0.2)",
    )
    p.add_argument("--prefetch-batches", type=int, default=4, help="Async prefetch queue size for .bin shards")
    p.add_argument("--dataset", type=str, default="HuggingFaceFW/fineweb-edu")
    p.add_argument("--dataset-config", type=str, default="sample-10BT")
    p.add_argument("--val-batches", type=int, default=16)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument(
        "--mfu-peak-tflops",
        type=float,
        default=0.0,
        help=(
            "Peak TFLOPS denominator for MFU logging in metrics.jsonl (B8). "
            "0.0 (default) disables the mfu_pct field; achieved tflops is always logged. "
            "e.g. 503 for sm_120 BF16 fp32-acc, 1006 plain FP8, 2012 MXFP8."
        ),
    )
    p.add_argument(
        "--no-prebucket-warmup",
        action="store_true",
        help=(
            "Disable the pre-bucketed T/R warmup (B8). By default, when a seq-length "
            "or loop curriculum is active, one fwd+bwd per planned (T, B, R) bucket "
            "runs before the timed loop so compile/capture stalls never land mid-run."
        ),
    )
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
    p.add_argument(
        "--no-save-best",
        action="store_true",
        help="Skip saving ckpt_best.pt when validation perplexity improves",
    )
    p.add_argument(
        "--no-save-stable-end",
        action="store_true",
        help="Skip routine ckpt_stable_end.pt before WSD decay (overridden by --stop-before-decay / --save-before-decay)",
    )
    p.add_argument(
        "--no-save-final",
        action="store_true",
        help="Skip saving ckpt_final.pt at the end of training",
    )
    p.add_argument(
        "--save-final-weights-only",
        action="store_true",
        help="Save ckpt_final.pt with config + model_state_dict only (omits optimizer/RNG/data state; cannot be resumed)",
    )
    p.add_argument("--resume", type=str, default="", help="Resume from 'auto' or explicit checkpoint path")
    p.add_argument("--backup-dir", type=str, default="", help="Optional directory to mirror checkpoints (e.g. Google Drive)")
    p.add_argument("--backup-url", type=str, default="", help="Optional HTTP PUT base URL to upload checkpoints (e.g. copyparty)")
    p.add_argument(
        "--sync-checkpoints",
        action="store_true",
        help="Save checkpoints synchronously on the main thread (default: async background writer)",
    )
    p.add_argument("--num-loops", type=int, default=0, help="Override default_num_loops if > 0")
    p.add_argument("--min-loops", type=int, default=0, help="Minimum loop count for var-R stochastic pretraining (0 = fixed)")
    p.add_argument("--max-loops", type=int, default=0, help="Maximum loop count for var-R stochastic pretraining (0 = fixed)")
    p.add_argument(
        "--var-r-schedule",
        type=str,
        default="",
        help="Weighted var-R schedule e.g. '1*:0.05,2:0.15,3:0.20,4:0.40,6:0.10,8:0.10' ('1*' = R=1 spectral anchor)",
    )
    p.add_argument("--r-min-sup", type=int, default=None, help="Override cfg.r_min_sup (0 enables R=1 supervision)")
    p.add_argument("--use-lc-moa", action="store_true", help="Enable P1 Loop-Conditioned Mixture of Activations (arXiv:2605.26647)")
    p.add_argument("--use-unit-rms-norm", action="store_true", help="Enable P1 UnitRMSNorm weight normalization")
    p.add_argument("--use-tiered-quad-head", action="store_true", help="Enable P1 Tiered Quad-RBF shortlist head")
    p.add_argument("--tiered-quad-k", type=int, default=0, help="Shortlist size K for --use-tiered-quad-head (default 8192)")
    p.add_argument("--engram-pre-coda", action="store_true", help="Force-enable Engram pre-coda PLE site")
    p.add_argument("--no-engram-pre-coda", action="store_true", help="Disable Engram pre-coda PLE site (v5 P0 default)")
    p.add_argument("--no-engram-pre-proj-ple", action="store_true", help="Disable v5 pre-projection PLE (use v4 full dim->dim gate)")
    p.add_argument("--loop-mtp-weight", type=float, default=None, help="Override cfg.loop_mtp_weight (LoopMTP-Latent cosine loss)")
    p.add_argument("--dispersion-loss-weight", type=float, default=None, help="Override cfg.dispersion_loss_weight (IsoLM RBF dispersion)")
    p.add_argument("--no-oec", action="store_true", help="Disable post-step Output Embedding Centering")
    p.add_argument("--no-hadasmooth", action="store_true", help="Disable pre-head HadaSmooth rotation")
    p.add_argument("--no-spelling-bee", action="store_true", help="Disable Spelling Bee byte encoder")
    p.add_argument("--no-depth-attention", action="store_true", help="Disable 3-slot pre-RoPE Depth-Attention")
    p.add_argument("--no-x0r", action="store_true", help="Disable X0R read-only input anchor")
    p.add_argument(
        "--loop-curriculum",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Progressive loop curriculum: train with r=--loop-curriculum-start-loops for the "
            "first --loop-curriculum-switch-frac of steps, then r=--loop-curriculum-end-loops "
            "(default off for fresh runs; inherited from the checkpoint on resume; "
            "--no-loop-curriculum force-disables it). The absolute switch step is persisted "
            "in checkpoints so lease resumes never reset the schedule."
        ),
    )
    p.add_argument(
        "--loop-curriculum-start-loops",
        type=int,
        default=0,
        help="r during the first curriculum phase (0 = saved value or default 2)",
    )
    p.add_argument(
        "--loop-curriculum-end-loops",
        type=int,
        default=0,
        help="r during the final curriculum phase (0 = saved value or cfg.default_num_loops)",
    )
    p.add_argument(
        "--loop-curriculum-switch-frac",
        type=float,
        default=0.0,
        help="Fraction of total steps after which r switches start->end (0 = saved value or 0.65)",
    )
    p.add_argument(
        "--loop-curriculum-switch-step",
        type=int,
        default=0,
        help="Absolute 1-based step of the r switch (0 = derive from switch-frac; persisted in checkpoints)",
    )
    p.add_argument(
        "--no-quad-rbf-head",
        action="store_true",
        help="Disable Signed Hermite-2 Quad-RBF output head (sets use_quad_rbf_head=False)",
    )
    p.add_argument(
        "--engram-version",
        type=int,
        default=None,
        choices=[1, 2, 4],
        help="Optional override for ModelConfig.engram_version (1, 2, or 4)",
    )
    p.add_argument(
        "--no-engram",
        action="store_true",
        help="Disable Engram conditional memory (sets use_engram=False); keeps all other arch flags",
    )
    p.add_argument(
        "--small-engram-for-test",
        action="store_true",
        help="Shrink Engram prime sizes for fast CPU smoke testing (never use for real runs)",
    )
    return p.parse_args(argv)


def _compute_grad_norm(params: list[nn.Parameter], device: torch.device) -> torch.Tensor:
    """Compute total L2 gradient norm over a parameter list without host syncs."""
    dense_grads = [p.grad for p in params if p.grad is not None and not p.grad.is_sparse]
    sparse_grads = [p.grad for p in params if p.grad is not None and p.grad.is_sparse]
    parts: list[torch.Tensor] = []
    if dense_grads:
        parts.extend(n.float() for n in torch._foreach_norm(dense_grads, 2.0))
    for g in sparse_grads:
        parts.append(g.coalesce().values().float().norm(2))
    if not parts:
        return torch.zeros((), dtype=torch.float32, device=device)
    return torch.linalg.vector_norm(torch.stack(parts))


def resolve_fp8_ce(
    args: argparse.Namespace,
    cfg: ModelConfig,
    resume_payload: Optional[dict[str, Any]],
) -> bool:
    """Resolve the fp8_ce flag: CLI > checkpoint inheritance > config default.

    P1-4 (r2): delegates to the centralized `optim.resolve_fp8_ce_flag` so
    pretrain, KD, SFT and GRPO all apply the same muon guard, backend /
    eligibility check and quad-RBF effectiveness requirement, and checkpoint
    metadata only records fp8_ce when it is actually effective.
    """
    return resolve_fp8_ce_flag(
        cfg,
        args,
        stage="pretrain",
        resume_payload=resume_payload,
        inherit_checkpoint=True,
        quad_rbf_effective=bool(getattr(cfg, "use_quad_rbf_head", False)),
    )


def _snapshot_engram_ema_buffers(
    raw_model: nn.Module,
) -> Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Clone the 3 FP32 Engram EMA buffers (516 B) without toggling _ema_update_active."""
    etbl = getattr(raw_model, "engram_table", None)
    if etbl is None or not bool(getattr(etbl, "ema_zero_mean", False)):
        return None
    u = getattr(etbl, "ema_mean_uni", None)
    h = getattr(etbl, "ema_mean_hash", None)
    s = getattr(etbl, "ema_steps", None)
    if u is None or h is None or s is None:
        return None
    return (u.detach().clone(), h.detach().clone(), s.detach().clone())


def _restore_engram_ema_buffers(
    raw_model: nn.Module,
    snap: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
) -> None:
    """Restore the 3 FP32 Engram EMA buffers captured before warmup."""
    if snap is None:
        return
    etbl = getattr(raw_model, "engram_table", None)
    if etbl is None:
        return
    with torch.no_grad():
        etbl.ema_mean_uni.copy_(snap[0])
        etbl.ema_mean_hash.copy_(snap[1])
        etbl.ema_steps.copy_(snap[2])


def _is_oom_error(err: BaseException) -> bool:
    """Return True if err is an OutOfMemoryError or wraps one (e.g. BackendCompilerFailed)."""
    oom_types = tuple(
        t
        for t in (
            getattr(torch, "OutOfMemoryError", None),
            getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None),
        )
        if isinstance(t, type) and issubclass(t, BaseException)
    )
    seen: set[int] = set()
    cur: Optional[BaseException] = err
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if oom_types and isinstance(cur, oom_types):
            return True
        if "out of memory" in str(cur).lower():
            return True
        nxt = getattr(cur, "inner_exception", None)
        if isinstance(nxt, BaseException) and id(nxt) not in seen:
            cur = nxt
            continue
        nxt = getattr(cur, "__cause__", None) or getattr(cur, "__context__", None)
        cur = nxt if isinstance(nxt, BaseException) else None
    return False


def train(args: argparse.Namespace) -> dict:
    if args.seq_len <= 0 or args.batch_size <= 0 or args.grad_accum <= 0:
        raise ValueError(
            f"seq_len ({args.seq_len}), batch_size ({args.batch_size}), and grad_accum ({args.grad_accum}) must be > 0"
        )
    if args.warmup_frac < 0.0 or args.decay_frac < 0.0 or (args.warmup_frac + args.decay_frac) > 1.0 + 1e-9:
        raise ValueError(
            f"Invalid LR fractions: warmup_frac={args.warmup_frac}, decay_frac={args.decay_frac} (sum must be <= 1.0)"
        )
    _wu_arg = getattr(args, "warmup_steps", None)
    _dc_arg = getattr(args, "decay_steps", None)
    if _wu_arg is not None and int(_wu_arg) < -1:
        raise ValueError(f"warmup_steps must be >= 0 (or None/-1 to use --warmup-frac), got {_wu_arg}")
    if _dc_arg is not None and int(_dc_arg) < -1:
        raise ValueError(f"decay_steps must be >= 0 (or None/-1 to use --decay-frac), got {_dc_arg}")
    if int(getattr(args, "ckpt_trigger_r", 4)) < 0 or int(getattr(args, "ckpt_from_loop", 3)) < 0:
        raise ValueError(
            f"ckpt_trigger_r ({getattr(args, 'ckpt_trigger_r', 4)}) and "
            f"ckpt_from_loop ({getattr(args, 'ckpt_from_loop', 3)}) must be >= 0"
        )
    if not (0.0 <= args.min_lr_ratio <= 1.0):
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
    if not (0.0 <= args.seq_warmup_frac <= 1.0):
        raise ValueError(f"seq_warmup_frac must be in [0, 1], got {args.seq_warmup_frac}")
    z_loss_override = getattr(args, "z_loss_weight", None)
    if z_loss_override is not None and (not math.isfinite(float(z_loss_override)) or float(z_loss_override) < 0.0):
        raise ValueError(f"z_loss_weight must be finite and >= 0, got {z_loss_override}")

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

    # [B3] Resolve Wave-2 opt-in flags (safe defaults OFF). --sdpa-backend triton
    # maps to cfg.use_triton_attn=True with sdpa_backend="auto" so GQAAttention's
    # non-triton fallback (masked / KV-cache paths) never passes an unknown backend
    # name into _run_sdpa.
    sdpa_backend = args.sdpa_backend
    use_triton_attn = bool(getattr(args, "use_triton_attn", False))
    if sdpa_backend == "triton":
        use_triton_attn = True
        sdpa_backend = "auto"
    use_triton_powlu_gemm = bool(getattr(args, "use_triton_powlu_gemm", False))
    use_fused_conformal_g2 = bool(getattr(args, "use_fused_conformal_g2", False))

    overrides: dict[str, Any] = {
        "engram_dropout": args.engram_dropout,
        "ce_chunk_size": args.ce_chunk_size,
        "ce_backend": args.ce_backend,
        "sdpa_backend": sdpa_backend,
        "use_triton_attn": use_triton_attn,
        "use_triton_powlu_gemm": use_triton_powlu_gemm,
        "use_fused_conformal_g2": use_fused_conformal_g2,
        "use_fused_ops": not args.no_fused_ops,
    }
    if args.num_loops > 0:
        overrides["default_num_loops"] = args.num_loops
    if getattr(args, "r_min_sup", None) is not None:
        overrides["r_min_sup"] = int(args.r_min_sup)
    if getattr(args, "use_lc_moa", False):
        overrides["use_lc_moa"] = True
    if getattr(args, "use_unit_rms_norm", False):
        overrides["use_unit_rms_norm"] = True
    if getattr(args, "use_tiered_quad_head", False):
        overrides["use_tiered_quad_head"] = True
    if getattr(args, "tiered_quad_k", 0) > 0:
        overrides["tiered_quad_k"] = int(args.tiered_quad_k)
    if getattr(args, "engram_pre_coda", False):
        overrides["engram_pre_coda_site"] = True
    if getattr(args, "no_engram_pre_coda", False):
        overrides["engram_pre_coda_site"] = False
    if getattr(args, "no_engram_pre_proj_ple", False):
        overrides["engram_pre_proj_ple"] = False
    if getattr(args, "loop_mtp_weight", None) is not None:
        overrides["loop_mtp_weight"] = float(args.loop_mtp_weight)
    if getattr(args, "dispersion_loss_weight", None) is not None:
        overrides["dispersion_loss_weight"] = float(args.dispersion_loss_weight)
    if getattr(args, "no_oec", False):
        overrides["use_oec"] = False
    if getattr(args, "no_hadasmooth", False):
        overrides["use_hadasmooth"] = False
    if getattr(args, "no_spelling_bee", False):
        overrides["use_spelling_bee"] = False
    if getattr(args, "no_depth_attention", False):
        overrides["use_depth_attention"] = False
    if getattr(args, "no_x0r", False):
        overrides["use_x0r"] = False
    if getattr(args, "no_quad_rbf_head", False):
        overrides["use_quad_rbf_head"] = False
    if getattr(args, "no_engram", False):
        overrides["use_engram"] = False
    if getattr(args, "engram_version", None) is not None:
        overrides["engram_version"] = int(args.engram_version)
    if z_loss_override is not None:
        overrides["z_loss_weight"] = float(z_loss_override)
    if args.small_engram_for_test:
        base_preset = get_preset_config(args.variant)
        n2 = len(base_preset.engram_2gram_primes)
        n3 = len(base_preset.engram_3gram_primes)
        small_2_pool = (1009, 1013, 1019, 1021, 1031, 1033)
        small_3_pool = (2003, 2011, 2017, 2027, 2029, 2039)
        overrides["engram_2gram_primes"] = small_2_pool[:n2]
        overrides["engram_3gram_primes"] = small_3_pool[:n3]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    resume_path = find_resume_checkpoint(out_dir, args.resume)
    resume_payload: Optional[dict[str, Any]] = None
    if resume_path is not None:
        resume_payload = torch.load(resume_path, map_location="cpu", weights_only=False)
        if bool(resume_payload.get("weights_only_checkpoint", False)) or (
            resume_payload.get("optimizer_state_dict") is None
        ):
            raise ValueError(
                f"Cannot --resume from weights-only checkpoint {resume_path} "
                f"(weights_only_checkpoint={bool(resume_payload.get('weights_only_checkpoint', False))}, "
                f"optimizer_state_dict missing). Use a full checkpoint (e.g. ckpt_stable_end.pt)."
            )
        cfg = ModelConfig.from_dict(resume_payload["config"])
        cfg.ce_chunk_size = args.ce_chunk_size
        cfg.ce_backend = args.ce_backend
        cfg.sdpa_backend = sdpa_backend
        cfg.use_triton_attn = bool(getattr(cfg, "use_triton_attn", False)) or use_triton_attn
        cfg.use_triton_powlu_gemm = bool(getattr(cfg, "use_triton_powlu_gemm", False)) or use_triton_powlu_gemm
        cfg.use_fused_conformal_g2 = bool(getattr(cfg, "use_fused_conformal_g2", False)) or use_fused_conformal_g2
        cfg.use_fused_ops = not args.no_fused_ops
        if z_loss_override is not None:
            cfg.z_loss_weight = float(z_loss_override)
    else:
        cfg = get_preset_config(args.variant, **overrides)

    load_canon = (resume_payload is None) and (not args.synthetic)
    saved_canon = (
        resume_payload["model_state_dict"].get("engram_table.canon_table")
        if resume_payload is not None
        else None
    )

    # Pass 3: resolve FP8 recipe and detect checkpoint FP8 state BEFORE building the
    # model, so apply_fp8_training runs BEFORE load_state_dict. This fixes the
    # fp8->fp8 resume path (Float8Linear state dict keys need Float8Linear modules
    # to receive them) and enables clean fp8->bf16 cooldown transitions.
    fp8_recipe = args.fp8_recipe
    if fp8_recipe == "auto":
        from fp8_utils import recommend_fp8_recipe

        fp8_recipe = recommend_fp8_recipe(
            bool(getattr(cfg, "is_looped", False)),
            int(getattr(cfg, "default_num_loops", 1)),
        )

    # Detect FP8 checkpoint metadata for cooldown transition handling.
    ckpt_fp8_meta = (resume_payload or {}).get("fp8", {}) if resume_payload is not None else {}
    ckpt_had_fp8 = bool(ckpt_fp8_meta.get("enabled", False))

    # Pass 3: fp8_ce flag resolution with safety guardrails (see resolve_fp8_ce).
    fp8_ce_enabled = resolve_fp8_ce(args, cfg, resume_payload)

    # Pass 3: warn on FP8 checkpoint -> non-FP8 run (cooldown transition).
    # Only torchao Float8Linear alters state_dict keys; native and mxfp8 keep
    # standard nn.Linear keys so resuming them in BF16/FP32 is seamless.
    ckpt_fp8_backend = str(ckpt_fp8_meta.get("backend", "")).strip()
    ckpt_fp8_recipe = str(ckpt_fp8_meta.get("recipe", "?"))
    if not ckpt_fp8_backend and ckpt_fp8_recipe.startswith("mxfp8"):
        ckpt_fp8_backend = "mxfp8"
    if resume_payload is not None and ckpt_had_fp8 and not args.fp8:
        if ckpt_fp8_backend in ("native", "mxfp8"):
            print(
                f"[fp8-cooldown] note: resuming {ckpt_fp8_backend} FP8 checkpoint "
                f"(recipe={ckpt_fp8_recipe}) with --fp8 disabled; state_dict keys are nn.Linear-compatible.",
                flush=True,
            )
        else:
            print(
                f"[fp8-cooldown] warning: checkpoint was saved with --fp8 "
                f"(backend={ckpt_fp8_backend or 'torchao'}, recipe={ckpt_fp8_recipe}) "
                f"but this run has --fp8 disabled. Float8Linear state dict keys may not match. "
                f"If load fails, re-run with --fp8 --fp8-recipe {ckpt_fp8_recipe} "
                f"to resume in FP8, or use the fp8->bf16 weight export path.",
                flush=True,
            )

    model = build_model(cfg, canon_table=saved_canon, load_canon_from_tokenizer=load_canon)

    # Decouple runtime --cudagraphs dropout override from saved checkpoint config provenance.
    if args.cudagraphs and getattr(model, "engram_table", None) is not None:
        if model.engram_table.dropout.p > 0.0:
            print(
                f"[cudagraphs] warning: forcing runtime engram_dropout {model.engram_table.dropout.p} -> 0.0 "
                f"(static CUDA graph replay freezes dropout masks; checkpoint config preserves {cfg.engram_dropout})",
                flush=True,
            )
        model.engram_table.dropout.p = 0.0
    ckpt_mode = args.grad_checkpoint_mode
    if args.grad_checkpoint and ckpt_mode == "none":
        ckpt_mode = "full"
    ckpt_trigger_r = int(getattr(args, "ckpt_trigger_r", 4))
    ckpt_from_loop = int(getattr(args, "ckpt_from_loop", 3))
    if ckpt_mode == "powlu" and "powlu" not in tuple(
        getattr(unwrap_model(model), "VALID_CKPT_MODES", ())
    ):
        # Legacy model.py without a native "powlu" mode: emulate powlu-only selective
        # remat from the trainer (checkpoint just the PowLU activation calls).
        model.set_grad_checkpointing("none")
        _powlu_remat_restore = _enable_powlu_selective_remat(model)
        print(
            "[train] ckpt=powlu: model.py has no native powlu mode; using trainer-side "
            "PowLU-only selective remat",
            flush=True,
        )
    else:
        _set_ckpt_params = inspect.signature(model.set_grad_checkpointing).parameters
        _ckpt_kw: dict[str, Any] = {}
        if "trigger_r" in _set_ckpt_params:
            _ckpt_kw["trigger_r"] = ckpt_trigger_r
        if "from_loop" in _set_ckpt_params:
            _ckpt_kw["from_loop"] = ckpt_from_loop
        model.set_grad_checkpointing(ckpt_mode, **_ckpt_kw)
        _powlu_remat_restore = None
    model.set_sdpa_backend(sdpa_backend)
    model.set_fused_ops(not args.no_fused_ops)
    # Move to target device BEFORE FP8 conversion so apply_fp8_training sees the
    # real CUDA device (its sm_89 capability guard is dead when run on CPU).
    model.to(device)

    # Apply FP8 conversion after .to(device) but BEFORE load_state_dict so
    # Float8Linear modules exist on the target device to receive FP8 checkpoint
    # state dict entries.
    fp8_backend = str(getattr(args, "fp8_backend", "torchao"))
    fp8_effective_recipe = "mxfp8_1x32_e8m0" if fp8_backend == "mxfp8" else fp8_recipe
    if args.fp8:
        fp8_stats = apply_fp8_training(model, recipe=fp8_recipe, fp8_backend=fp8_backend, dw_mode=resolve_fp8_dw_mode(getattr(args, "fp8_dw_mode", "bf16")))
        print(
            f"[fp8] backend={fp8_backend} recipe={fp8_effective_recipe} converted={fp8_stats['converted']} "
            f"skipped={fp8_stats['skipped']} aligned16={fp8_stats['aligned_16']} "
            f"aligned32={fp8_stats['aligned_32']}",
            flush=True,
        )

    if resume_payload is not None:
        model.load_state_dict(dict(resume_payload["model_state_dict"]), strict=True)
        if args.fp8:
            # P0-2: loading weights invalidates every cached FP8/MXFP8
            # quantization; refresh so the first step never reads stale caches.
            n_refreshed = refresh_fp8_weights(model)
            if n_refreshed:
                print(
                    f"[fp8] refreshed {n_refreshed} cached FP8/MXFP8 weight(s) after load_state_dict",
                    flush=True,
                )
        # Quad-RBF guardrail: legacy Stage 1 checkpoints may carry an out-of-range
        # raw quad_c_det (drifted 0.05 -> 3.90 with no WD). The forward read clamps
        # it to [0, 1] and the post-step projection pulls the raw value back into
        # the gradient-live open interval, so loading stays clean and unchanged.
        raw_qcd = getattr(unwrap_model(model), "quad_c_det", None)
        if raw_qcd is not None:
            raw_val = float(raw_qcd.detach().float().cpu())
            if raw_val < 0.0 or raw_val > 1.0:
                print(
                    f"[quad-c_det] warning: resumed raw value {raw_val:.4f} is outside [0, 1]; "
                    f"the forward read clamps it to {min(max(raw_val, 0.0), 1.0):.4f} and the "
                    f"post-step projection pulls the raw parameter into "
                    f"({QUAD_C_DET_PROJ_MIN}, {QUAD_C_DET_PROJ_MAX}).",
                    flush=True,
                )

    param_counts = count_parameters(model)
    print(
        f"[model] variant={cfg.variant} vocab={cfg.vocab_size} d_emb={cfg.d_emb} "
        f"effective_layers={cfg.effective_layers} "
        f"backbone_params={param_counts['backbone_params']:,} "
        f"({param_counts['backbone_params']/1e6:.3f}M) | "
        f"engram_params={param_counts['engram_params']:,} "
        f"({param_counts['engram_params']/1e6:.3f}M) | "
        f"total_params={param_counts['total_params']:,} "
        f"({param_counts['total_params']/1e6:.3f}M)",
        flush=True,
    )

    optimizer = build_optimizer(
        model,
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
        engram_sparse_adamw=bool(getattr(args, "engram_sparse_adamw", False)),
        use_muon_gs=bool(getattr(args, "muon_gs", False)),
        use_pe6=bool(getattr(args, "muon_pe6", False)),
        samuon_gamma=float(getattr(args, "samuon_gamma", 1.0)),
        engram_lazy_lion=bool(getattr(args, "engram_lazy_lion", False)),
        engram_beta2=float(getattr(args, "engram_beta2", 0.99)),
        muon_hybrid_polar=bool(getattr(args, "muon_hybrid_polar", False)),
    )

    start_step = 0
    tokens_seen = 0
    best_val_ppl = float("inf")
    last_val_ppl: Optional[float] = None

    if resume_payload is not None:
        saved_opt_sd = resume_payload.get("optimizer_state_dict")
        if bool(resume_payload.get("weights_only_checkpoint", False)) or saved_opt_sd is None:
            raise ValueError(
                f"Cannot --resume from weights-only checkpoint {resume_path}; "
                f"use a full checkpoint (e.g. ckpt_stable_end.pt)."
            )
        opt_resume_status = load_optimizer_state_compat(
            optimizer,
            saved_opt_sd,
            unwrap_model(model),
            saved_model_sd=resume_payload.get("model_state_dict"),
            strict_manifest=bool(getattr(args, "strict_opt_resume", False)),
        )
        if scaler.is_enabled() and "scaler_state_dict" in resume_payload:
            scaler.load_state_dict(resume_payload["scaler_state_dict"])
        start_step = int(resume_payload.get("step", 0))
        tokens_seen = int(resume_payload.get("tokens_seen", 0))
        if resume_payload.get("best_val_ppl") is not None:
            best_val_ppl = float(resume_payload["best_val_ppl"])
        last_val_ppl = resume_payload.get("val_ppl")
        print(
            f"[resume] loaded {resume_path} at step={start_step} tokens_seen={tokens_seen:,} "
            f"opt_state={opt_resume_status}",
            flush=True,
        )

    # Parse optional var-R stochastic loop sampling schedule BEFORE compile/cudagraphs/warmup
    # so Dynamo cache limits, cudagraph rejection, and prebucket warmup all see the active R set.
    var_r_entries: list[tuple[int, float, bool]] = []
    var_r_sched_str = str(getattr(args, "var_r_schedule", "") or "").strip()
    if cfg.is_looped and var_r_sched_str:
        w_sum = 0.0
        for part in var_r_sched_str.split(","):
            part = part.strip()
            if not part:
                continue
            r_tok, w_tok = part.split(":")
            r_tok = r_tok.strip()
            is_anchor = r_tok.endswith("*")
            r_val = int(r_tok[:-1] if is_anchor else r_tok)
            w_val = float(w_tok)
            if r_val < 1 or w_val <= 0.0:
                raise ValueError(f"Invalid --var-r-schedule entry: {part!r}")
            var_r_entries.append((r_val, w_val, is_anchor))
            w_sum += w_val
        var_r_entries = [(rv, wv / w_sum, ia) for rv, wv, ia in var_r_entries]
    elif cfg.is_looped and (getattr(args, "min_loops", 0) > 0 or getattr(args, "max_loops", 0) > 0):
        from model import resolve_loop_range
        lo_r, hi_r = resolve_loop_range(cfg, getattr(args, "min_loops", 0), getattr(args, "max_loops", 0))
        if hi_r > lo_r:
            n_r = hi_r - lo_r + 1
            var_r_entries = [(rv, 1.0 / n_r, rv == 1) for rv in range(lo_r, hi_r + 1)]
    var_r_rng = random.Random(args.seed + 7919)

    if args.cudagraphs and var_r_entries:
        raise ValueError(
            "--cudagraphs cannot be combined with --var-r-schedule or variable-R (--min-loops/--max-loops); "
            "static CUDA graph capture does not dispatch per-step eff_ds/detach_loop_gates."
        )

    effective_compile_mode = args.compile_mode
    if args.cudagraphs and effective_compile_mode in ("reduce-overhead", "max-autotune"):
        # Avoid nested CUDA graphs when StaticStepCUDAGraphRunner captures full micro-steps.
        effective_compile_mode = (
            "max-autotune-no-cudagraphs" if effective_compile_mode == "max-autotune" else "default"
        )
        print(
            f"[cudagraphs] adjusting compile_mode {args.compile_mode} -> {effective_compile_mode} "
            f"for static micro-step graph capture",
            flush=True,
        )

    use_inductor_cudagraphs = (
        use_cuda
        and (not args.no_compile)
        and (not args.cudagraphs)
        and effective_compile_mode in ("reduce-overhead", "max-autotune")
    )

    if use_cuda and not args.no_compile:
        # B8 / P0-6: 64 buckets for fixed-R curriculum, >=128 when var-R is active
        # so multi-depth + stochastic-exit + seq-warmup graphs never evict to eager.
        min_dynamo_cache = 128 if var_r_entries else 64
        torch._dynamo.config.cache_size_limit = max(
            torch._dynamo.config.cache_size_limit, min_dynamo_cache
        )
        # Keep Python float config scalars constant (see train_sft._compile_sft_model
        # and pytorch#193194): avoids cross-HOP symfloat proxy reuse under dynamic
        # shapes + non-reentrant checkpoint.
        torch._dynamo.config.specialize_float = True
        model = torch.compile(model, mode=effective_compile_mode)

    cg_runner: Optional[StaticStepCUDAGraphRunner] = None
    if args.cudagraphs:
        if scaler.is_enabled():
            print(
                "[cudagraphs] note: fp16 GradScaler active; disabling static CUDA graph capture",
                flush=True,
            )
        else:
            cg_runner = StaticStepCUDAGraphRunner(
                model=model,
                is_looped=cfg.is_looped,
                deep_supervision=args.deep_supervision,
                device=device,
                autocast_ctx=autocast_ctx,
            )
            cg_runner.ensure_static_grads()

    tokens_per_step = args.batch_size * args.grad_accum * args.seq_len
    total_steps = (
        args.max_steps
        if args.max_steps > 0
        else max(1, args.max_tokens // tokens_per_step)
    )
    warmup_steps = (
        int(_wu_arg)
        if (_wu_arg is not None and int(_wu_arg) >= 0)
        else int(total_steps * args.warmup_frac)
    )
    decay_steps = (
        int(_dc_arg)
        if (_dc_arg is not None and int(_dc_arg) >= 0)
        else int(total_steps * args.decay_frac)
    )
    decay_start = max(warmup_steps, total_steps - decay_steps)

    # Progressive loop curriculum (r=start -> r=end). The resolved spec -- including
    # the absolute switch step -- is persisted in every checkpoint, so resuming
    # across leases (even with a different --max-tokens) never resets the schedule.
    saved_lc_spec = (resume_payload or {}).get("loop_curriculum") if resume_payload is not None else None
    lc_spec = resolve_loop_curriculum(
        cfg,
        total_steps,
        enabled=getattr(args, "loop_curriculum", None),
        start_loops=int(getattr(args, "loop_curriculum_start_loops", 0) or 0),
        end_loops=int(getattr(args, "loop_curriculum_end_loops", 0) or 0),
        switch_frac=float(getattr(args, "loop_curriculum_switch_frac", 0.0) or 0.0),
        switch_step=int(getattr(args, "loop_curriculum_switch_step", 0) or 0),
        saved_spec=saved_lc_spec,
        decay_start=decay_start,
    )
    # Pre-allocate standalone 0-d int64 aux_exit tensors (storage_offset == 0 identically)
    # so stochastic deep supervision compiles 2 graphs per (T, B, R) instead of R.
    _aux_r_candidates = [int(cfg.default_num_loops), int(getattr(cfg, "max_loops", 0) or 0)]
    if var_r_entries:
        _aux_r_candidates.extend(int(rv) for rv, _, _ in var_r_entries)
    if lc_spec is not None:
        _aux_r_candidates.append(int(lc_spec["start_loops"]))
        _aux_r_candidates.append(int(lc_spec["end_loops"]))
    _max_aux_r = max(1, max(_aux_r_candidates))
    _aux_exit_tensors = [
        torch.tensor(j, dtype=torch.int64, device=device) for j in range(_max_aux_r)
    ]
    if lc_spec is not None:
        print(
            f"[loop-curriculum] enabled: r={lc_spec['start_loops']} for steps "
            f"1..{lc_spec['switch_step']} then r={lc_spec['end_loops']} for steps "
            f"{lc_spec['switch_step'] + 1}..{total_steps} "
            f"(switch_frac={lc_spec['switch_frac']})",
            flush=True,
        )

    if args.synthetic:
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

    if resume_payload is not None and "data_state" in resume_payload and hasattr(train_stream, "load_state_dict"):
        train_stream.load_state_dict(resume_payload["data_state"])

    metrics_path = out_dir / "metrics.jsonl"
    prefetcher = CUDAStreamPrefetcher(train_stream, device=device, enabled=use_cuda)

    # Restore RNG state AFTER stream/val/prefetcher init so resumed runs don't perturb RNG.
    if resume_payload is not None:
        rng_state = resume_payload.get("rng_state")
        if rng_state is not None:
            if "python" in rng_state:
                random.setstate(rng_state["python"])
            if "torch" in rng_state:
                torch.set_rng_state(rng_state["torch"])
            if use_cuda and rng_state.get("cuda") is not None:
                torch.cuda.set_rng_state_all(rng_state["cuda"])
        if resume_payload.get("var_r_rng_state") is not None:
            var_r_rng.setstate(resume_payload["var_r_rng_state"])
        # Warn if resuming a post-decay WSD checkpoint into a longer stable phase (LR re-heat).
        if args.lr_schedule == "wsd" and decay_steps > 0 and decay_start > 0 and start_step < decay_start:
            prev_decay_start = resume_payload.get("wsd_decay_start")
            prev_in_decay = bool(resume_payload.get("wsd_in_decay", False))
            if prev_in_decay or (prev_decay_start is not None and start_step > int(prev_decay_start)):
                print(
                    f"[wsd-resume] warning: {resume_path} was saved during WSD decay "
                    f"(step={start_step}, prev_decay_start={prev_decay_start}); resuming into "
                    f"stable plateau (new decay_start={decay_start}) will re-heat LR. "
                    f"Use --resume {out_dir / 'ckpt_stable_end.pt'} (or --resume stable_end) "
                    f"to branch cleanly from pre-decay weights.",
                    flush=True,
                )

    print(
        f"[train] device={device} dtype={amp_dtype} opt={args.optimizer} "
        f"sched={args.lr_schedule} steps={start_step}->{total_steps} "
        f"tokens_per_step={tokens_per_step:,} target_tokens={total_steps * tokens_per_step:,} "
        f"warmup={warmup_steps} decay={decay_steps}",
        flush=True,
    )

    def _get_data_state() -> Optional[dict[str, Any]]:
        return prefetcher.state_dict()

    # Unwrapped handle for post-step projections, OEC, and signature inspection.
    raw_train_model = unwrap_model(model)
    _fwd_takes_detach_loop_gates = (
        "detach_loop_gates" in inspect.signature(raw_train_model.forward).parameters
    )
    _oec_fn = getattr(raw_train_model, "center_output_embeddings_", None)
    _oec_takes_skip = callable(_oec_fn) and ("skip" in inspect.signature(_oec_fn).parameters)

    backbone_clip_params: list[nn.Parameter] = []
    engram_clip_params: list[nn.Parameter] = []
    split_engram_uni = bool(getattr(cfg, "engram_split_uni_optim", False))
    for raw_name, p in raw_train_model.named_parameters():
        if not p.requires_grad:
            continue
        clean_name = raw_name
        while clean_name.startswith(("_orig_mod.", "module.")):
            clean_name = clean_name.split(".", 1)[1]
        if clean_name.startswith("engram_table.") and not (
            split_engram_uni and clean_name == "engram_table.engram_uni.weight"
        ):
            engram_clip_params.append(p)
        else:
            backbone_clip_params.append(p)

    # B6: map each param to its optimizer group index so the clip section can
    # fold clip_coef into the right group (no separate grad-scaling pass).
    _param_group_idx: dict[int, int] = {}
    for _gi, _group in enumerate(optimizer.param_groups):
        for _p in _group["params"]:
            _param_group_idx[id(_p)] = _gi

    already_stopped_before_decay = (
        bool(getattr(args, "stop_before_decay", False))
        and args.lr_schedule == "wsd"
        and decay_steps > 0
        and decay_start > 0
        and start_step >= decay_start
    )

    model.train()

    # B8 / P0-6: pre-bucketed T/R warmup. When a seq-length, loop curriculum, or
    # var-R schedule is active, run one fwd+bwd per planned (T, B, R) bucket BEFORE
    # the timed loop so dynamo/inductor compile + autotune stalls never land inside
    # a timed log interval. Opt out with --no-prebucket-warmup. RNG state and the
    # 3 FP32 Engram EMA buffers (516 B) are cloned/restored in try/finally so the
    # warmup never perturbs training or invalidates Dynamo guards (B-3).
    if (
        not already_stopped_before_decay
        and use_cuda
        and not args.no_compile
        and cg_runner is None
        and not getattr(args, "no_prebucket_warmup", False)
        and (args.seq_warmup_frac > 0.0 or lc_spec is not None or bool(var_r_entries))
    ):
        py_rng = random.getstate()
        torch_rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state_all() if use_cuda else None
        _ema_snap = _snapshot_engram_ema_buffers(raw_train_model)
        t_warm0 = time.perf_counter()
        n_warm = 0
        try:
            bucket_shapes: set[tuple[int, int]] = set()
            probe_step = max(1, total_steps // 16)
            for s in range(start_step + 1, total_steps + 1, probe_step):
                b_seq, b_bs = get_curriculum_seq_batch(
                    step=s,
                    total_steps=total_steps,
                    target_seq_len=args.seq_len,
                    target_batch_size=args.batch_size,
                    seq_warmup_frac=args.seq_warmup_frac,
                    min_seq_len=args.seq_warmup_min_len,
                )
                bucket_shapes.add((int(b_seq), int(b_bs)))
            bucket_shapes.add((int(args.seq_len), int(args.batch_size)))
            bucket_loop_specs: set[tuple[int, bool]] = set()
            if var_r_entries:
                for rv, _, ia in var_r_entries:
                    bucket_loop_specs.add((int(rv), bool(ia)))
            elif lc_spec is not None:
                # P2-25 (r2): 2-phase curriculum -> warm ONLY the start and end
                # loop counts (the old stride loop warmed up to 8 intermediate
                # R values the schedule never emits).
                bucket_loop_specs.add((int(lc_spec["start_loops"]), False))
                bucket_loop_specs.add((int(lc_spec["end_loops"]), False))
            else:
                bucket_loop_specs.add((int(cfg.default_num_loops), False))
            r_min_sup_w = max(0, int(getattr(cfg, "r_min_sup", 0)))
            for b_seq, b_bs in sorted(bucket_shapes):
                for b_r, b_anchor in sorted(bucket_loop_specs):
                    # P2-44 + Wave 4: warm the ACTUAL bucket shape with 2 graphs
                    # per (T, B, R): aux_exit=-1 (no-aux path) plus 1 standalone
                    # 0-d int64 tensor aux_exit covering all aux exits in 0..R-2.
                    eff_ds_w = "final_only" if (b_anchor or b_r == 1) else args.deep_supervision
                    aux_exits_w = [-1]
                    if cfg.is_looped and eff_ds_w == "stochastic":
                        n_aux_w = int(b_r) - 1 - r_min_sup_w
                        if n_aux_w > 0:
                            aux_exits_w.append(_aux_exit_tensors[r_min_sup_w])
                    for aux_w in aux_exits_w:
                        x_w = torch.randint(0, cfg.vocab_size, (b_bs, b_seq), device=device)
                        y_w = torch.randint(0, cfg.vocab_size, (b_bs, b_seq), device=device)
                        optimizer.zero_grad(set_to_none=True)
                        with autocast_ctx():
                            if cfg.is_looped:
                                if _fwd_takes_detach_loop_gates:
                                    out_w = model(
                                        x_w,
                                        targets=y_w,
                                        num_loops=b_r,
                                        deep_supervision=eff_ds_w,
                                        aux_exit=aux_w,
                                        detach_loop_gates=b_anchor,
                                    )
                                else:
                                    out_w = model(
                                        x_w,
                                        targets=y_w,
                                        num_loops=b_r,
                                        deep_supervision=eff_ds_w,
                                        aux_exit=aux_w,
                                    )
                            else:
                                out_w = model(x_w, targets=y_w)
                        out_w.loss.backward()
                        n_warm += 1
            torch.cuda.synchronize(device)
            print(
                f"[prebucket-warmup] warmed {n_warm} (T, B, R) buckets in "
                f"{time.perf_counter() - t_warm0:.1f}s",
                flush=True,
            )
        except (torch.OutOfMemoryError, torch.cuda.OutOfMemoryError):
            raise
        except Exception as err:
            if _is_oom_error(err):
                raise
            print(f"[prebucket-warmup] warning: skipped ({err})", flush=True)
        finally:
            # P2-25 (r2) + B-3: always drop warmup grads and restore exact RNG
            # and Engram EMA buffers, even when a warmup bucket raised.
            optimizer.zero_grad(set_to_none=True)
            _restore_engram_ema_buffers(raw_train_model, _ema_snap)
            random.setstate(py_rng)
            torch.set_rng_state(torch_rng)
            if cuda_rng is not None:
                torch.cuda.set_rng_state_all(cuda_rng)

    t_log = time.perf_counter()
    tokens_since_log = 0
    flops_since_log = 0.0
    saved_stable_end = (decay_start <= 0) or (start_step >= decay_start)
    cur_seq_len = args.seq_len
    cur_batch_size = args.batch_size
    accum_loss = torch.zeros((), dtype=torch.float32, device=device)
    accum_final_loss = torch.zeros((), dtype=torch.float32, device=device)
    inv_grad_accum = 1.0 / float(args.grad_accum)
    skipped_steps = 0
    host_scaler_skips = 0
    skipped_steps_t = torch.zeros((), dtype=torch.float32, device=device)
    _zero_f32 = torch.zeros((), dtype=torch.float32, device=device)

    # P1-D: step wrapper that forwards the device-side non-finite flag to
    # optimizers whose step() accepts found_inf (MuonAdamW). The flag stays a
    # device tensor end to end -- no host readback, no sync. Other optimizers
    # (plain AdamW) keep the plain call; their non-finite protection is the
    # P0-6 grad zeroing above plus GradScaler's own skip when AMP is on.
    _step_takes_found_inf = "found_inf" in inspect.signature(optimizer.step).parameters
    step_nonfinite: Optional[torch.Tensor] = None

    def _optimizer_step() -> None:
        if _step_takes_found_inf:
            optimizer.step(found_inf=step_nonfinite)
        else:
            optimizer.step()

    fp8_meta = {
        "fp8": {
            "enabled": bool(args.fp8),
            "backend": fp8_backend,
            "recipe": fp8_effective_recipe,
            "fp8_ce": fp8_ce_enabled,
        },
        # Persisted so lease resumes inherit the exact loop schedule (absolute
        # switch step included) even when --max-tokens changes between leases.
        "loop_curriculum": lc_spec,
        "wsd_decay_start": decay_start if (args.lr_schedule == "wsd" and decay_steps > 0) else None,
    }

    prev_step_num_loops = loop_curriculum_num_loops(lc_spec, start_step)

    # Optional FP32 EMA shadow (--ema-decay > 0). Zero overhead when disabled: no
    # shadow tensors are allocated and the loop only pays `is not None` checks.
    ema: Optional[EmaShadow] = None
    if float(getattr(args, "ema_decay", 0.0)) > 0.0:
        ema = EmaShadow(raw_train_model, float(args.ema_decay))
        if resume_payload is not None and "ema_state_dict" in resume_payload:
            ema.load_state_dict(resume_payload["ema_state_dict"], raw_train_model)
            print(
                f"[ema] restored fp32 shadow from {resume_path} (decay={ema.decay})",
                flush=True,
            )
        else:
            print(
                f"[ema] fp32 shadow initialized from current weights (decay={ema.decay})",
                flush=True,
            )

    def _ckpt_extra_meta(step_now: Optional[int] = None) -> dict[str, Any]:
        meta = dict(fp8_meta)
        if ema is not None:
            meta["ema_state_dict"] = ema.state_dict()
            meta["ema_decay"] = ema.decay
        if var_r_entries:
            meta["var_r_rng_state"] = var_r_rng.getstate()
        if args.lr_schedule == "wsd" and decay_steps > 0 and decay_start > 0 and step_now is not None:
            meta["wsd_in_decay"] = bool(step_now > decay_start)
        return meta

    sync_ckpt = bool(getattr(args, "sync_checkpoints", False))
    no_save_best = bool(getattr(args, "no_save_best", False))
    no_save_stable_end = bool(getattr(args, "no_save_stable_end", False))
    no_save_final = bool(getattr(args, "no_save_final", False))
    save_final_weights_only = bool(getattr(args, "save_final_weights_only", False))
    final_step_link_step: Optional[int] = None
    final_step_rotate_keep: int = 0
    final_step_best_improved: bool = False

    try:
        if already_stopped_before_decay:
            stable_ckpt = out_dir / "ckpt_stable_end.pt"
            if not stable_ckpt.exists():
                save_checkpoint(
                    stable_ckpt,
                    model,
                    optimizer,
                    cfg,
                    start_step,
                    tokens_seen,
                    last_val_ppl,
                    param_counts,
                    best_val_ppl=best_val_ppl,
                    data_state=_get_data_state(),
                    scaler=scaler,
                    extra_meta=_ckpt_extra_meta(),
                )
                link_or_copy_checkpoint(stable_ckpt, out_dir / "ckpt_latest.pt")
            print(
                f"[train] --stop-before-decay already reached on resume "
                f"(start_step={start_step} >= decay_start={decay_start}); skipping training loop.",
                flush=True,
            )
        step_iter = () if already_stopped_before_decay else range(start_step + 1, total_steps + 1)
        for step in step_iter:
            if args.seq_warmup_frac > 0.0:
                next_seq, next_bs = get_curriculum_seq_batch(
                    step=step,
                    total_steps=total_steps,
                    target_seq_len=args.seq_len,
                    target_batch_size=args.batch_size,
                    seq_warmup_frac=args.seq_warmup_frac,
                    min_seq_len=args.seq_warmup_min_len,
                )
                if next_seq != cur_seq_len or next_bs != cur_batch_size:
                    cur_seq_len, cur_batch_size = next_seq, next_bs
                    prefetcher.set_shape(cur_batch_size, cur_seq_len)
                    if cg_runner is not None:
                        cg_runner.clear()
                    print(
                        f"[seq-warmup] step={step}/{total_steps} seq_len={cur_seq_len} "
                        f"batch_size={cur_batch_size} (tokens/micro={cur_batch_size * cur_seq_len:,})",
                        flush=True,
                    )

            lr_mult = get_lr_multiplier(
                args.lr_schedule,
                step - 1,
                total_steps,
                warmup_steps,
                decay_steps,
                args.min_lr_ratio,
                wsd_decay_shape=getattr(args, "wsd_decay_shape", "linear"),
            )
            for group in optimizer.param_groups:
                base = float(group.get("base_lr", args.lr))
                group["lr"] = base * lr_mult
                # B6: clip_coef is folded into the optimizer step per param group;
                # clear last step's coefficient (set again below when clipping).
                group["clip_coef"] = None

            # Progressive loop curriculum: resolve this step's loop count from the
            # persisted spec (pure function of the 1-based step, so resumes are
            # exact). None means "use cfg.default_num_loops".
            step_num_loops = loop_curriculum_num_loops(lc_spec, step)
            cur_num_loops = (
                int(step_num_loops) if step_num_loops is not None else int(cfg.default_num_loops)
            )
            if lc_spec is not None and step_num_loops != prev_step_num_loops:
                print(
                    f"[loop-curriculum] step {step}/{total_steps}: r "
                    f"{prev_step_num_loops} -> {step_num_loops}",
                    flush=True,
                )
                # R switch invalidates every captured graph (the loop count is
                # baked into the captured forward): drop them instead of replaying
                # stale-R graphs or leaking one graph per curriculum phase.
                if cg_runner is not None:
                    cg_runner.clear()
            prev_step_num_loops = step_num_loops

            # P0-9: keep persistent .grad buffers whenever any CUDA-graph mode is
            # active (static runner OR Inductor reduce-overhead/max-autotune CG)
            # together with grad accumulation: set_to_none=True frees the buffers
            # a captured graph still references across micro-steps, which can
            # corrupt accumulated grads.
            keep_grads = cg_runner is not None or (
                use_inductor_cudagraphs and args.grad_accum > 1
            )
            if cg_runner is not None:
                cg_runner.ensure_static_grads()
            optimizer.zero_grad(set_to_none=not keep_grads)
            accum_loss.zero_()
            accum_final_loss.zero_()

            step_is_r1_anchor = False
            if var_r_entries:
                step_num_loops = None
                u_draw = var_r_rng.random()
                cum_p = 0.0
                for rv, pv, ia in var_r_entries:
                    cum_p += pv
                    if u_draw <= cum_p:
                        step_num_loops = rv
                        step_is_r1_anchor = ia
                        break
                if step_num_loops is None:
                    step_num_loops, _, step_is_r1_anchor = var_r_entries[-1]

            eff_loops = (
                int(step_num_loops)
                if step_num_loops is not None
                else int(cur_num_loops)
            )
            eff_ds = "final_only" if (step_is_r1_anchor or eff_loops == 1) else args.deep_supervision

            for micro_idx in range(args.grad_accum):
                x, y = prefetcher.next_batch()

                if cfg.is_looped:
                    global_micro = (step - 1) * args.grad_accum + micro_idx
                    r_min_sup = max(0, int(getattr(cfg, "r_min_sup", 0)))
                    n_aux_choices = eff_loops - 1 - r_min_sup
                    if eff_ds == "stochastic" and n_aux_choices > 0:
                        if global_micro % 4 == 0:
                            aux_idx = r_min_sup + ((global_micro // 4) % n_aux_choices)
                            aux_exit = _aux_exit_tensors[aux_idx] if cg_runner is None else aux_idx
                        else:
                            aux_exit = -1
                    else:
                        aux_exit = -1
                else:
                    aux_exit = -1

                if cg_runner is not None:
                    loss_det, final_det = cg_runner.run_micro_step(
                        x,
                        y,
                        aux_exit=int(aux_exit),
                        loss_scale_val=inv_grad_accum,
                        num_loops=step_num_loops,
                    )
                    accum_loss.add_(loss_det, alpha=inv_grad_accum)
                    accum_final_loss.add_(final_det, alpha=inv_grad_accum)
                    continue

                if use_inductor_cudagraphs:
                    torch.compiler.cudagraph_mark_step_begin()

                with autocast_ctx():
                    if cfg.is_looped:
                        if _fwd_takes_detach_loop_gates:
                            out = model(
                                x,
                                targets=y,
                                num_loops=step_num_loops,
                                deep_supervision=eff_ds,
                                aux_exit=aux_exit,
                                detach_loop_gates=step_is_r1_anchor,
                            )
                        else:
                            out = model(
                                x,
                                targets=y,
                                num_loops=step_num_loops,
                                deep_supervision=eff_ds,
                                aux_exit=aux_exit,
                            )
                    else:
                        out = model(x, targets=y)
                    loss = out.loss * inv_grad_accum

                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                else:
                    loss.backward()

                accum_loss.add_(out.loss.detach().float(), alpha=inv_grad_accum)
                final_t = out.final_loss if out.final_loss is not None else out.loss
                accum_final_loss.add_(final_t.detach().float(), alpha=inv_grad_accum)

            is_stable_end_step = (
                args.lr_schedule == "wsd"
                and decay_steps > 0
                and decay_start > 0
                and not saved_stable_end
                and step == decay_start
            )
            will_stop_before_decay = is_stable_end_step and bool(
                getattr(args, "stop_before_decay", False)
            )
            step_skipped = False
            is_log_step = (
                (args.log_every > 0 and step % args.log_every == 0)
                or step == start_step + 1
                or step == total_steps
                or will_stop_before_decay
            )

            grad_norm_t: Optional[torch.Tensor] = None
            engram_grad_norm_t: Optional[torch.Tensor] = None
            # P1-D: device-side flag, True when ANY clip group's grad norm is
            # non-finite. Both groups are cross-masked (a NaN in the engram grads
            # must not let the backbone step on stale momentum, and vice versa)
            # and the flag is passed to MuonAdamW.step(found_inf=...) so the
            # optimizer step is an exact no-op: stale momentum + weight decay
            # cannot drift weights on a skipped step. Stays on device: zero
            # host syncs on non-log steps. Reset every iteration.
            step_nonfinite = None
            # When the optimizer honors found_inf AND GradScaler is off, MuonAdamW.step
            # gates the whole step device-side (momentum, weight decay, orthogonalized
            # update), so the per-grad masked_fill_ NaN cleaning below is redundant:
            # the optimizer becomes the single cleaning point (~184 masked_fill_ calls
            # per step eliminated). Legacy optimizers and the GradScaler path keep it.
            device_side_skip = _step_takes_found_inf and not scaler.is_enabled()
            if args.grad_clip > 0:
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                # Pass 2B: single combined foreach norm over backbone+engram grads
                # (one _foreach_norm call instead of two clip_grad_norm_ calls), then
                # device-side clip coefficient application. Zero host syncs.
                clip_groups = [
                    g for g in (backbone_clip_params, engram_clip_params) if g
                ]
                if clip_groups:
                    norms = combined_grad_norms(clip_groups, device)
                    # P1-D: cross-mask -- one shared finite flag for ALL groups.
                    finite = torch.isfinite(torch.stack([n.float() for n in norms])).all()
                    step_nonfinite = ~finite
                    for params, total_norm in zip(clip_groups, norms):
                        # P0-6 fix: non-finite total_norm (NaN/Inf grads) must produce
                        # a ZERO update, never bake NaN into weights. Two parts:
                        # (1) clamp(nan, max=1.0) is nan, so replace the coef with 0
                        #     via where(isfinite(norm), coef, 0) -- device-side.
                        # (2) NaN*0=NaN and inf*0=NaN in IEEE-754, so multiplying
                        #     grads by a zero coef does NOT clean them. We therefore
                        #     also masked_fill_ the grads with the broadcast device-side
                        #     finite flag, which overwrites NaN/Inf with 0.0 (a true
                        #     selection, not a multiplication). Both stay on device:
                        #     zero host syncs. P1-D: `finite` is the CROSS-GROUP flag
                        #     (all groups masked when any group is non-finite).
                        clip_coef = args.grad_clip / (total_norm + 1e-6)
                        clip_coef_clamped = torch.clamp(clip_coef, max=1.0)
                        clip_coef_clamped = torch.where(
                            finite,
                            clip_coef_clamped,
                            torch.zeros_like(clip_coef_clamped),
                        )
                        # B6: fold clip_coef into the optimizer step via the per-group
                        # "clip_coef" key (MuonAdamW / row-sparse kernels scale grads
                        # in-register) instead of a separate _foreach_mul_ pass over
                        # every grad (~1.25 GB/step HBM traffic, mostly the Engram
                        # table grad read+write).
                        for p in params:
                            gi = _param_group_idx.get(id(p))
                            if gi is not None:
                                optimizer.param_groups[gi]["clip_coef"] = clip_coef_clamped
                        dense_grads = [
                            p.grad
                            for p in params
                            if p.grad is not None and not p.grad.is_sparse
                        ]
                        if not device_side_skip:
                            # Clean residual non-finite values (NaN*0=NaN case).
                            # masked_fill_ with a 0-d broadcast mask is in-place and
                            # a no-op when the group norm is finite. Skipped when the
                            # optimizer gates the step device-side via found_inf.
                            not_finite = ~finite
                            for g in dense_grads:
                                g.masked_fill_(not_finite, 0.0)
                        for p in params:
                            if p.grad is not None and p.grad.is_sparse:
                                p.grad = p.grad.coalesce()
                                if not device_side_skip:
                                    p.grad.values().masked_fill_(~finite, 0.0)
                    if backbone_clip_params:
                        grad_norm_t = norms[0]
                    if engram_clip_params:
                        engram_grad_norm_t = norms[-1] if backbone_clip_params else norms[0]
            elif not scaler.is_enabled():
                # --grad-clip 0 path. P0-6 fix: non-log steps previously skipped the
                # norm computation entirely, so a NaN/Inf grad flowed straight into
                # optimizer.step() and corrupted weights for up to log_every steps.
                # Now we ALWAYS compute the combined norm (device-side, zero host
                # syncs) and zero out non-finite grads via masked_fill_ with the
                # broadcast device-side finite flag before the optimizer step.
                # The host only reads the norm on log steps (for logging + the
                # skip-step warning), same as before.
                norm_groups = [
                    g for g in (backbone_clip_params, engram_clip_params) if g
                ]
                if norm_groups:
                    norms = combined_grad_norms(norm_groups, device)
                    # P1-D: cross-mask -- one shared finite flag for ALL groups.
                    finite = torch.isfinite(torch.stack([n.float() for n in norms])).all()
                    step_nonfinite = ~finite
                    for params, total_norm in zip(norm_groups, norms):
                        not_finite = ~finite
                        dense_grads = [
                            p.grad
                            for p in params
                            if p.grad is not None and not p.grad.is_sparse
                        ]
                        # Zero any group whose grad norm is non-finite so NaN/Inf
                        # never reaches optimizer.step(). masked_fill_ overwrites
                        # (unlike mul by 0 which leaves NaN*0=NaN). No-op when finite.
                        # Skipped entirely when the optimizer gates the step
                        # device-side via found_inf (single cleaning point).
                        if not device_side_skip:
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

            if not scaler.is_enabled() and step_nonfinite is not None:
                skipped_steps_t.add_(
                    step_nonfinite.detach().reshape(()).to(dtype=torch.float32)
                )

            cached_log_losses: Optional[tuple[float, float]] = None
            cached_grad_norm: Optional[float] = None
            cached_engram_grad_norm: Optional[float] = None
            # P1-D: hand the device-side finite flag straight to the optimizer
            # step (MuonAdamW.step(found_inf=...)) so a non-finite step is an
            # exact no-op -- no stale-momentum / weight-decay drift -- with ZERO
            # host syncs: the flag stays a device tensor end to end.
            scaler_scale_decreased = False
            stepped = False
            if scaler.is_enabled():
                scale_before = float(scaler.get_scale())
                scaler.step(optimizer)
                scaler.update()
                scaler_scale_decreased = float(scaler.get_scale()) < scale_before
                if scaler_scale_decreased:
                    host_scaler_skips += 1
                    skipped_steps = host_scaler_skips
                    step_skipped = True
            else:
                # found_inf-aware optimizers skip non-finite steps device-side, so the
                # optimizer step is enqueued BEFORE the log-step host readout: the D2H
                # sync then overlaps the optimizer kernels instead of stalling the CPU
                # ahead of them. Legacy optimizers without found_inf keep the old
                # read-then-maybe-skip order (their only non-finite protection).
                log_readout_pending = is_log_step and (
                    grad_norm_t is not None or engram_grad_norm_t is not None
                )
                if _step_takes_found_inf or not log_readout_pending:
                    # Non-log step (or found_inf-capable log step): step directly with
                    # zero host syncs. build_optimizer() returns a found_inf-aware
                    # optimizer for both Muon and AdamW, so a non-finite step is an
                    # exact no-op on params and optimizer state without host readback.
                    _optimizer_step()
                    stepped = True
                if log_readout_pending:
                    # Log step: fuse grad_norm finiteness check, loss, and device-side
                    # skipped_steps_t readout into a single device-to-host sync.
                    has_gn = grad_norm_t is not None
                    has_egn = engram_grad_norm_t is not None
                    l_v, f_v, gn_v, egn_v, skip_v = torch.stack(
                        (
                            accum_loss,
                            accum_final_loss,
                            grad_norm_t.detach().float() if has_gn else _zero_f32,
                            engram_grad_norm_t.detach().float() if has_egn else _zero_f32,
                            skipped_steps_t,
                        )
                    ).tolist()
                    cached_log_losses = (float(l_v), float(f_v))
                    if has_gn:
                        cached_grad_norm = float(gn_v)
                    if has_egn:
                        cached_engram_grad_norm = float(egn_v)
                    skipped_steps = host_scaler_skips + int(round(float(skip_v)))
                    is_finite_grad = (
                        (not has_gn or math.isfinite(cached_grad_norm))
                        and (not has_egn or math.isfinite(cached_engram_grad_norm))
                    )
                    if not is_finite_grad:
                        step_skipped = True
                        print(
                            f"[train] warning: non-finite grad_norm at step {step}; "
                            f"skipping optimizer step (skipped_steps={skipped_steps})",
                            flush=True,
                        )
                    elif not stepped:
                        _optimizer_step()
                        stepped = True

            # P2-21 (r2): a GradScaler-skipped step (or a host-observed non-finite
            # skip) never reaches MuonAdamW.step(), which is where clip_coef is
            # normally popped -- so scrub it here unconditionally. Otherwise the
            # stale coefficient would be serialized into the next checkpoint and
            # replayed on resume.
            for group in optimizer.param_groups:
                group.pop("clip_coef", None)

            # Quad-RBF guardrail: project the raw quad_c_det parameter back into
            # the gradient-live open interval after every non-skipped optimizer
            # step (device-side, no host sync). Pass step_nonfinite so device-side
            # skipped steps leave raw quad_c_det untouched.
            if not step_skipped and getattr(raw_train_model, "quad_c_det", None) is not None:
                if step_nonfinite is not None:
                    raw_train_model.project_quad_c_det_(skip=step_nonfinite)
                else:
                    raw_train_model.project_quad_c_det_()

            # v5 P0: Output Embedding Centering (arXiv:2601.02031) after every
            # non-skipped optimizer step (runs in both BF16/FP8 and GradScaler paths,
            # before FP8 weight refresh and EMA shadow update). Pass skip=step_nonfinite
            # so device-side skipped steps leave tok_emb.weight untouched.
            if not step_skipped and not scaler_scale_decreased and bool(getattr(cfg, "use_oec", False)):
                if hasattr(raw_train_model, "center_output_embeddings_"):
                    if _oec_takes_skip:
                        raw_train_model.center_output_embeddings_(skip=step_nonfinite)
                    else:
                        raw_train_model.center_output_embeddings_()

            # P0-2: refresh cached FP8/MXFP8 weights after every non-skipped
            # optimizer step. Placed AFTER the quad_c_det projection and OEC so the
            # caches never go stale w.r.t. any post-step weight mutation.
            # When found_inf=1 on a log step, MuonAdamW.step already executed
            # in-place no-op ops that bump weight._version; refresh via the elif
            # so step t+1 never crashes with a stale FP8 cache.
            if args.fp8 and not step_skipped and not scaler_scale_decreased:
                refresh_fp8_weights(model)
            elif args.fp8 and stepped and not scaler_scale_decreased:
                refresh_fp8_weights(model)

            # FP32 EMA shadow update, AFTER the quad_c_det projection so the
            # shadow averages the projected values.
            if ema is not None and not step_skipped and not scaler_scale_decreased:
                ema._step_nonfinite = step_nonfinite
                ema.update(raw_train_model)
                ema._step_nonfinite = None

            tokens_seen += tokens_per_step
            tokens_since_log += tokens_per_step
            try:
                flops_since_log += (
                    _estimate_looped_flops_per_token(
                        cfg,
                        cur_seq_len,
                        eff_ds,
                        ckpt_mode=ckpt_mode,
                        num_loops=eff_loops,
                        ckpt_trigger_r=ckpt_trigger_r,
                        ckpt_from_loop=ckpt_from_loop,
                    )
                    * float(tokens_per_step)
                )
            except Exception:
                pass

            if is_log_step:
                if cached_log_losses is not None:
                    loss_val, final_loss_val = cached_log_losses
                else:
                    has_gn = grad_norm_t is not None
                    has_egn = engram_grad_norm_t is not None
                    l_v, f_v, gn_v, egn_v, skip_v = torch.stack(
                        (
                            accum_loss,
                            accum_final_loss,
                            grad_norm_t.detach().float() if has_gn else _zero_f32,
                            engram_grad_norm_t.detach().float() if has_egn else _zero_f32,
                            skipped_steps_t,
                        )
                    ).tolist()
                    loss_val, final_loss_val = float(l_v), float(f_v)
                    if has_gn and cached_grad_norm is None:
                        cached_grad_norm = float(gn_v)
                    if has_egn and cached_engram_grad_norm is None:
                        cached_engram_grad_norm = float(egn_v)
                    skipped_steps = host_scaler_skips + int(round(float(skip_v)))
                dt = max(1e-6, time.perf_counter() - t_log)
                tok_s = tokens_since_log / dt
                cur_lr = optimizer.param_groups[0]["lr"]
                record = {
                    "step": step,
                    "tokens_seen": tokens_seen,
                    "loss": round(float(loss_val), 4),
                    "final_loss": round(float(final_loss_val), 4),
                    "lr": cur_lr,
                    "tok_s": round(tok_s, 1),
                    "skipped_steps": skipped_steps,
                }
                # B8 / P1: FLOPs/MFU logging in metrics.jsonl using the actual per-step
                # eff_loops and eff_ds accumulated over the window (exact under var-R).
                try:
                    if flops_since_log > 0.0:
                        achieved_tflops = flops_since_log / dt / 1e12
                        record["tflops"] = round(achieved_tflops, 2)
                        if float(getattr(args, "mfu_peak_tflops", 0.0)) > 0:
                            record["mfu_pct"] = round(
                                100.0 * achieved_tflops / float(args.mfu_peak_tflops), 2
                            )
                except Exception:
                    pass
                if cached_grad_norm is not None:
                    record["grad_norm"] = round(cached_grad_norm, 4)
                if cached_engram_grad_norm is not None:
                    record["engram_grad_norm"] = round(cached_engram_grad_norm, 4)
                if step_skipped:
                    record["step_skipped"] = True
                if lc_spec is not None or var_r_entries:
                    record["num_loops"] = int(eff_loops)
                gn_str = ""
                if cached_grad_norm is not None:
                    gn_str += f" | gn {cached_grad_norm:.3f}"
                if cached_engram_grad_norm is not None:
                    gn_str += f" | eng_gn {cached_engram_grad_norm:.3f}"
                r_str = f" | r {eff_loops}" if (lc_spec is not None or var_r_entries) else ""
                print(
                    f"step {step:6d}/{total_steps} | tok {tokens_seen:11,d} | "
                    f"loss {loss_val:.4f} (final {final_loss_val:.4f}) | "
                    f"lr {cur_lr:.2e}{gn_str}{r_str} | {tok_s:,.0f} tok/s",
                    flush=True,
                )
                with metrics_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(record) + "\n")
                t_log = time.perf_counter()
                tokens_since_log = 0
                flops_since_log = 0.0

            best_improved = False
            eval_ran_this_step = (
                (args.eval_every > 0 and step % args.eval_every == 0)
                or step == total_steps
                or will_stop_before_decay
            )
            if eval_ran_this_step:
                # P0-4: always evaluate val_loss at fixed eval_num_loops, never a random var-R draw.
                eval_num_loops = cur_num_loops if lc_spec is not None else cfg.default_num_loops
                val_loss, val_ppl = evaluate_val(
                    model, val_batches, device, autocast_ctx, num_loops=eval_num_loops
                )
                last_val_ppl = val_ppl
                print(
                    f"[eval] step {step:6d} | tok {tokens_seen:11,d} | "
                    f"val_loss {val_loss:.4f} | val_ppl {val_ppl:.2f}",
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
                    # Optional EMA-weight eval (--ema-eval): swap the fp32 shadow in,
                    # evaluate, restore raw weights. No effect when --ema-decay 0.0.
                    with ema.applied(raw_train_model):
                        ema_val_loss, ema_val_ppl = evaluate_val(
                            model, val_batches, device, autocast_ctx, num_loops=eval_num_loops
                        )
                    print(
                        f"[eval-ema] step {step:6d} | tok {tokens_seen:11,d} | "
                        f"val_loss_ema {ema_val_loss:.4f} | val_ppl_ema {ema_val_ppl:.2f}",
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

            # Save WSD stable-end checkpoint right before decay begins (AFTER evaluate_val
            # so last_val_ppl and best_val_ppl stored in ckpt_stable_end.pt are fresh).
            stopped_before_decay = False
            saved_stable_end_this_step = False
            if is_stable_end_step:
                saved_stable_end = True
                stop_now = will_stop_before_decay
                save_before_decay_now = bool(getattr(args, "save_before_decay", False))
                if not no_save_stable_end or stop_now or save_before_decay_now:
                    stable_ckpt = out_dir / "ckpt_stable_end.pt"
                    stable_hardlinks: list[Path] = []
                    if stop_now:
                        stable_hardlinks.append(out_dir / "ckpt_latest.pt")
                        if best_improved and not no_save_best:
                            stable_hardlinks.append(out_dir / "ckpt_best.pt")
                    _save_checkpoint_dispatch(
                        stable_ckpt,
                        model,
                        optimizer,
                        cfg,
                        step,
                        tokens_seen,
                        last_val_ppl,
                        param_counts,
                        best_val_ppl=best_val_ppl,
                        data_state=_get_data_state(),
                        scaler=scaler,
                        extra_meta=_ckpt_extra_meta(step_now=step),
                        hardlink_to=stable_hardlinks or None,
                        backup_dir=args.backup_dir,
                        backup_url=args.backup_url,
                        sync=(sync_ckpt or stop_now or save_before_decay_now),
                    )
                    saved_stable_end_this_step = True
                if stop_now:
                    print(
                        f"[train] --stop-before-decay reached at step {step}/{total_steps} "
                        f"(tok={tokens_seen:,}); saved ckpt_stable_end.pt and stopping before WSD decay.",
                        flush=True,
                    )
                    stopped_before_decay = True
                elif save_before_decay_now:
                    print(
                        f"[train] --save-before-decay: saved pre-decay checkpoint ckpt_stable_end.pt "
                        f"at step {step}/{total_steps} (tok={tokens_seen:,}).",
                        flush=True,
                    )

            should_save_step = args.save_every > 0 and step % args.save_every == 0
            in_wsd_decay = (
                args.lr_schedule == "wsd"
                and decay_steps > 0
                and step >= decay_start
            )
            do_rotate = not (getattr(args, "keep_decay_ckpts", False) and in_wsd_decay)
            suppress_final_in_loop_save = (
                step == total_steps
                and not no_save_final
                and not save_final_weights_only
                and not will_stop_before_decay
            )
            if suppress_final_in_loop_save:
                if should_save_step:
                    final_step_link_step = step
                    final_step_rotate_keep = args.keep_last_ckpts if do_rotate else 0
                if best_improved and not no_save_best:
                    final_step_best_improved = True
            elif stopped_before_decay:
                if should_save_step and saved_stable_end_this_step:
                    link_or_copy_checkpoint(
                        out_dir / "ckpt_stable_end.pt", out_dir / f"ckpt_step_{step}.pt"
                    )
                    if do_rotate and args.keep_last_ckpts > 0:
                        rotate_step_checkpoints(out_dir, args.keep_last_ckpts)
            elif should_save_step:
                step_ckpt = out_dir / f"ckpt_step_{step}.pt"
                latest_ckpt = out_dir / "ckpt_latest.pt"
                hardlinks = [latest_ckpt]
                if best_improved and not no_save_best:
                    hardlinks.append(out_dir / "ckpt_best.pt")
                _save_checkpoint_dispatch(
                    step_ckpt,
                    model,
                    optimizer,
                    cfg,
                    step,
                    tokens_seen,
                    last_val_ppl,
                    param_counts,
                    best_val_ppl=best_val_ppl,
                    data_state=_get_data_state(),
                    scaler=scaler,
                    extra_meta=_ckpt_extra_meta(step_now=step),
                    hardlink_to=hardlinks,
                    rotate_keep=args.keep_last_ckpts if do_rotate else 0,
                    rotate_dir=out_dir,
                    backup_dir=args.backup_dir,
                    backup_url=args.backup_url,
                    sync=sync_ckpt,
                )
            elif best_improved and not no_save_best:
                best_ckpt = out_dir / "ckpt_best.pt"
                _save_checkpoint_dispatch(
                    best_ckpt,
                    model,
                    optimizer,
                    cfg,
                    step,
                    tokens_seen,
                    last_val_ppl,
                    param_counts,
                    best_val_ppl=best_val_ppl,
                    data_state=_get_data_state(),
                    scaler=scaler,
                    extra_meta=_ckpt_extra_meta(step_now=step),
                    backup_dir=args.backup_dir,
                    backup_url=args.backup_url,
                    sync=sync_ckpt,
                )

            # Eval and checkpoint saves stall the pipeline for seconds; leaving them
            # inside the next log interval's dt would under-report tok/s (and keeping
            # the pre-eval token count with a post-eval timer would over-report it), so
            # restart the throughput window after any eval/ckpt this step.
            if eval_ran_this_step or should_save_step or best_improved or saved_stable_end_this_step:
                t_log = time.perf_counter()
                tokens_since_log = 0
                flops_since_log = 0.0

            if stopped_before_decay:
                break

        stable_ckpt_path = out_dir / "ckpt_stable_end.pt"
        final_ckpt: Optional[Path]
        if (
            getattr(args, "stop_before_decay", False)
            and (saved_stable_end or already_stopped_before_decay)
            and stable_ckpt_path.exists()
        ):
            final_ckpt = stable_ckpt_path
            actual_steps = max(start_step, decay_start) if already_stopped_before_decay else decay_start
        elif no_save_final:
            final_ckpt = None
            actual_steps = total_steps
            _ASYNC_CKPT_WRITER.wait_idle()
        else:
            final_ckpt = out_dir / "ckpt_final.pt"
            actual_steps = total_steps
            if total_steps > start_step or not final_ckpt.exists():
                _ASYNC_CKPT_WRITER.wait_idle()
                final_step_now = max(start_step, total_steps)
                save_checkpoint(
                    final_ckpt,
                    model,
                    optimizer,
                    cfg,
                    final_step_now,
                    tokens_seen,
                    last_val_ppl,
                    param_counts,
                    best_val_ppl=best_val_ppl,
                    data_state=None if save_final_weights_only else _get_data_state(),
                    scaler=None if save_final_weights_only else scaler,
                    extra_meta=_ckpt_extra_meta(step_now=final_step_now),
                    weights_only=save_final_weights_only,
                )
                if args.backup_dir or args.backup_url:
                    _ASYNC_BACKUP.submit(
                        final_ckpt, backup_dir=args.backup_dir, backup_url=args.backup_url
                    )
                if not save_final_weights_only:
                    link_or_copy_checkpoint(final_ckpt, out_dir / "ckpt_latest.pt")
                    if final_step_link_step is not None:
                        link_or_copy_checkpoint(
                            final_ckpt, out_dir / f"ckpt_step_{final_step_link_step}.pt"
                        )
                        if final_step_rotate_keep > 0:
                            rotate_step_checkpoints(out_dir, final_step_rotate_keep)
                    if final_step_best_improved and not no_save_best:
                        link_or_copy_checkpoint(final_ckpt, out_dir / "ckpt_best.pt")
    finally:
        prefetcher.close()
        # Undo the trainer-side ckpt=powlu patch (if any) so the module globals are
        # left exactly as they were for any in-process caller after train() returns.
        if _powlu_remat_restore is not None:
            _powlu_remat_restore()
        # Ensure all background checkpoint saves and backups complete before returning.
        # P2-26 (r2): nest the joins so a writer-join error can never skip draining
        # the backup worker (and vice versa).
        try:
            _ASYNC_CKPT_WRITER.join()
        finally:
            _ASYNC_BACKUP.join()

    return {
        "final_checkpoint": str(final_ckpt) if final_ckpt is not None else None,
        "tokens_seen": tokens_seen,
        "steps": actual_steps,
        "last_val_ppl": last_val_ppl,
        "param_counts": param_counts,
    }


def main() -> None:
    args = parse_args()
    train(args)


if __name__ == "__main__":
    main()
