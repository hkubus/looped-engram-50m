"""Fast PyTorch trainer for plain_50m, looped_50m, and looped_engram_50m.

Features:
  - bf16/fp16 mixed precision on CUDA (fp32 fallback on CPU).
  - Optional torch.compile (disable with --no-compile for safe L4/H100 compatibility).
  - Gradient checkpointing and gradient accumulation.
  - Warmup-Stable-Decay (WSD) learning rate schedule.
  - Exact token budget (--max-tokens) or --max-steps override.
  - Streaming HuggingFaceFW/fineweb-edu (sample-10BT) with deterministic seed and
    leak-free validation split, plus --synthetic mode for offline CPU smoke tests.
  - Separate optimizer param group for Engram tables and detailed param reporting.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Iterator, Optional

import torch
import torch.nn as nn

from config import ModelConfig, get_preset_config
from model import build_model, count_parameters, get_optimizer_param_groups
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
    min_lr_ratio: float = 0.1,
) -> float:
    """Warmup-Stable-Decay (WSD) LR schedule multiplier in [min_lr_ratio, 1.0]."""
    if total_steps <= 1:
        return 1.0
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    decay_start = max(warmup_steps, total_steps - decay_steps)
    if step < decay_start or decay_steps <= 0:
        return 1.0
    progress = min(1.0, float(step - decay_start) / float(max(1, decay_steps)))
    # Cosine decay from 1.0 down to min_lr_ratio
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr_ratio + (1.0 - min_lr_ratio) * cosine


class SyntheticTokenStream:
    """Deterministic offline token batch generator for CPU smoke tests."""

    def __init__(
        self,
        vocab_size: int,
        seq_len: int,
        batch_size: int,
        seed: int = 42,
    ) -> None:
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.gen = torch.Generator().manual_seed(seed)

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        # Produce length seq_len + 1 so x = [:-1], y = [1:]
        tokens = torch.randint(
            0, self.vocab_size, (self.batch_size, self.seq_len + 1), generator=self.gen
        )
        return tokens[:, :-1].contiguous(), tokens[:, 1:].contiguous()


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
        from datasets import load_dataset

        self.tokenizer = tokenizer
        self.eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
        self.seq_len = seq_len
        self.batch_size = batch_size

        ds = load_dataset(
            dataset_name,
            name=dataset_config,
            split="train",
            streaming=True,
        )
        ds = ds.shuffle(seed=seed, buffer_size=shuffle_buffer)
        self._doc_iter = iter(ds)
        self._token_buf: list[int] = []

        # Materialize a fixed, deterministic validation set from the front of the stream
        # before training begins so train and val have strictly zero document overlap.
        self.val_data: list[tuple[torch.Tensor, torch.Tensor]] = []
        for _ in range(val_batches):
            self.val_data.append(self.next_batch())

    def _fill_buffer(self, needed: int) -> None:
        while len(self._token_buf) < needed:
            doc = next(self._doc_iter)
            text = doc.get("text", "")
            if not text:
                continue
            ids = self.tokenizer.encode(text, add_special_tokens=False)
            if ids:
                self._token_buf.extend(ids)
                self._token_buf.append(self.eos_id)

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        chunk_len = self.seq_len + 1
        needed = self.batch_size * chunk_len
        self._fill_buffer(needed)
        raw = self._token_buf[:needed]
        del self._token_buf[:needed]
        t = torch.tensor(raw, dtype=torch.long).view(self.batch_size, chunk_len)
        return t[:, :-1].contiguous(), t[:, 1:].contiguous()


def unwrap_model(model: nn.Module) -> nn.Module:
    return model._orig_mod if hasattr(model, "_orig_mod") else model


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    cfg: ModelConfig,
    step: int,
    tokens_seen: int,
    val_ppl: Optional[float],
    param_counts: dict[str, int],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw_model = unwrap_model(model)
    payload = {
        "config": cfg.to_dict(),
        "model_state_dict": raw_model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "step": step,
        "tokens_seen": tokens_seen,
        "val_ppl": val_ppl,
        "param_counts": param_counts,
    }
    torch.save(payload, path)


@torch.no_grad()
def evaluate_val(
    model: nn.Module,
    val_batches: list[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    autocast_ctx,
) -> tuple[float, float]:
    """Compute validation cross-entropy loss (final exit) and perplexity."""
    model.eval()
    total_loss = 0.0
    n = 0
    for x, y in val_batches:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with autocast_ctx():
            out = model(x, targets=y)
        loss_val = float(out.final_loss.item() if out.final_loss is not None else out.loss.item())
        total_loss += loss_val
        n += 1
    model.train()
    mean_loss = total_loss / max(1, n)
    ppl = math.exp(min(mean_loss, 20.0))
    return mean_loss, ppl


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train plain_50m / looped_50m / looped_engram_50m")
    p.add_argument(
        "--variant",
        type=str,
        default="looped_engram_50m",
        choices=["plain_50m", "looped_50m", "looped_engram_50m"],
    )
    p.add_argument("--out-dir", type=str, default="runs/default")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--max-tokens", type=int, default=1_000_000_000)
    p.add_argument("--max-steps", type=int, default=0, help="Override step count if > 0")

    # Optimization & WSD schedule
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--engram-lr-mult", type=float, default=5.0)
    p.add_argument("--engram-wd", type=float, default=0.0)
    p.add_argument("--engram-dropout", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--warmup-frac", type=float, default=0.05)
    p.add_argument("--decay-frac", type=float, default=0.15)

    # Precision & performance
    p.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--no-compile", action="store_true", help="Disable torch.compile")
    p.add_argument("--grad-checkpoint", action="store_true", help="Enable gradient checkpointing")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])

    # Data & logging
    p.add_argument("--synthetic", action="store_true", help="Use offline synthetic tokens")
    p.add_argument("--dataset", type=str, default="HuggingFaceFW/fineweb-edu")
    p.add_argument("--dataset-config", type=str, default="sample-10BT")
    p.add_argument("--val-batches", type=int, default=16)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--num-loops", type=int, default=0, help="Override default_num_loops if > 0")
    p.add_argument(
        "--small-engram-for-test",
        action="store_true",
        help="Shrink Engram prime sizes for fast CPU smoke testing (never use for real runs)",
    )
    return p.parse_args(argv)


def train(args: argparse.Namespace) -> dict:
    set_seed(args.seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    use_cuda = device.type == "cuda"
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

    overrides = {"engram_dropout": args.engram_dropout}
    if args.num_loops > 0:
        overrides["default_num_loops"] = args.num_loops
    if args.small_engram_for_test:
        overrides["engram_2gram_primes"] = (1009, 1013, 1019, 1021)
        overrides["engram_3gram_primes"] = (2003, 2011, 2017, 2027)

    cfg = get_preset_config(args.variant, **overrides)
    model = build_model(cfg, load_canon_from_tokenizer=(not args.synthetic))
    if args.grad_checkpoint:
        model.set_grad_checkpointing(True)
    model.to(device)

    param_counts = count_parameters(model)
    print(
        f"[model] variant={cfg.variant} effective_layers={cfg.effective_layers} "
        f"backbone_params={param_counts['backbone_params']:,} "
        f"({param_counts['backbone_params']/1e6:.3f}M) | "
        f"engram_params={param_counts['engram_params']:,} "
        f"({param_counts['engram_params']/1e6:.3f}M) | "
        f"total_params={param_counts['total_params']:,} "
        f"({param_counts['total_params']/1e6:.3f}M)",
        flush=True,
    )

    if use_cuda and not args.no_compile:
        model = torch.compile(model)

    param_groups = get_optimizer_param_groups(
        model,
        lr=args.lr,
        weight_decay=args.weight_decay,
        engram_lr_mult=args.engram_lr_mult,
        engram_weight_decay=args.engram_wd,
    )
    optimizer = torch.optim.AdamW(
        param_groups,
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=(use_cuda and torch.cuda.is_available()),
    )

    tokens_per_step = args.batch_size * args.grad_accum * args.seq_len
    total_steps = (
        args.max_steps
        if args.max_steps > 0
        else max(1, args.max_tokens // tokens_per_step)
    )
    warmup_steps = int(total_steps * args.warmup_frac)
    decay_steps = int(total_steps * args.decay_frac)

    if args.synthetic:
        train_stream = SyntheticTokenStream(
            vocab_size=cfg.vocab_size,
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            seed=args.seed,
        )
        val_stream = SyntheticTokenStream(
            vocab_size=cfg.vocab_size,
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            seed=args.seed + 999,
        )
        val_batches = [val_stream.next_batch() for _ in range(args.val_batches)]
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

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"

    print(
        f"[train] device={device} dtype={amp_dtype} total_steps={total_steps} "
        f"tokens_per_step={tokens_per_step:,} target_tokens={total_steps * tokens_per_step:,} "
        f"warmup={warmup_steps} decay={decay_steps}",
        flush=True,
    )

    model.train()
    tokens_seen = 0
    best_val_ppl = float("inf")
    last_val_ppl: Optional[float] = None
    t_log = time.perf_counter()
    tokens_since_log = 0

    for step in range(1, total_steps + 1):
        lr_mult = wsd_lr_multiplier(
            step - 1, total_steps, warmup_steps, decay_steps, args.min_lr_ratio
        )
        for group in optimizer.param_groups:
            base = args.lr * args.engram_lr_mult if group.get("name") == "engram_tables" else args.lr
            group["lr"] = base * lr_mult

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        accum_final_loss = 0.0

        for _ in range(args.grad_accum):
            x, y = train_stream.next_batch()
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with autocast_ctx():
                out = model(x, targets=y)
                loss = out.loss / args.grad_accum

            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()

            accum_loss += float(out.loss.detach().item()) / args.grad_accum
            if out.final_loss is not None:
                accum_final_loss += float(out.final_loss.detach().item()) / args.grad_accum
            else:
                accum_final_loss += float(out.loss.detach().item()) / args.grad_accum

        if args.grad_clip > 0:
            if scaler.is_enabled():
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

        if scaler.is_enabled():
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        tokens_seen += tokens_per_step
        tokens_since_log += tokens_per_step

        if step % args.log_every == 0 or step == 1 or step == total_steps:
            dt = max(1e-6, time.perf_counter() - t_log)
            tok_s = tokens_since_log / dt
            cur_lr = optimizer.param_groups[0]["lr"]
            record = {
                "step": step,
                "tokens_seen": tokens_seen,
                "loss": round(accum_loss, 4),
                "final_loss": round(accum_final_loss, 4),
                "lr": cur_lr,
                "tok_s": round(tok_s, 1),
            }
            print(
                f"step {step:6d}/{total_steps} | tok {tokens_seen:11,d} | "
                f"loss {accum_loss:.4f} (final {accum_final_loss:.4f}) | "
                f"lr {cur_lr:.2e} | {tok_s:,.0f} tok/s",
                flush=True,
            )
            with metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
            t_log = time.perf_counter()
            tokens_since_log = 0

        if (args.eval_every > 0 and step % args.eval_every == 0) or step == total_steps:
            val_loss, val_ppl = evaluate_val(model, val_batches, device, autocast_ctx)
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
            if val_ppl < best_val_ppl:
                best_val_ppl = val_ppl
                save_checkpoint(
                    out_dir / "ckpt_best.pt",
                    model,
                    optimizer,
                    cfg,
                    step,
                    tokens_seen,
                    val_ppl,
                    param_counts,
                )

        if args.save_every > 0 and step % args.save_every == 0:
            save_checkpoint(
                out_dir / f"ckpt_step_{step}.pt",
                model,
                optimizer,
                cfg,
                step,
                tokens_seen,
                last_val_ppl,
                param_counts,
            )

    final_ckpt = out_dir / "ckpt_final.pt"
    save_checkpoint(
        final_ckpt,
        model,
        optimizer,
        cfg,
        total_steps,
        tokens_seen,
        last_val_ppl,
        param_counts,
    )
    return {
        "final_checkpoint": str(final_ckpt),
        "tokens_seen": tokens_seen,
        "steps": total_steps,
        "last_val_ppl": last_val_ppl,
        "param_counts": param_counts,
    }


def main() -> None:
    args = parse_args()
    train(args)


if __name__ == "__main__":
    main()
