"""Stage 3 Supervised Fine-Tuning (SFT) with Qwen 3.6 ChatML, assistant-only masking, and packing.

Features:
  - Qwen 3.6 ChatML formatting (`<|im_start|>role\ncontent<|im_end|>\n`).
  - Strict assistant-only loss masking (system, user, headers, and separators masked to -100).
  - Sequence packing into fixed-length blocks with zero wasted padding.
  - Supports local JSONL (messages / ShareGPT / prompt-response) and HF datasets (SmolTalk / Tulu-3).
  - Supports AdamW or Muon+AdamW, cosine/WSD LR schedule, --resume auto, and backup hooks.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional

import torch

from config import (
    ModelConfig,
    QWEN_EOT_TOKEN_ID,
    QWEN_IM_END_TOKEN_ID,
    QWEN_IM_START_TOKEN_ID,
    get_preset_config,
)
from model import build_model, count_parameters
from optim import build_optimizer
from tokenizer_utils import load_qwen_tokenizer
from train import (
    find_resume_checkpoint,
    get_lr_multiplier,
    save_checkpoint,
    set_seed,
)


def normalize_messages(record: dict[str, Any]) -> list[dict[str, str]]:
    """Convert common SFT schemas (OpenAI messages, ShareGPT, prompt/response) to role/content list."""
    if "messages" in record and isinstance(record["messages"], list):
        out = []
        for m in record["messages"]:
            role = str(m.get("role", "")).strip().lower()
            content = str(m.get("content", ""))
            if role:
                out.append({"role": role, "content": content})
        return out

    if "conversations" in record and isinstance(record["conversations"], list):
        role_map = {
            "system": "system",
            "human": "user",
            "user": "user",
            "gpt": "assistant",
            "assistant": "assistant",
        }
        out = []
        for m in record["conversations"]:
            raw_role = str(m.get("from", m.get("role", ""))).strip().lower()
            role = role_map.get(raw_role, raw_role)
            content = str(m.get("value", m.get("content", "")))
            if role:
                out.append({"role": role, "content": content})
        return out

    if "prompt" in record and "response" in record:
        return [
            {"role": "user", "content": str(record["prompt"])},
            {"role": "assistant", "content": str(record["response"])},
        ]
    if "instruction" in record and "output" in record:
        inp = str(record.get("input", "")).strip()
        user_text = f"{record['instruction']}\n\n{inp}" if inp else str(record["instruction"])
        return [
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": str(record["output"])},
        ]
    return []


def format_chatml_with_mask(
    messages: list[dict[str, str]],
    tokenizer,
    im_start_id: Optional[int] = None,
    im_end_id: Optional[int] = None,
) -> tuple[list[int], list[bool]]:
    """Tokenize a multi-turn conversation in Qwen ChatML with assistant-only loss mask.

    Format per turn:
      <|im_start|>{role}\n{content}<|im_end|>\n

    Returns:
      (token_ids, loss_mask) of identical length, where loss_mask[i] is True ONLY for
      tokens belonging to assistant content and the assistant turn's closing <|im_end|>.
    """
    if im_start_id is None:
        tid = tokenizer.convert_tokens_to_ids("<|im_start|>")
        im_start_id = int(tid) if isinstance(tid, int) and tid >= 0 else QWEN_IM_START_TOKEN_ID
    if im_end_id is None:
        tid = tokenizer.convert_tokens_to_ids("<|im_end|>")
        im_end_id = int(tid) if isinstance(tid, int) and tid >= 0 else QWEN_IM_END_TOKEN_ID

    newline_ids = tokenizer.encode("\n", add_special_tokens=False)

    token_ids: list[int] = []
    loss_mask: list[bool] = []

    for msg in messages:
        role = msg["role"].strip().lower()
        content = msg["content"]

        header_ids = [im_start_id] + tokenizer.encode(f"{role}\n", add_special_tokens=False)
        content_ids = tokenizer.encode(content, add_special_tokens=False)

        token_ids.extend(header_ids)
        loss_mask.extend([False] * len(header_ids))

        is_assistant = role == "assistant"
        token_ids.extend(content_ids)
        loss_mask.extend([is_assistant] * len(content_ids))

        token_ids.append(im_end_id)
        loss_mask.append(is_assistant)

        if newline_ids:
            token_ids.extend(newline_ids)
            loss_mask.extend([False] * len(newline_ids))

    return token_ids, loss_mask


def pack_sft_sequences(
    examples: Iterable[tuple[list[int], list[bool]]],
    seq_len: int,
    separator_id: int = QWEN_EOT_TOKEN_ID,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Pack variable-length (token_ids, loss_mask) conversations into (x, y) blocks.

    Each yielded (x, y) has shape (seq_len,), where:
      - x = block[:-1]
      - y = block[1:] with positions where mask[1:] is False replaced by -100.
    Separator tokens between packed conversations are always masked out (-100).
    """
    chunk_len = seq_len + 1
    buf_ids: list[int] = []
    buf_mask: list[bool] = []

    for ids, mask in examples:
        if not ids:
            continue
        if len(ids) != len(mask):
            raise ValueError(f"Mismatched lengths: ids={len(ids)} vs mask={len(mask)}")
        if buf_ids:
            buf_ids.append(separator_id)
            buf_mask.append(False)
        buf_ids.extend(ids)
        buf_mask.extend(mask)

        while len(buf_ids) >= chunk_len:
            blk_ids = buf_ids[:chunk_len]
            blk_mask = buf_mask[:chunk_len]
            del buf_ids[:chunk_len]
            del buf_mask[:chunk_len]

            x = torch.tensor(blk_ids[:-1], dtype=torch.long)
            y_raw = blk_ids[1:]
            m_raw = blk_mask[1:]
            y = torch.tensor(
                [tok if keep else -100 for tok, keep in zip(y_raw, m_raw)],
                dtype=torch.long,
            )
            # Only yield blocks that have at least one supervised assistant token
            if bool((y != -100).any().item()):
                yield x, y


def iter_sft_records(
    jsonl_path: str = "",
    hf_dataset: str = "HuggingFaceTB/smoltalk",
    hf_config: str = "all",
    hf_split: str = "train",
    seed: int = 42,
    shuffle_buffer: int = 10_000,
) -> Iterator[dict[str, Any]]:
    """Yield raw SFT dict records indefinitely (epochs repeat with reshuffling)."""
    if jsonl_path:
        p = Path(jsonl_path)
        records = [
            json.loads(line)
            for line in p.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not records:
            raise ValueError(f"No records found in {p}")
        rng = random.Random(seed)
        while True:
            idxs = list(range(len(records)))
            rng.shuffle(idxs)
            for i in idxs:
                yield records[i]
    else:
        from datasets import load_dataset

        epoch = 0
        while True:
            ds = load_dataset(
                hf_dataset,
                name=(hf_config if hf_config else None),
                split=hf_split,
                streaming=True,
            )
            ds = ds.shuffle(seed=seed + epoch, buffer_size=shuffle_buffer)
            for row in ds:
                yield dict(row)
            epoch += 1


class PackedSFTStream:
    """Batching iterator over packed Qwen ChatML SFT sequences."""

    def __init__(
        self,
        tokenizer,
        seq_len: int,
        batch_size: int,
        jsonl_path: str = "",
        hf_dataset: str = "HuggingFaceTB/smoltalk",
        hf_config: str = "all",
        hf_split: str = "train",
        seed: int = 42,
    ) -> None:
        self.seq_len = seq_len
        self.batch_size = batch_size
        sep_id = tokenizer.pad_token_id
        if sep_id is None:
            sep_id = QWEN_EOT_TOKEN_ID

        def _encoded_iter() -> Iterator[tuple[list[int], list[bool]]]:
            for rec in iter_sft_records(
                jsonl_path=jsonl_path,
                hf_dataset=hf_dataset,
                hf_config=hf_config,
                hf_split=hf_split,
                seed=seed,
            ):
                msgs = normalize_messages(rec)
                if not msgs:
                    continue
                yield format_chatml_with_mask(msgs, tokenizer)

        self._pack_iter = pack_sft_sequences(_encoded_iter(), seq_len=seq_len, separator_id=int(sep_id))

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        xs: list[torch.Tensor] = []
        ys: list[torch.Tensor] = []
        for _ in range(self.batch_size):
            x, y = next(self._pack_iter)
            xs.append(x)
            ys.append(y)
        return torch.stack(xs, dim=0), torch.stack(ys, dim=0)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 3 SFT trainer (Qwen 3.6 ChatML)")
    p.add_argument("--ckpt", type=str, default="", help="Starting checkpoint .pt (pretrain or KD)")
    p.add_argument(
        "--variant",
        type=str,
        default="looped_engram_50m",
        choices=["plain_50m", "looped_50m", "looped_engram_50m"],
    )
    p.add_argument("--out-dir", type=str, default="runs/sft")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--max-tokens", type=int, default=200_000_000)
    p.add_argument("--max-steps", type=int, default=0)

    # Data
    p.add_argument("--sft-data", type=str, default="", help="Local JSONL path (uses HF dataset if empty)")
    p.add_argument("--hf-dataset", type=str, default="HuggingFaceTB/smoltalk")
    p.add_argument("--hf-config", type=str, default="all")
    p.add_argument("--hf-split", type=str, default="train")

    # Optimization
    p.add_argument("--optimizer", type=str, default="adamw", choices=["adamw", "muon"])
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--muon-lr", type=float, default=2e-3)
    p.add_argument("--muon-momentum", type=float, default=0.95)
    p.add_argument("--lr-schedule", type=str, default="cosine", choices=["wsd", "cosine"])
    p.add_argument("--min-lr-ratio", type=float, default=0.05)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--engram-lr-mult", type=float, default=2.0)
    p.add_argument("--engram-wd", type=float, default=0.0)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--warmup-frac", type=float, default=0.05)
    p.add_argument("--decay-frac", type=float, default=0.20)
    p.add_argument("--ce-chunk-size", type=int, default=1024)

    # Runtime
    p.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--save-every", type=int, default=250)
    p.add_argument("--resume", type=str, default="")
    p.add_argument("--backup-dir", type=str, default="")
    p.add_argument("--backup-url", type=str, default="")
    p.add_argument("--small-engram-for-test", action="store_true")
    return p.parse_args(argv)


def train_sft(
    args: argparse.Namespace,
    tokenizer=None,
    model_overrides: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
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

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    resume_path = find_resume_checkpoint(out_dir, args.resume)
    resume_payload = (
        torch.load(resume_path, map_location="cpu", weights_only=False)
        if resume_path is not None
        else None
    )

    if resume_payload is not None:
        cfg = ModelConfig.from_dict(resume_payload["config"])
        cfg.ce_chunk_size = args.ce_chunk_size
        model = build_model(cfg, load_canon_from_tokenizer=False)
        model.load_state_dict(resume_payload["model_state_dict"], strict=True)
    elif args.ckpt:
        ckpt_payload = torch.load(Path(args.ckpt), map_location="cpu", weights_only=False)
        cfg = ModelConfig.from_dict(ckpt_payload["config"])
        cfg.ce_chunk_size = args.ce_chunk_size
        model = build_model(cfg, load_canon_from_tokenizer=False)
        model.load_state_dict(ckpt_payload["model_state_dict"], strict=True)
    else:
        ov: dict[str, Any] = {"ce_chunk_size": args.ce_chunk_size}
        if args.small_engram_for_test:
            ov["engram_2gram_primes"] = (1009, 1013, 1019, 1021)
            ov["engram_3gram_primes"] = (2003, 2011, 2017, 2027)
        if model_overrides:
            ov.update(model_overrides)
        cfg = get_preset_config(args.variant, **ov)
        model = build_model(cfg, load_canon_from_tokenizer=False)

    if args.grad_checkpoint:
        model.set_grad_checkpointing(True)
    model.to(device)
    param_counts = count_parameters(model)

    if tokenizer is None:
        tokenizer = load_qwen_tokenizer(cfg.tokenizer_name)

    optimizer = build_optimizer(
        model,
        optimizer_name=args.optimizer,
        lr=args.lr,
        muon_lr=args.muon_lr,
        weight_decay=args.weight_decay,
        engram_lr_mult=args.engram_lr_mult,
        engram_weight_decay=args.engram_wd,
        muon_momentum=args.muon_momentum,
        use_fused_adamw=use_cuda,
    )

    start_step = 0
    tokens_seen = 0
    if resume_payload is not None:
        optimizer.load_state_dict(resume_payload["optimizer_state_dict"])
        if scaler.is_enabled() and "scaler_state_dict" in resume_payload:
            scaler.load_state_dict(resume_payload["scaler_state_dict"])
        start_step = int(resume_payload.get("step", 0))
        tokens_seen = int(resume_payload.get("tokens_seen", 0))

    if use_cuda and not args.no_compile:
        model = torch.compile(model)

    stream = PackedSFTStream(
        tokenizer=tokenizer,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        jsonl_path=args.sft_data,
        hf_dataset=args.hf_dataset,
        hf_config=args.hf_config,
        hf_split=args.hf_split,
        seed=args.seed,
    )

    tokens_per_step = args.batch_size * args.grad_accum * args.seq_len
    total_steps = (
        args.max_steps
        if args.max_steps > 0
        else max(1, args.max_tokens // tokens_per_step)
    )
    warmup_steps = int(total_steps * args.warmup_frac)
    decay_steps = int(total_steps * args.decay_frac)
    metrics_path = out_dir / "metrics_sft.jsonl"

    print(
        f"[sft] variant={cfg.variant} steps={start_step}->{total_steps} "
        f"seq_len={args.seq_len} device={device}",
        flush=True,
    )

    model.train()
    t_log = time.perf_counter()
    tokens_since_log = 0
    loss_history: list[float] = []

    for step in range(start_step + 1, total_steps + 1):
        lr_mult = get_lr_multiplier(
            args.lr_schedule, step - 1, total_steps, warmup_steps, decay_steps, args.min_lr_ratio
        )
        for group in optimizer.param_groups:
            group["lr"] = float(group.get("base_lr", args.lr)) * lr_mult

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0

        for _ in range(args.grad_accum):
            x, y = stream.next_batch()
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
        loss_history.append(accum_loss)

        if step % args.log_every == 0 or step == start_step + 1 or step == total_steps:
            dt = max(1e-6, time.perf_counter() - t_log)
            tok_s = tokens_since_log / dt
            cur_lr = optimizer.param_groups[0]["lr"]
            rec = {
                "step": step,
                "tokens_seen": tokens_seen,
                "sft_loss": round(accum_loss, 4),
                "lr": cur_lr,
                "tok_s": round(tok_s, 1),
            }
            print(
                f"[sft] step {step:6d}/{total_steps} | tok {tokens_seen:10,d} | "
                f"loss {accum_loss:.4f} | lr {cur_lr:.2e} | {tok_s:,.0f} tok/s",
                flush=True,
            )
            with metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            t_log = time.perf_counter()
            tokens_since_log = 0

        if args.save_every > 0 and step % args.save_every == 0:
            save_checkpoint(
                out_dir / "ckpt_latest.pt",
                model,
                optimizer,
                cfg,
                step,
                tokens_seen,
                None,
                param_counts,
                scaler=scaler,
                backup_dir=args.backup_dir,
                backup_url=args.backup_url,
            )

    final_ckpt = out_dir / "ckpt_final.pt"
    save_checkpoint(
        final_ckpt,
        model,
        optimizer,
        cfg,
        total_steps,
        tokens_seen,
        None,
        param_counts,
        scaler=scaler,
        backup_dir=args.backup_dir,
        backup_url=args.backup_url,
    )
    return {
        "final_checkpoint": str(final_ckpt),
        "steps": total_steps,
        "tokens_seen": tokens_seen,
        "loss_history": loss_history,
    }


def main() -> None:
    args = parse_args()
    train_sft(args)


if __name__ == "__main__":
    main()
