"""Fast 0-shot public multiple-choice evaluator (HellaSwag, PIQA, ARC-Easy, WinoGrande).

Reports both standard `acc` (sum log-prob) and `acc_norm` (character-length normalized
log-prob, matching lm-evaluation-harness). Supports `--num-loops` override (e.g. R=2, 4, 6)
for test-time compute scaling on looped models.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F

from config import ModelConfig, get_preset_config
from model import build_model, count_parameters
from tokenizer_utils import build_canonicalization_table, load_qwen_tokenizer


@dataclass
class MCItem:
    context: str
    choices: list[str]
    label: int


def _clean_hellaswag(text: str) -> str:
    text = text.strip()
    text = text.replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    text = text.replace("  ", " ")
    return text


def load_mc_task_from_bundle(
    task: str, bundle_dir: Path, limit: Optional[int] = None
) -> list[MCItem]:
    """Load standardized MCItem records from a local JSONL eval bundle directory."""
    candidates = [f"{task}.jsonl"]
    if task == "arc_easy":
        # Prefer test split (matching HF evaluation) if present, else validation split.
        candidates = ["arc_easy_test.jsonl", "arc_easy.jsonl"]

    jsonl_path: Optional[Path] = None
    for name in candidates:
        p = bundle_dir / name
        if p.is_file():
            jsonl_path = p
            break
    if jsonl_path is None:
        raise FileNotFoundError(
            f"Task {task!r} not found in bundle_dir {bundle_dir} (tried {candidates})"
        )

    items: list[MCItem] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as err:
                raise ValueError(f"Malformed JSON in {jsonl_path}:{lineno}: {err}") from err
            choices = [str(c) for c in row.get("choices", [])]
            if not choices:
                raise ValueError(f"{jsonl_path}:{lineno}: empty 'choices' list")
            label = int(row["label"])
            if not (0 <= label < len(choices)):
                raise ValueError(
                    f"{jsonl_path}:{lineno}: label {label} out of range [0, {len(choices)})"
                )
            ctx_str = str(row["context"])
            if task == "winogrande" and "<<<OPT>>>" not in ctx_str:
                raise ValueError(f"{jsonl_path}:{lineno}: winogrande context missing '<<<OPT>>>'")
            items.append(MCItem(context=ctx_str, choices=choices, label=label))
            if limit and len(items) >= limit:
                break
    return items


def load_mc_task(
    task: str,
    limit: Optional[int] = None,
    bundle_dir: Optional[Path] = None,
) -> list[MCItem]:
    """Load a public multiple-choice benchmark from local JSONL bundle or HF Hub."""
    if bundle_dir is not None:
        return load_mc_task_from_bundle(task, bundle_dir, limit=limit)

    from datasets import load_dataset

    items: list[MCItem] = []

    if task == "hellaswag":
        ds = load_dataset("Rowan/hellaswag", split="validation")
        for row in ds:
            ctx = _clean_hellaswag(f"{row['activity_label']}: {row['ctx_a']} {row['ctx_b'].capitalize()}")
            choices = [" " + _clean_hellaswag(e) for e in row["endings"]]
            items.append(MCItem(context=ctx, choices=choices, label=int(row["label"])))
            if limit and len(items) >= limit:
                break

    elif task == "piqa":
        # Prefer parquet-backed mirror first (datasets>=3 dropped legacy scripts).
        ds = None
        last_err: Optional[Exception] = None
        for repo in ("baber/piqa", "lighteval/piqa", "ybisk/piqa"):
            try:
                ds = load_dataset(repo, split="validation")
                break
            except Exception as err:
                last_err = err
        if ds is None:
            raise RuntimeError(f"Failed to load PIQA dataset: {last_err}")
        for row in ds:
            ctx = f"Question: {row['goal']}\nAnswer:"
            choices = [" " + row["sol1"], " " + row["sol2"]]
            items.append(MCItem(context=ctx, choices=choices, label=int(row["label"])))
            if limit and len(items) >= limit:
                break

    elif task == "arc_easy":
        ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
        for row in ds:
            ctx = f"Question: {row['question']}\nAnswer:"
            labels = row["choices"]["label"]
            texts = row["choices"]["text"]
            answer_key = row["answerKey"]
            if answer_key not in labels:
                continue
            items.append(
                MCItem(
                    context=ctx,
                    choices=[" " + t for t in texts],
                    label=labels.index(answer_key),
                )
            )
            if limit and len(items) >= limit:
                break

    elif task == "winogrande":
        ds = load_dataset("allenai/winogrande", "winogrande_xl", split="validation")
        for row in ds:
            sent = row["sentence"]
            idx = sent.find("_")
            if idx == -1:
                continue
            prefix = sent[:idx]
            suffix = sent[idx + 1 :]
            # Standard WinoGrande scoring: condition on prefix + option, score suffix.
            # Represented here as two (context, completion) pairs by packing option into
            # context via sentinel, handled in score_winogrande_item below.
            items.append(
                MCItem(
                    context=f"{prefix}<<<OPT>>>{suffix}",
                    choices=[row["option1"], row["option2"]],
                    label=int(row["answer"]) - 1,
                )
            )
            if limit and len(items) >= limit:
                break
    else:
        raise ValueError(f"Unknown task {task!r}. Expected: hellaswag, piqa, arc_easy, winogrande")

    return items


@torch.no_grad()
def score_completion(
    model,
    tokenizer,
    context: str,
    completion: str,
    device: torch.device,
    max_seq_len: int,
    num_loops: Optional[int],
    autocast_ctx,
) -> tuple[float, float]:
    """Return (sum_logprob, char_normalized_logprob) for completion given context."""
    ctx_ids = tokenizer.encode(context, add_special_tokens=False)
    full_ids = tokenizer.encode(context + completion, add_special_tokens=False)

    # Fallback whenever a BPE merge crosses the context/completion boundary
    # (not only when len(full_ids) <= len(ctx_ids)), preventing off-by-one scoring.
    if full_ids[: len(ctx_ids)] != ctx_ids:
        comp_ids = tokenizer.encode(completion, add_special_tokens=False)
        full_ids = ctx_ids + comp_ids
    start_idx = len(ctx_ids)

    if len(full_ids) > max_seq_len:
        overflow = len(full_ids) - max_seq_len
        full_ids = full_ids[overflow:]
        start_idx = max(1, start_idx - overflow)

    if len(full_ids) < 2 or start_idx >= len(full_ids):
        return -1e9, -1e9

    inp = torch.tensor(full_ids[:-1], dtype=torch.long, device=device).unsqueeze(0)
    tgt = torch.tensor(full_ids[1:], dtype=torch.long, device=device)

    with autocast_ctx():
        out = model(inp, num_loops=num_loops)
        logits = out.logits[0]  # (T, V)

    # Target token at position full_ids[k] is predicted by logits[k - 1].
    lo = max(0, start_idx - 1)
    log_probs = F.log_softmax(logits[lo:].float(), dim=-1)
    target_slice = tgt[lo:]
    token_lp = log_probs.gather(-1, target_slice.unsqueeze(-1)).squeeze(-1)

    sum_lp = float(token_lp.sum().item())
    norm_lp = sum_lp / max(1, len(completion))
    return sum_lp, norm_lp


def evaluate_task(
    model,
    tokenizer,
    task: str,
    items: list[MCItem],
    device: torch.device,
    max_seq_len: int,
    num_loops: Optional[int],
    autocast_ctx,
) -> dict[str, float]:
    correct = 0
    correct_norm = 0
    total = len(items)
    t0 = time.perf_counter()

    for item in items:
        raw_scores: list[float] = []
        norm_scores: list[float] = []
        if task == "winogrande":
            prefix, suffix = item.context.split("<<<OPT>>>", 1)
            for opt in item.choices:
                ctx = prefix + opt
                s_raw, s_norm = score_completion(
                    model, tokenizer, ctx, suffix, device, max_seq_len, num_loops, autocast_ctx
                )
                raw_scores.append(s_raw)
                norm_scores.append(s_norm)
        else:
            for choice in item.choices:
                s_raw, s_norm = score_completion(
                    model, tokenizer, item.context, choice, device, max_seq_len, num_loops, autocast_ctx
                )
                raw_scores.append(s_raw)
                norm_scores.append(s_norm)

        pred = max(range(len(raw_scores)), key=lambda i: raw_scores[i])
        pred_norm = max(range(len(norm_scores)), key=lambda i: norm_scores[i])
        if pred == item.label:
            correct += 1
        if pred_norm == item.label:
            correct_norm += 1

    dt = time.perf_counter() - t0
    return {
        "task": task,
        "n": total,
        "acc": correct / max(1, total),
        "acc_norm": correct_norm / max(1, total),
        "seconds": round(dt, 2),
    }


def load_model_from_checkpoint(
    ckpt_path: Path, device: torch.device
) -> tuple[torch.nn.Module, ModelConfig]:
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ModelConfig.from_dict(payload["config"])
    model = build_model(cfg, load_canon_from_tokenizer=False)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.to(device)
    model.eval()
    return model, cfg


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="0-shot MC evaluator for 50M models")
    p.add_argument("--checkpoint", type=str, default="", help="Path to .pt checkpoint from train.py")
    p.add_argument(
        "--variant",
        type=str,
        default="looped_engram_50m",
        choices=["plain_50m", "looped_50m", "looped_engram_50m"],
        help="Used only if --checkpoint is omitted",
    )
    p.add_argument(
        "--tasks",
        type=str,
        default="hellaswag,piqa,arc_easy,winogrande",
        help="Comma-separated list of tasks",
    )
    p.add_argument(
        "--bundle-dir",
        type=str,
        default="",
        help="Optional local directory with pre-packed <task>.jsonl eval files",
    )
    p.add_argument("--limit", type=int, default=0, help="Max examples per task (0 = full split)")
    p.add_argument(
        "--num-loops",
        type=int,
        default=0,
        help="Override inference num_loops (e.g. 2, 4, 6; 0 = model default)",
    )
    p.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--out-json", type=str, default="", help="Optional path to write JSON results")
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> dict:
    args = parse_args(argv)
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

    if args.checkpoint:
        model, cfg = load_model_from_checkpoint(Path(args.checkpoint), device)
        tokenizer = load_qwen_tokenizer(cfg.tokenizer_name)
    else:
        cfg = get_preset_config(args.variant)
        tokenizer = load_qwen_tokenizer(cfg.tokenizer_name)
        canon_table = None
        if cfg.use_engram:
            canon_table, _ = build_canonicalization_table(
                vocab_size=cfg.vocab_size,
                tokenizer_name=cfg.tokenizer_name,
                tokenizer=tokenizer,
            )
        model = build_model(cfg, canon_table=canon_table, load_canon_from_tokenizer=False)
        model.to(device).eval()
    num_loops = args.num_loops if args.num_loops > 0 else None
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    limit = args.limit if args.limit > 0 else None

    param_counts = count_parameters(model)
    print(
        f"[eval_mc] variant={cfg.variant} num_loops={num_loops or cfg.default_num_loops} "
        f"backbone={param_counts['backbone_params']/1e6:.2f}M "
        f"engram={param_counts['engram_params']/1e6:.2f}M device={device}",
        flush=True,
    )

    results: list[dict[str, float]] = []
    bundle_dir = Path(args.bundle_dir) if args.bundle_dir else None
    for task in tasks:
        items = load_mc_task(task, limit=limit, bundle_dir=bundle_dir)
        res = evaluate_task(
            model,
            tokenizer,
            task,
            items,
            device,
            cfg.max_seq_len,
            num_loops,
            autocast_ctx,
        )
        results.append(res)
        print(
            f"  {task:12s} | n={res['n']:4d} | acc={res['acc']*100:5.2f}% | "
            f"acc_norm={res['acc_norm']*100:5.2f}% | {res['seconds']:.1f}s",
            flush=True,
        )

    mean_acc = sum(r["acc"] for r in results) / max(1, len(results))
    mean_acc_norm = sum(r["acc_norm"] for r in results) / max(1, len(results))
    print(
        f"  {'MEAN':12s} | acc={mean_acc*100:5.2f}% | acc_norm={mean_acc_norm*100:5.2f}%",
        flush=True,
    )

    summary = {
        "variant": cfg.variant,
        "checkpoint": args.checkpoint or None,
        "num_loops": num_loops or (cfg.default_num_loops if cfg.is_looped else 1),
        "param_counts": param_counts,
        "tasks": results,
        "mean_acc": mean_acc,
        "mean_acc_norm": mean_acc_norm,
    }
    if args.out_json:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    main()
