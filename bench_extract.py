#!/usr/bin/env python3
"""60-second GPU benchmark harness for offline Qwen4 top-K logit extraction.

Compares:
  - models: nvidia/Qwen4-35B-A3B-NVFP4 vs Qwen/Qwen4-35B-A3B-FP8
  - stride=1 (default) or stride=1,2
  - optional quick batch-size and lm_head chunk-size sweeps

Prints tok/s, peak VRAM, zstd GB/1B, and projected ETA for 200M / 1B tokens before
launching a full multi-hour extraction run.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

from extract_teacher_logits import (
    DEFAULT_FP8_MODEL,
    DEFAULT_NVFP4_MODEL,
    DEFAULT_TOKENIZER_WORKAROUND,
    VLLMInProcessHookExtractor,
    VLLMPromptLogprobsExtractor,
)
from logit_shards import DEFAULT_TOP_K, DEFAULT_VOCAB_SIZE, _zstd_compress_bytes, serialize_logit_shard


@dataclass
class BenchResult:
    model: str
    backend: str
    seq_len: int
    stride: int
    batch_size: int
    top_k: int
    tokens_measured: int
    elapsed_s: float
    tok_s: float
    peak_vram_gib: float
    bytes_per_tok_zstd: float
    eta_200m_min: float
    eta_500m_min: float
    eta_1b_min: float
    eta_2b_min: float
    gb_per_1b_tok: float
    lm_head_chunk_size: int = 0


def format_eta(minutes: float) -> str:
    if minutes < 60.0:
        return f"{minutes:5.1f}m"
    return f"{minutes / 60.0:5.2f}h"


def make_synthetic_zipf_batch(
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    seed: int = 42,
) -> np.ndarray:
    """Generate realistic Zipf-distributed token IDs so zstd estimates match real text."""
    rng = np.random.default_rng(seed)
    z = rng.zipf(1.35, size=(batch_size, seq_len + 1)) - 1
    return np.clip(z, 0, vocab_size - 1).astype(np.int32)


def benchmark_single_config(
    extractor: Any,
    *,
    model_name: str,
    backend: str,
    seq_len: int,
    stride: int,
    batch_size: int,
    top_k: int,
    vocab_size: int,
    duration_s: float,
    warmup_batches: int = 1,
    zstd_level: int = 1,
    zstd_threads: int = 4,
    force_include_gold: bool = True,
    store_logz: bool = False,
    lm_head_chunk_size: int = 0,
    seed: int = 42,
) -> BenchResult:
    seqs = make_synthetic_zipf_batch(batch_size, seq_len, vocab_size, seed=seed)
    batch_in = seqs[:, :-1]
    batch_tgt = seqs[:, 1:]

    if lm_head_chunk_size > 0 and hasattr(extractor, "lm_head_chunk_size"):
        extractor.lm_head_chunk_size = int(lm_head_chunk_size)
    eff_chunk = int(getattr(extractor, "lm_head_chunk_size", lm_head_chunk_size) or 0)

    import inspect
    try:
        eb_params = set(inspect.signature(extractor.extract_batch).parameters.keys())
    except (TypeError, ValueError):
        eb_params = set()
    eb_kwargs: dict[str, Any] = {"top_k": top_k, "stride": stride}
    eff_gold = bool(force_include_gold and "force_include_gold" in eb_params and "target_ids" in eb_params)
    eff_logz = bool(store_logz and "return_logz" in eb_params)
    if eff_gold:
        eb_kwargs["target_ids"] = batch_tgt
        eb_kwargs["force_include_gold"] = True
    if eff_logz:
        eb_kwargs["return_logz"] = True

    use_async = callable(getattr(extractor, "extract_batch_async", None))

    def _serialize_compress(ids: Any, lp: Any, lz: Any) -> bytes:
        """The production shard-write cost: serialize + zstd compress one batch."""
        _, raw = serialize_logit_shard(
            teacher=model_name,
            vocab_size=vocab_size,
            stride=stride,
            tokens=seqs,
            topk_ids=ids,
            topk_logprobs=lp,
            topk_logz=lz,
            gold_included=eff_gold,
        )
        return _zstd_compress_bytes(raw, level=zstd_level, threads=zstd_threads)

    def _unpack(res: Any) -> tuple[Any, Any, Any]:
        if eff_logz:
            return res[0], res[1], res[2]
        return res[0], res[1], None

    # Warm the REAL extraction path (extract + serialize + zstd compress -- what a
    # production shard write costs), not just the raw extract call. Previously the
    # warmup skipped serialize/compress entirely, so first-timed-iteration JIT/alloc
    # costs polluted the measurement.
    for _ in range(max(1, warmup_batches)):
        w_ids, w_lp, w_lz = _unpack(extractor.extract_batch(batch_in, **eb_kwargs))
        _serialize_compress(w_ids, w_lp, w_lz)
    if use_async:
        _unpack(extractor.extract_batch_async(batch_in, **eb_kwargs)())

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    tokens = 0
    last_ids: Optional[np.ndarray] = None
    last_lp: Optional[np.ndarray] = None
    last_lz: Optional[np.ndarray] = None
    last_comp: Optional[bytes] = None
    pending_wait = None
    while True:
        if use_async:
            wait_fn = extractor.extract_batch_async(batch_in, **eb_kwargs)
            if pending_wait is not None:
                # Serialize+compress the PREVIOUS batch while the next extract runs:
                # the same overlap shape as the production async writer pipeline.
                last_ids, last_lp, last_lz = _unpack(pending_wait())
                last_comp = _serialize_compress(last_ids, last_lp, last_lz)
            pending_wait = wait_fn
        else:
            last_ids, last_lp, last_lz = _unpack(extractor.extract_batch(batch_in, **eb_kwargs))
            # Include zstd serialize/compress INSIDE the timer: the old code stopped
            # the clock before serialization, over-reporting end-to-end tok/s.
            last_comp = _serialize_compress(last_ids, last_lp, last_lz)
        tokens += batch_size * seq_len
        if (time.perf_counter() - t0) >= duration_s:
            break

    if pending_wait is not None:
        last_ids, last_lp, last_lz = _unpack(pending_wait())
        last_comp = _serialize_compress(last_ids, last_lp, last_lz)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    elapsed = max(1e-6, time.perf_counter() - t0)
    tok_s = tokens / elapsed

    peak_vram_gib = 0.0
    if torch.cuda.is_available():
        peak_vram_gib = float(torch.cuda.max_memory_allocated()) / (1024.0 ** 3)

    assert last_ids is not None and last_lp is not None and last_comp is not None
    bytes_per_tok = len(last_comp) / float(batch_size * seq_len)

    return BenchResult(
        model=model_name,
        backend=backend,
        seq_len=seq_len,
        stride=stride,
        batch_size=batch_size,
        top_k=top_k,
        tokens_measured=tokens,
        elapsed_s=elapsed,
        tok_s=tok_s,
        peak_vram_gib=peak_vram_gib,
        bytes_per_tok_zstd=bytes_per_tok,
        eta_200m_min=(200_000_000.0 / tok_s) / 60.0,
        eta_500m_min=(500_000_000.0 / tok_s) / 60.0,
        eta_1b_min=(1_000_000_000.0 / tok_s) / 60.0,
        eta_2b_min=(2_000_000_000.0 / tok_s) / 60.0,
        gb_per_1b_tok=bytes_per_tok,  # 1e9 * bytes_per_tok / 1e9 == bytes_per_tok GB
        lm_head_chunk_size=eff_chunk,
    )


def print_results_table(results: list[BenchResult]) -> None:
    header = (
        f"{'model':<28} {'seq':>4} {'str':>3} {'bs':>3} {'chk':>5} | "
        f"{'tok/s':>10} {'VRAM':>7} {'GB/1B':>6} | "
        f"{'ETA 200M':>8} {'ETA 1B':>7}"
    )
    print("\n" + header)
    print("-" * len(header))
    for r in results:
        short_model = r.model.split("/")[-1][:28]
        print(
            f"{short_model:<28} {r.seq_len:>4} {r.stride:>3} {r.batch_size:>3} {r.lm_head_chunk_size:>5} | "
            f"{r.tok_s:>10,.0f} {r.peak_vram_gib:>6.1f}G {r.gb_per_1b_tok:>5.1f}G | "
            f"{format_eta(r.eta_200m_min):>8} {format_eta(r.eta_1b_min):>7}"
        )


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="60-second GPU benchmark for offline Qwen4 logit extraction")
    p.add_argument(
        "--models",
        type=str,
        default=f"{DEFAULT_NVFP4_MODEL},{DEFAULT_FP8_MODEL}",
        help="Comma-separated models to benchmark",
    )
    p.add_argument("--tokenizer", type=str, default=DEFAULT_TOKENIZER_WORKAROUND)
    p.add_argument("--backend", type=str, default="vllm-hook", choices=["vllm-hook", "vllm-logprobs"])
    p.add_argument("--seq-lens", type=str, default="2048")
    p.add_argument("--strides", type=str, default="1")
    p.add_argument(
        "--batch-sizes",
        type=str,
        default="",
        help="Optional comma-separated batch sizes to sweep (empty = auto max_num_batched_tokens // seq_len)",
    )
    p.add_argument(
        "--lm-head-chunk-sizes",
        type=str,
        default="",
        help="Optional comma-separated lm_head chunk sizes to sweep (empty = --lm-head-chunk-size)",
    )
    p.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    p.add_argument("--vocab-size", type=int, default=DEFAULT_VOCAB_SIZE)
    p.add_argument("--max-num-batched-tokens", type=int, default=131072)
    p.add_argument("--lm-head-chunk-size", type=int, default=4096)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    p.add_argument("--kv-cache-dtype", type=str, default="auto")
    p.add_argument("--language-model-only", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--nvfp4-moe-backend",
        type=str,
        default="auto",
        choices=["auto", "cutlass", "flashinfer", "marlin"],
    )
    p.add_argument("--quantization", type=str, default="")
    p.add_argument("--compile-lse-kernel", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--enforce-eager", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--force-include-gold", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--store-logz", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--zstd-level", type=int, default=1)
    p.add_argument("--zstd-threads", type=int, default=4)
    p.add_argument(
        "--duration-s",
        type=float,
        default=15.0,
        help="Seconds per benchmark config (default 15s; 2 models x 1 config = ~30-60s total)",
    )
    p.add_argument("--json-out", type=str, default="")
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    seq_lens = [int(x.strip()) for x in args.seq_lens.split(",") if x.strip()]
    strides = [int(x.strip()) for x in args.strides.split(",") if x.strip()]
    batch_sizes = [int(x.strip()) for x in args.batch_sizes.split(",") if x.strip()] if args.batch_sizes.strip() else []
    chunk_sizes = (
        [int(x.strip()) for x in args.lm_head_chunk_sizes.split(",") if x.strip()]
        if args.lm_head_chunk_sizes.strip()
        else [int(args.lm_head_chunk_size)]
    )
    max_seq_len = max(seq_lens)

    results: list[BenchResult] = []
    for model_name in models:
        print(f"\n[bench] loading {model_name} (backend={args.backend}) ...", flush=True)
        cls = VLLMInProcessHookExtractor if args.backend == "vllm-hook" else VLLMPromptLogprobsExtractor
        kwargs: dict[str, Any] = {
            "model": model_name,
            "tokenizer": args.tokenizer,
            "seq_len": max_seq_len,
            "max_model_len": max_seq_len + 16,
            "max_num_batched_tokens": args.max_num_batched_tokens,
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "enforce_eager": args.enforce_eager,
            "kv_cache_dtype": args.kv_cache_dtype,
            "language_model_only": args.language_model_only,
            "nvfp4_moe_backend": args.nvfp4_moe_backend,
            "quantization": args.quantization,
        }
        if args.backend == "vllm-hook":
            kwargs["lm_head_chunk_size"] = chunk_sizes[0]
            kwargs["vocab_size"] = args.vocab_size
            kwargs["compile_lse_kernel"] = args.compile_lse_kernel
        else:
            kwargs["max_logprobs"] = max(16, args.top_k)

        extractor = cls(**kwargs)
        try:
            for seq_len in seq_lens:
                bs_list = batch_sizes if batch_sizes else [max(1, args.max_num_batched_tokens // seq_len)]
                for stride in strides:
                    for bs in bs_list:
                        for chunk_sz in chunk_sizes:
                            res = benchmark_single_config(
                                extractor,
                                model_name=model_name,
                                backend=args.backend,
                                seq_len=seq_len,
                                stride=stride,
                                batch_size=bs,
                                top_k=args.top_k,
                                vocab_size=args.vocab_size,
                                duration_s=args.duration_s,
                                zstd_level=args.zstd_level,
                                zstd_threads=args.zstd_threads,
                                force_include_gold=args.force_include_gold,
                                store_logz=args.store_logz,
                                lm_head_chunk_size=chunk_sz,
                            )
                            results.append(res)
                            print(
                                f"[bench] {model_name.split('/')[-1]} seq={seq_len} stride={stride} "
                                f"bs={bs} chunk={res.lm_head_chunk_size} -> "
                                f"{res.tok_s:,.0f} tok/s | {res.peak_vram_gib:.1f} GiB | "
                                f"{res.gb_per_1b_tok:.1f} GB/1B | "
                                f"ETA 200M={format_eta(res.eta_200m_min)} ETA 1B={format_eta(res.eta_1b_min)}",
                                flush=True,
                            )
        finally:
            extractor.close()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    print_results_table(results)
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps([asdict(r) for r in results], indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
