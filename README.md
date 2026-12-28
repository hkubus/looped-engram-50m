# looped-engram-50m

Phase 1/2/3 PyTorch training stack for the 50M Looped Transformer + Engram architecture (`plain_50m`, `looped_50m`, `looped_engram_50m`), aligned to the **Qwen 3.6** (`248,320` vocab) tokenizer for Stage 2 online logit KD from `Qwen/Qwen3.6-35B-A3B`.

## Architecture Summary

All three variants share factorized tied input/output embeddings (`vocab=248,320`, `d_emb=64`, 15.89M embedding params), RMSNorm, RoPE, GQA, QK-Norm, SwiGLU, and chunked linear cross-entropy (`losses.py`, optional `liger_kernel` dispatch on CUDA):

- `plain_50m`: 22 unique dense layers (`dim=384`, `n_heads=6`, `n_kv_heads=2`, `d_ff=1008`), **50.16M** backbone params (+0.32% of 50M).
- `looped_50m`: 2 prelude + 6 core (`R=4`) + 2 coda = 28 effective layers (`dim=576`, `n_heads=9`, `n_kv_heads=3`, `d_ff=1424`), per-loop RMSNorm scales, learned loop-step embeddings, Huginn-style gated prelude injection, multi-exit deep supervision, **50.16M** backbone params (+0.32% of 50M).
- `looped_engram_50m`: identical **50.16M** `looped_50m` backbone + **100.31M** DeepSeek-style Engram conditional memory (100.00M multi-head hashed 2-gram/3-gram tables + 0.30M context-gated causal depthwise Conv1D fusion).

## Training Stack

- `train.py`: Phase 2 pretraining with pre-tokenized `uint32` `.bin` memmap shards (`data.py`, weighted multi-source mixing + async prefetch), HF streaming fallback, WSD / Cosine LR schedules (saves `ckpt_stable_end.pt`), Muon+AdamW hybrid optimizer (`optim.py`), atomic checkpointing + `--resume auto`, and `--backup-dir` / `--backup-url` hooks.
- `train_kd.py`: Stage 2 online logit KD from `Qwen/Qwen3.6-35B-A3B` (`bf16`/`fp8`/`int8`), chunked top-K (`K=64`) KL + CE loss, multi-exit KD for looped models.
- `train_sft.py`: Stage 3 SFT with Qwen 3.6 ChatML formatting, strict assistant-only loss masking, sequence packing, and JSONL / HF dataset loaders.
- `eval_mc.py`: 0-shot evaluator (`hellaswag`, `piqa`, `arc_easy`, `arc_challenge`, `winogrande`, `sciq` MC tasks plus generative `lambada`) supporting local `--bundle-dir` JSONL bundles, `--tasks all`/`full7` presets, and variable loop depth (`R=2, 4, 6`).
- `run_g4.sh`: One-command Colab G4 (RTX PRO 6000 Blackwell, 96 GB VRAM) launcher.

## Quickstart

Run unit tests:
```bash
/root/oc-llm/.venv/bin/pytest -v
```

One-command G4 launch:
```bash
CP_BASE_URL="https://<your-copyparty-host>/le50m" ./run_g4.sh --skip-ablation
```
