# looped-engram-50m

Phase 1 PyTorch codebase for the 50M Looped Transformer + Engram ablation (`plain_50m`, `looped_50m`, `looped_engram_50m`) aligned to the Qwen 151,936 BPE vocabulary for Stage 2 online logit KD.

## Architecture Summary

All three variants share factorized tied input/output embeddings (`vocab=151,936`, `d_emb=96`), RMSNorm, RoPE, GQA, QK-Norm, and SwiGLU:

- `plain_50m`: 22 unique dense layers (`dim=384`, `n_heads=6`, `n_kv_heads=2`, `d_ff=1056`), **50.09M** backbone params.
- `looped_50m`: 2 prelude + 6 core (`R=4`) + 2 coda = 28 effective layers (`dim=576`, `n_heads=9`, `n_kv_heads=3`, `d_ff=1488`), per-loop RMSNorm scales, learned loop-step embeddings, Huginn-style gated prelude injection, multi-exit deep supervision, **50.00M** backbone params.
- `looped_engram_50m`: identical **50.00M** `looped_50m` backbone + **100.31M** DeepSeek-style Engram conditional memory (100.00M multi-head hashed 2-gram/3-gram tables + 0.30M context-gated causal depthwise Conv1D fusion).

## Quickstart

Run unit tests and CPU smoke test:
```bash
/root/oc-llm/.venv/bin/pytest -v tests/test_models.py
```

Colab L4 1B-token ablation commands (example):
```bash
python train.py --variant plain_50m --max-tokens 1000000000 --seq-len 1024 --batch-size 8 --grad-accum 4 --dtype bf16 --no-compile --out-dir runs/plain_50m
python train.py --variant looped_50m --max-tokens 1000000000 --seq-len 1024 --batch-size 8 --grad-accum 4 --dtype bf16 --no-compile --grad-checkpoint --out-dir runs/looped_50m
python train.py --variant looped_engram_50m --max-tokens 1000000000 --seq-len 1024 --batch-size 8 --grad-accum 4 --dtype bf16 --no-compile --grad-checkpoint --out-dir runs/looped_engram_50m
```

0-shot MC evaluation with variable loop depth (`R=2, 4, 6`):
```bash
python eval_mc.py --checkpoint runs/looped_engram_50m/ckpt_final.pt --num-loops 4 --out-json runs/looped_engram_50m/eval_r4.json
```
