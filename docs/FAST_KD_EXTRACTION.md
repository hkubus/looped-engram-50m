# Fast Offline Qwen4 Top-K Logit Extraction & Zero-Teacher-VRAM KD

## Why offline extraction?

Serving `Qwen/Qwen4-35B-A3B-FP8` over local vLLM HTTP JSON (`/v1/completions` with `prompt_logprobs=8`) bottlenecks at ~8.9k tok/s on Colab G4 (RTX PRO 6000 Blackwell 96 GiB) due to Python logprob dict construction and ~8.5 MiB JSON serialization per request.

This pipeline eliminates HTTP, JSON, ZMQ IPC, and Python logprob dicts completely:

1. **In-process vLLM v1 forward hook (`extract_teacher_logits.py --backend vllm-hook`)**:
   - Sets `VLLM_ENABLE_V1_MULTIPROCESSING=0` so the vLLM v1 worker runs in the same Python process.
   - Calls `llm.generate(..., SamplingParams(max_tokens=1, prompt_logprobs=None))` with `enable_prefix_caching=False` and `enable_chunked_prefill=False`.
   - Intercepts final `hidden_states` in a `model.forward` hook, slices even tokens when `--stride 2` (halving `lm_head` FLOPs), and executes chunked `model.compute_logits(h_c)` + `torch.topk(k=8)` + fp32 `logsumexp` directly on GPU without materializing `[B*T, 248320]` full logits.
2. **Compact binary `.logits.zst` shards (`logit_shards.py`)**:
   - 52-byte binary header (`LEKDLOG1`, version, teacher, `vocab_size=248320`, `top_k=8`, `stride=1|2`, `seq_len`, `num_seqs`, `num_tokens`, `num_logit_positions`) + packed `int32` tokens, `int32` top-K IDs, and `float16` logprobs.
   - Background `AsyncLogitShardWriter` zstd thread with atomic `.tmp -> .zst` rename for safe `--resume` across Colab VM reaps and optional `--upload-cmd` hook per completed shard.
   - Measured zstd-3 size on Zipfian `vocab=248320, top_k=8` data:
     - `stride=1`: **24.6 GB per 1B tokens** (2.12x vs 52.0 GB raw)
     - `stride=2`: **12.9 GB per 1B tokens** (2.17x vs 28.0 GB raw)
3. **Zero-teacher-VRAM offline KD (`train_kd.py --teacher-logits-dir`)**:
   - Skips loading any teacher weights (0 GiB teacher VRAM), streams from `OfflineLogitShardDataset` with async H2D prefetching, supports `stride=1|2` masked KL + full-token CE, and preserves full parity with online KD (`T=2.0`, `alpha=0.7`, `loops=4..8`, Muon, cosine LR, `--resume auto`).

## Quickstart on Colab G4 (Blackwell 96 GiB)

### 1. Install vLLM nightly + zstandard

```bash
uv pip install --system --prerelease=allow \
  -U vllm --extra-index-url https://wheels.vllm.ai/nightly \
  zstandard
```

### 2. Run the 60-second GPU benchmark first

```bash
./run_extract_g4.sh --bench
```

Or invoke directly:

```bash
VLLM_ENABLE_V1_MULTIPROCESSING=0 python3 bench_extract.py \
  --models nvidia/Qwen4-35B-A3B-NVFP4,Qwen/Qwen4-35B-A3B-FP8 \
  --tokenizer Qwen/Qwen3.6-35B-A3B-FP8 \
  --seq-lens 2048 --strides 1 \
  --max-num-batched-tokens 131072 --lm-head-chunk-size 4096
```

> Note: `--tokenizer Qwen/Qwen3.6-35B-A3B-FP8` works around the Qwen4 nightly tokenizer config mismatch while preserving the exact 248,320 vocabulary IDs.

### 3. Extract offline logit shards (permanent archive with `manifest.json`, `--resume`, and optional sync hook)

```bash
DATA_PATH=data/shards OUT_DIR=data/logits_qwen4_nvfp4 \
UPLOAD_CMD='rclone copy {path} gdrive:le50m-logits/' \
./run_extract_g4.sh --nvfp4 --200m
```

### 4. Train Stage 2 KD with 0 GiB teacher VRAM (works on G4, L4, T4, RTX 3080)

```bash
python3 train_kd.py \
  --student-ckpt runs/pretrain/ckpt_latest.pt \
  --teacher-logits-dir data/logits_qwen4 \
  --out-dir runs/kd_offline \
  --seq-len 1024 --batch-size 8 --grad-accum 8 \
  --top-k 8 --temperature 2.0 --alpha 0.7 \
  --min-loops 4 --max-loops 8 \
  --optimizer muon --lr-schedule cosine \
  --resume auto
```

## vLLM 0.36+ GPU API caveats to verify on first G4 run

1. **`VLLM_ENABLE_V1_MULTIPROCESSING=0` + `llm.apply_model`**: verified in vLLM v1 docs for single-GPU in-process execution; verify on the exact nightly wheel (`0.36.0rc1.dev631+`) that `apply_model` executes in-process without cloudpickle isolation.
2. **`Qwen4MoeForConditionalGeneration` `forward` signature & MRoPE `positions`**: `_VLLMHookCollector` handles both 1D `[N]` and 2D MRoPE `[3, N]` `positions` tensors, plus `Tuple` or `Tensor` hidden state outputs. If a nightly build wraps `forward` under piecewise compilation, keep `--enforce-eager` (default) or fall back to `--backend vllm-logprobs`.
3. **`nvidia/Qwen4-35B-A3B-NVFP4` quantization & sm_120 flags**: vLLM auto-detects `modelopt_fp4` from `hf_quant_config.json`; `kv_cache_dtype="fp8"` is auto-selected for NVFP4 (avoiding `nvfp4` KV cache which crashes on sm_120), `language_model_only=True` skips vision weights, and `--nvfp4-moe-backend marlin` (or `Qwen/Qwen4-35B-A3B-FP8`) provides a safe fallback if native FP4 MoE kernels hit sm_120 errors.
