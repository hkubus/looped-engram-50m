#!/usr/bin/env bash
# Ultra-fast offline Qwen4 top-K logit extraction launcher for Colab G4 (RTX PRO 6000 Blackwell 96 GiB)
# or H100/A100 80 GiB.
#
# All extracted teacher logit shards are preserved permanently (atomic .tmp -> .logits.zst
# writes, manifest.json with per-shard sha256, --resume skipping, never deleted locally).
#
# Usage:
#   # 1) Install vLLM nightly + zstandard (first time on a fresh Colab VM):
#   INSTALL_VLLM=1 ./run_extract_g4.sh --bench
#
#   # 2) Run 60s NVFP4 vs FP8 stride=1 benchmark:
#   ./run_extract_g4.sh --bench
#
#   # 3) Run 200M-token NVFP4 KD proof extraction with resume + optional per-shard backup hook:
#   DATA_PATH=data/shards OUT_DIR=data/logits_qwen4_nvfp4 \
#     UPLOAD_CMD='rsync -az {path} user@cp.hkub.us:/data/le50m-logits/' \
#     ./run_extract_g4.sh --nvfp4 --200m
#
#   # 4) Run 1B-token NVFP4 extraction with resume + per-shard backup to cp.hkub.us:
#   DATA_PATH=data/shards OUT_DIR=data/logits_qwen4_nvfp4_1b \
#     UPLOAD_CMD='rsync -az {path} user@cp.hkub.us:/data/le50m-logits/' \
#     ./run_extract_g4.sh --nvfp4 --1b
set -euo pipefail

MODEL="${MODEL:-nvidia/Qwen4-35B-A3B-NVFP4}"
TOKENIZER="${TOKENIZER:-Qwen/Qwen3.6-35B-A3B-FP8}"
BACKEND="${BACKEND:-vllm-hook}"
DATA_PATH="${DATA_PATH:-data/shards}"
OUT_DIR="${OUT_DIR:-data/logits_qwen4}"
SEQ_LEN="${SEQ_LEN:-2048}"
STRIDE="${STRIDE:-1}"
TOP_K="${TOP_K:-16}"
MAX_BATCHED_TOKENS="${MAX_BATCHED_TOKENS:-65536}"
BATCH_SIZE="${BATCH_SIZE:-}"
LM_HEAD_CHUNK="${LM_HEAD_CHUNK:-4096}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.90}"
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-auto}"
LANGUAGE_MODEL_ONLY="${LANGUAGE_MODEL_ONLY:-1}"
NVFP4_MOE_BACKEND="${NVFP4_MOE_BACKEND:-auto}"
COMPILE_LSE="${COMPILE_LSE:-0}"
ZSTD_LEVEL="${ZSTD_LEVEL:-1}"
ZSTD_THREADS="${ZSTD_THREADS:-4}"
MAX_PENDING="${MAX_PENDING:-2}"
PREFETCH_SHARDS="${PREFETCH_SHARDS:-2}"
ENFORCE_EAGER="${ENFORCE_EAGER:-0}"
FORCE_INCLUDE_GOLD="${FORCE_INCLUDE_GOLD:-1}"
STORE_LOGZ="${STORE_LOGZ:-1}"
MAX_TOKENS="${MAX_TOKENS:-0}"
UPLOAD_CMD="${UPLOAD_CMD:-}"
INSTALL_VLLM="${INSTALL_VLLM:-0}"

RUN_BENCH=0
PASSTHROUGH_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      cat <<EOF
Usage:
  ./run_extract_g4.sh [--bench] [--nvfp4|--fp8] [--200m|--1b|--max-tokens N] [--upload-cmd CMD] [extra args...]

Flags:
  --bench               Run 60s NVFP4 vs FP8 stride=1 benchmark (bench_extract.py)
  --nvfp4               Use nvidia/Qwen4-35B-A3B-NVFP4 teacher (default)
  --fp8                 Use Qwen/Qwen4-35B-A3B-FP8 teacher fallback
  --200m                Cap extraction at 200,000,000 tokens (200M KD proof test)
  --1b                  Cap extraction at 1,000,000,000 tokens (1B offline KD archive)
  --max-tokens N        Cap extraction at N tokens (0 = all shards)
  --upload-cmd CMD      Per-shard sync/backup hook (e.g. 'rsync -az {path} user@cp.hkub.us:/dir/' or 'rclone copy {path} gdrive:le50m-logits/')

Environment overrides:
  INSTALL_VLLM=1        Install uv + vLLM nightly (0.36+ Qwen4) + zstandard before running
  MODEL                 Teacher repo (default: $MODEL; fallback: Qwen/Qwen4-35B-A3B-FP8)
  TOKENIZER             Tokenizer workaround (default: $TOKENIZER)
  BACKEND               vllm-hook | vllm-logprobs | hf (default: $BACKEND)
  DATA_PATH             Input .bin / .bin.zst shard dir (default: $DATA_PATH)
  OUT_DIR               Output .logits.zst shard dir + manifest.json (default: $OUT_DIR)
  SEQ_LEN               1024 | 2048 (default: $SEQ_LEN)
  STRIDE                1 | 2 (default: $STRIDE; 2 halves lm_head FLOPs and disk size)
  TOP_K                 Top-K logits per position (default: $TOP_K)
  MAX_BATCHED_TOKENS    vLLM max_num_batched_tokens (default: $MAX_BATCHED_TOKENS)
  BATCH_SIZE            Sequences per batch (default: MAX_BATCHED_TOKENS / SEQ_LEN)
  LM_HEAD_CHUNK         Chunked lm_head token size, 0=auto (default: $LM_HEAD_CHUNK)
  GPU_MEM_UTIL          vLLM gpu_memory_utilization (default: $GPU_MEM_UTIL)
  KV_CACHE_DTYPE        auto (fp8 for NVFP4 on sm_120) | fp8 | bf16 (default: $KV_CACHE_DTYPE)
  NVFP4_MOE_BACKEND     auto | cutlass | flashinfer | marlin (default: $NVFP4_MOE_BACKEND)
  ZSTD_LEVEL            zstd compression level (default: $ZSTD_LEVEL)
  ZSTD_THREADS          zstd compression threads (default: $ZSTD_THREADS)
  PREFETCH_SHARDS       Background input shard prefetch depth (default: $PREFETCH_SHARDS)
  UPLOAD_CMD            Optional shell hook per completed shard + manifest.json (local shards are never deleted)
EOF
      exit 0
      ;;
    --bench)
      RUN_BENCH=1
      shift
      ;;
    --nvfp4)
      MODEL="nvidia/Qwen4-35B-A3B-NVFP4"
      shift
      ;;
    --fp8)
      MODEL="Qwen/Qwen4-35B-A3B-FP8"
      shift
      ;;
    --200m)
      MAX_TOKENS="200000000"
      shift
      ;;
    --1b)
      MAX_TOKENS="1000000000"
      shift
      ;;
    --max-tokens)
      MAX_TOKENS="${2:?--max-tokens requires a value}"
      shift 2
      ;;
    --upload-cmd)
      UPLOAD_CMD="${2:?--upload-cmd requires a value}"
      shift 2
      ;;
    *)
      PASSTHROUGH_ARGS+=("$1")
      shift
      ;;
  esac
done

if [[ -z "$BATCH_SIZE" ]]; then
  BATCH_SIZE="$((MAX_BATCHED_TOKENS / SEQ_LEN))"
fi

if [[ "$INSTALL_VLLM" == "1" ]]; then
  if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
  fi
  echo "[extract-g4] installing vLLM nightly + zstandard via uv..."
  uv pip install --system --prerelease=allow \
    -U vllm --extra-index-url https://wheels.vllm.ai/nightly \
    zstandard
fi

# Critical for zero-HTTP, zero-IPC in-process forward hook in vLLM v1.
export VLLM_ENABLE_V1_MULTIPROCESSING=0
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

COMMON_FLAGS=()
if [[ "$ENFORCE_EAGER" == "1" ]]; then
  COMMON_FLAGS+=(--enforce-eager)
else
  COMMON_FLAGS+=(--no-enforce-eager)
fi
if [[ "$FORCE_INCLUDE_GOLD" == "1" ]]; then
  COMMON_FLAGS+=(--force-include-gold)
else
  COMMON_FLAGS+=(--no-force-include-gold)
fi
if [[ "$STORE_LOGZ" == "1" ]]; then
  COMMON_FLAGS+=(--store-logz)
else
  COMMON_FLAGS+=(--no-store-logz)
fi
if [[ "$LANGUAGE_MODEL_ONLY" == "1" ]]; then
  COMMON_FLAGS+=(--language-model-only)
else
  COMMON_FLAGS+=(--no-language-model-only)
fi
if [[ "$COMPILE_LSE" == "1" ]]; then
  COMMON_FLAGS+=(--compile-lse-kernel)
fi

if [[ "$RUN_BENCH" == "1" ]]; then
  echo "[extract-g4] running 60s extraction benchmark (nvidia/Qwen4-35B-A3B-NVFP4 vs Qwen/Qwen4-35B-A3B-FP8, stride=$STRIDE, seq_len=$SEQ_LEN)..."
  exec python3 bench_extract.py \
    --models "nvidia/Qwen4-35B-A3B-NVFP4,Qwen/Qwen4-35B-A3B-FP8" \
    --tokenizer "$TOKENIZER" \
    --backend "$BACKEND" \
    --seq-lens "$SEQ_LEN" \
    --strides "$STRIDE" \
    --top-k "$TOP_K" \
    --max-num-batched-tokens "$MAX_BATCHED_TOKENS" \
    --lm-head-chunk-size "$LM_HEAD_CHUNK" \
    --gpu-memory-utilization "$GPU_MEM_UTIL" \
    --kv-cache-dtype "$KV_CACHE_DTYPE" \
    --nvfp4-moe-backend "$NVFP4_MOE_BACKEND" \
    --zstd-level "$ZSTD_LEVEL" \
    --zstd-threads "$ZSTD_THREADS" \
    "${COMMON_FLAGS[@]}" \
    "${PASSTHROUGH_ARGS[@]}"
fi

EXTRA_ARGS=("${COMMON_FLAGS[@]}")
if [[ -n "$UPLOAD_CMD" ]]; then
  # Local shards are never deleted (--delete-after-upload is intentionally never passed).
  EXTRA_ARGS+=(--upload-cmd "$UPLOAD_CMD")
fi

echo "[extract-g4] model=$MODEL tokenizer=$TOKENIZER backend=$BACKEND seq_len=$SEQ_LEN stride=$STRIDE bs=$BATCH_SIZE chunk=$LM_HEAD_CHUNK max_tokens=$MAX_TOKENS"
exec python3 extract_teacher_logits.py \
  --model "$MODEL" \
  --tokenizer "$TOKENIZER" \
  --backend "$BACKEND" \
  --data-path "$DATA_PATH" \
  --out-dir "$OUT_DIR" \
  --seq-len "$SEQ_LEN" \
  --stride "$STRIDE" \
  --top-k "$TOP_K" \
  --batch-size "$BATCH_SIZE" \
  --max-num-batched-tokens "$MAX_BATCHED_TOKENS" \
  --lm-head-chunk-size "$LM_HEAD_CHUNK" \
  --gpu-memory-utilization "$GPU_MEM_UTIL" \
  --kv-cache-dtype "$KV_CACHE_DTYPE" \
  --nvfp4-moe-backend "$NVFP4_MOE_BACKEND" \
  --zstd-level "$ZSTD_LEVEL" \
  --zstd-threads "$ZSTD_THREADS" \
  --max-pending "$MAX_PENDING" \
  --prefetch-shards "$PREFETCH_SHARDS" \
  --max-tokens "$MAX_TOKENS" \
  --resume \
  "${EXTRA_ARGS[@]}" \
  "${PASSTHROUGH_ARGS[@]}"
