#!/usr/bin/env bash
# Ultra-fast offline Qwen4 top-K logit extraction launcher for Colab G4 (RTX PRO 6000 Blackwell 96 GiB)
# or H100/A100 80 GiB.
#
# Usage:
#   # 1) Install vLLM nightly + zstandard (first time on a fresh Colab VM):
#   INSTALL_VLLM=1 ./run_extract_g4.sh --bench
#
#   # 2) Run 60s benchmark (NVFP4 vs FP8, seq_len 1024 vs 2048, stride 1 vs 2):
#   ./run_extract_g4.sh --bench
#
#   # 3) Run full extraction with resume + optional rclone upload hook:
#   MODEL=Qwen/Qwen4-35B-A3B-NVFP4 STRIDE=1 SEQ_LEN=1024 \
#     DATA_PATH=data/shards OUT_DIR=data/logits_qwen4 \
#     UPLOAD_CMD='rclone copy {path} gdrive:le50m-logits/' \
#     ./run_extract_g4.sh
set -euo pipefail

MODEL="${MODEL:-Qwen/Qwen4-35B-A3B-NVFP4}"
TOKENIZER="${TOKENIZER:-Qwen/Qwen3.6-35B-A3B-FP8}"
BACKEND="${BACKEND:-vllm-hook}"
DATA_PATH="${DATA_PATH:-data/shards}"
OUT_DIR="${OUT_DIR:-data/logits_qwen4}"
SEQ_LEN="${SEQ_LEN:-2048}"
STRIDE="${STRIDE:-1}"
TOP_K="${TOP_K:-8}"
MAX_BATCHED_TOKENS="${MAX_BATCHED_TOKENS:-131072}"
BATCH_SIZE="${BATCH_SIZE:-$((MAX_BATCHED_TOKENS / SEQ_LEN))}"
LM_HEAD_CHUNK="${LM_HEAD_CHUNK:-2048}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.90}"
ZSTD_LEVEL="${ZSTD_LEVEL:-1}"
ZSTD_THREADS="${ZSTD_THREADS:-0}"
MAX_PENDING="${MAX_PENDING:-8}"
ENFORCE_EAGER="${ENFORCE_EAGER:-0}"
FORCE_INCLUDE_GOLD="${FORCE_INCLUDE_GOLD:-1}"
STORE_LOGZ="${STORE_LOGZ:-0}"
MAX_TOKENS="${MAX_TOKENS:-0}"
UPLOAD_CMD="${UPLOAD_CMD:-}"
INSTALL_VLLM="${INSTALL_VLLM:-0}"

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  cat <<EOF
Usage:
  ./run_extract_g4.sh [--bench] [extra args...]

Environment overrides:
  INSTALL_VLLM=1        Install uv + vLLM nightly (0.36+ Qwen4) + zstandard before running
  MODEL                 Teacher repo (default: $MODEL; fallback: Qwen/Qwen4-35B-A3B-FP8)
  TOKENIZER             Tokenizer workaround (default: $TOKENIZER)
  BACKEND               vllm-hook | vllm-logprobs | hf (default: $BACKEND)
  DATA_PATH             Input .bin / .bin.zst shard dir (default: $DATA_PATH)
  OUT_DIR               Output .logits.zst shard dir (default: $OUT_DIR)
  SEQ_LEN               1024 | 2048 (default: $SEQ_LEN)
  STRIDE                1 | 2 (default: $STRIDE; 2 halves lm_head FLOPs and disk size)
  TOP_K                 Top-K logits per position (default: $TOP_K)
  MAX_BATCHED_TOKENS    vLLM max_num_batched_tokens (default: $MAX_BATCHED_TOKENS)
  BATCH_SIZE            Sequences per batch (default: MAX_BATCHED_TOKENS / SEQ_LEN = $BATCH_SIZE)
  LM_HEAD_CHUNK         Chunked lm_head token size (default: $LM_HEAD_CHUNK)
  GPU_MEM_UTIL          vLLM gpu_memory_utilization (default: $GPU_MEM_UTIL)
  UPLOAD_CMD            Optional shell hook per completed shard (e.g. 'rclone copy {path} remote:dir/')
EOF
  exit 0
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

if [[ "${1:-}" == "--bench" ]]; then
  shift
  echo "[extract-g4] running 60s extraction benchmark (NVFP4 vs FP8, seq_len 1024/2048, stride 1/2)..."
  exec python3 bench_extract.py \
    --models "Qwen/Qwen4-35B-A3B-NVFP4,Qwen/Qwen4-35B-A3B-FP8" \
    --tokenizer "$TOKENIZER" \
    --backend "$BACKEND" \
    --seq-lens "1024,2048" \
    --strides "1,2" \
    --top-k "$TOP_K" \
    --max-num-batched-tokens "$MAX_BATCHED_TOKENS" \
    --lm-head-chunk-size "$LM_HEAD_CHUNK" \
    --gpu-memory-utilization "$GPU_MEM_UTIL" \
    "$@"
fi

EXTRA_ARGS=()
if [[ -n "$UPLOAD_CMD" ]]; then
  EXTRA_ARGS+=(--upload-cmd "$UPLOAD_CMD")
fi
if [[ "$ENFORCE_EAGER" == "1" ]]; then
  EXTRA_ARGS+=(--enforce-eager)
else
  EXTRA_ARGS+=(--no-enforce-eager)
fi
if [[ "$FORCE_INCLUDE_GOLD" == "1" ]]; then
  EXTRA_ARGS+=(--force-include-gold)
else
  EXTRA_ARGS+=(--no-force-include-gold)
fi
if [[ "$STORE_LOGZ" == "1" ]]; then
  EXTRA_ARGS+=(--store-logz)
fi

echo "[extract-g4] model=$MODEL tokenizer=$TOKENIZER backend=$BACKEND seq_len=$SEQ_LEN stride=$STRIDE bs=$BATCH_SIZE"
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
  --zstd-level "$ZSTD_LEVEL" \
  --zstd-threads "$ZSTD_THREADS" \
  --max-pending "$MAX_PENDING" \
  --max-tokens "$MAX_TOKENS" \
  --resume \
  "${EXTRA_ARGS[@]}" \
  "$@"
