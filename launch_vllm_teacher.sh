#!/usr/bin/env bash
# Launch a local vLLM teacher server for online top-K logit KD (train_kd.py --teacher-vllm-url).
#
# Uses vLLM's native Blackwell FP8 fused MoE + fused Gated DeltaNet kernels while reserving
# headroom on a single 96 GB RTX PRO 6000 for the 50M student trainer (--gpu-memory-utilization 0.65).
#
# Key flags:
#   --max-logprobs 64              Allow prompt_logprobs=64 (matches train_kd.py --top-k 64)
#   --gpu-memory-utilization 0.65  Cap vLLM KV+weight footprint so student training shares the GPU cleanly
#   --enable-prefix-caching        Reuse KV cache across shared prompts / packed SFT prefixes
#   --port 8000                    Local HTTP port; pass --teacher-vllm-url http://127.0.0.1:8000
#
# Usage:
#   ./launch_vllm_teacher.sh
#   MODEL=Qwen/Qwen4-35B-A3B-FP8 PORT=8000 GPU_MEM_UTIL=0.65 ./launch_vllm_teacher.sh
#   ./launch_vllm_teacher.sh --max-model-len 4096 --tensor-parallel-size 1
set -euo pipefail

MODEL="${MODEL:-Qwen/Qwen4-35B-A3B-FP8}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
MAX_LOGPROBS="${MAX_LOGPROBS:-64}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.65}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"
TP_SIZE="${TP_SIZE:-1}"

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  cat <<EOF
Usage: ./launch_vllm_teacher.sh [extra vllm serve args...]

Environment overrides:
  MODEL           Teacher HF repo or local path (default: $MODEL)
  HOST            Bind host (default: $HOST)
  PORT            Bind port (default: $PORT)
  MAX_LOGPROBS    --max-logprobs value (default: $MAX_LOGPROBS)
  GPU_MEM_UTIL    --gpu-memory-utilization value (default: $GPU_MEM_UTIL)
  MAX_MODEL_LEN   --max-model-len value (default: $MAX_MODEL_LEN)
  TP_SIZE         --tensor-parallel-size value (default: $TP_SIZE)

Then point train_kd.py or run_g4.sh at it:
  python3 train_kd.py --teacher "$MODEL" --teacher-vllm-url "http://$HOST:$PORT" ...
  ./run_g4.sh --teacher "$MODEL" --teacher-vllm-url "http://$HOST:$PORT" ...
EOF
  exit 0
fi

if ! command -v vllm >/dev/null 2>&1; then
  echo "[vllm-teacher] ERROR: 'vllm' CLI not found on PATH. Install vllm first (pip install -U vllm)." >&2
  exit 1
fi

echo "[vllm-teacher] serving $MODEL on http://$HOST:$PORT (max_logprobs=$MAX_LOGPROBS, gpu_mem_util=$GPU_MEM_UTIL, max_model_len=$MAX_MODEL_LEN, tp=$TP_SIZE)"
exec vllm serve "$MODEL" \
  --host "$HOST" \
  --port "$PORT" \
  --max-logprobs "$MAX_LOGPROBS" \
  --gpu-memory-utilization "$GPU_MEM_UTIL" \
  --max-model-len "$MAX_MODEL_LEN" \
  --tensor-parallel-size "$TP_SIZE" \
  --enable-prefix-caching \
  "$@"
