#!/usr/bin/env bash
# One-command Colab G4 (RTX PRO 6000 Blackwell, 96 GB VRAM) launcher for looped-engram-50m.
# Pipeline: deps -> pull shards & eval bundle -> optional 3-way sanity ablation ->
#           Phase 2 pretrain (WSD + Muon) -> Phase 3 online logit KD (Qwen4-35B-A3B-FP8) ->
#           Stage 3 SFT (ChatML) -> 0-shot MC eval (R=2, 4, 6, 8).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
cd "$SCRIPT_DIR"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

# Configurable defaults (override via env vars or CLI flags)
CP_BASE_URL="${CP_BASE_URL:-}"
DATA_DIR="${DATA_DIR:-$SCRIPT_DIR/data/shards}"
EVAL_DIR="${EVAL_DIR:-$SCRIPT_DIR/data/eval_bundle}"
RUN_ROOT="${RUN_ROOT:-$SCRIPT_DIR/runs/g4}"
VARIANT="${VARIANT:-looped_engram_50m}"
TEACHER="${TEACHER:-Qwen/Qwen4-35B-A3B-FP8}"
TEACHER_DTYPE="${TEACHER_DTYPE:-bf16}"
TEACHER_LOGITS_DIR="${TEACHER_LOGITS_DIR:-}"
TEACHER_VLLM_URL="${TEACHER_VLLM_URL:-}"
TEACHER_VLLM_MODEL="${TEACHER_VLLM_MODEL:-}"
TEACHER_VLLM_TIMEOUT="${TEACHER_VLLM_TIMEOUT:-120}"
SEQ_LEN="${SEQ_LEN:-2048}"
BACKUP_DIR="${BACKUP_DIR:-}"
BACKUP_URL="${BACKUP_URL:-}"

ABLATION_TOKENS="${ABLATION_TOKENS:-200000000}"
PRETRAIN_TOKENS="${PRETRAIN_TOKENS:-15000000000}"
KD_TOKENS="${KD_TOKENS:-2000000000}"
SFT_TOKENS="${SFT_TOKENS:-200000000}"
PRETRAIN_BS="${PRETRAIN_BS:-}"
PRETRAIN_GA="${PRETRAIN_GA:-}"
PRETRAIN_CKPT_MODE="${PRETRAIN_CKPT_MODE:-}"
OPTIMIZER="${OPTIMIZER:-muon}"
COMPILE_OPTIMIZER="${COMPILE_OPTIMIZER:-1}"
ENGRAM_SPARSE_ADAMW="${ENGRAM_SPARSE_ADAMW:-}"
KD_BS="${KD_BS:-}"
KD_GA="${KD_GA:-}"
KD_CKPT_MODE="${KD_CKPT_MODE:-}"
KD_TEMP="${KD_TEMP:-}"
# Stage 2 KD restart LRs: near the pretrain terminal LRs (muon=2e-4 / adamw=6e-5 /
# engram=6e-5), not the old muon=1e-3 / adamw=3e-4 / engram=9e-4 shock values.
KD_LR="${KD_LR:-1e-4}"
KD_MUON_LR="${KD_MUON_LR:-3e-4}"
KD_ENGRAM_LR_MULT="${KD_ENGRAM_LR_MULT:-1.0}"
KD_Z_LOSS_WEIGHT="${KD_Z_LOSS_WEIGHT:-1e-4}"
KD_CE_CHUNK_SIZE="${KD_CE_CHUNK_SIZE:-1024}"
KD_TEACHER_CHUNK_SIZE="${KD_TEACHER_CHUNK_SIZE:-1024}"
KD_TEACHER_ATTN_IMPL="${KD_TEACHER_ATTN_IMPL:-sdpa}"
KD_MIN_LOOPS="${KD_MIN_LOOPS:-4}"
KD_MAX_LOOPS="${KD_MAX_LOOPS:-8}"
SFT_BS="${SFT_BS:-32}"
SFT_GA="${SFT_GA:-2}"
SFT_CKPT_MODE="${SFT_CKPT_MODE:-none}"
SFT_KD_BS="${SFT_KD_BS:-}"
SFT_KD_GA="${SFT_KD_GA:-}"
SFT_KD_CKPT_MODE="${SFT_KD_CKPT_MODE:-}"
SFT_CE_CHUNK_SIZE="${SFT_CE_CHUNK_SIZE:-16384}"
SFT_DEEP_SUPERVISION="${SFT_DEEP_SUPERVISION:-stochastic}"
SFT_MIN_LOOPS="${SFT_MIN_LOOPS:-4}"
SFT_MAX_LOOPS="${SFT_MAX_LOOPS:-8}"
SFT_LR="${SFT_LR:-2e-5}"
SFT_ENGRAM_LR_MULT="${SFT_ENGRAM_LR_MULT:-0.0}"
SFT_DATA="${SFT_DATA:-}"
USE_SFT_KD="${USE_SFT_KD:-0}"
EVAL_LOOPS="${EVAL_LOOPS:-2 4 6 8}"
CKPT_MODE="${CKPT_MODE:-}"
# Left empty here so the hardware preset blocks below can install their own
# default; a final fallback to "default" is applied after the presets.
COMPILE_MODE="${COMPILE_MODE:-}"
CE_BACKEND="${CE_BACKEND:-triton}"
USE_FP8="${USE_FP8:-0}"
FP8_RECIPE="${FP8_RECIPE:-auto}"
FP8_BACKEND="${FP8_BACKEND:-torchao}"
FP8_DW_MODE="${FP8_DW_MODE:-bf16}"
# Pinned torchao for --fp8 (an unpinned upgrade pulls breaking API changes
# mid-run). Override via TORCHAO_VERSION if your torch build needs a different pin.
TORCHAO_VERSION="${TORCHAO_VERSION:-0.18.0}"
USE_FP8_CE="${USE_FP8_CE:-0}"
# P1-4 (r2): explicit opt-in to pass --allow-fp8-ce-with-muon to every trainer
# stage. Default 0: with OPTIMIZER=muon (the default) --fp8-ce is force-disabled
# by the centralized resolve in optim.resolve_fp8_ce_flag unless this is set.
ALLOW_FP8_CE_MUON="${ALLOW_FP8_CE_MUON:-0}"
USE_CUDAGRAPHS="${USE_CUDAGRAPHS:-0}"
NO_FUSED_OPS="${NO_FUSED_OPS:-0}"
SEQ_WARMUP_FRAC="${SEQ_WARMUP_FRAC:-0.0}"
SDPA_BACKEND="${SDPA_BACKEND:-auto}"

SKIP_DEPS=0
SKIP_PULL=0
SKIP_ABLATION=0
SKIP_PRETRAIN=0
SKIP_KD=0
SKIP_SFT=0
SKIP_EVAL=0

usage() {
  cat <<EOF
Usage: ./run_g4.sh [options]
  --cp-base-url URL        Base URL for shards + eval_bundle.tar.gz (or set CP_BASE_URL)
  --data-dir DIR           Local shard directory (default: $DATA_DIR)
  --eval-dir DIR           Local eval bundle directory (default: $EVAL_DIR)
  --run-root DIR           Output root for runs (default: $RUN_ROOT)
  --variant NAME           Primary variant (default: $VARIANT)
  --teacher MODEL          HF teacher for KD (default: $TEACHER)
  --teacher-dtype DTYPE    bf16|fp8|int8 (default: $TEACHER_DTYPE)
  --teacher-logits-dir DIR Offline pre-extracted .logits.zst shard dir for Stage 2 KD
  --teacher-vllm-url URL   Local vLLM server URL for online KD (skips HF teacher weights)
  --teacher-vllm-model M   Model name sent to vLLM (defaults to --teacher)
  --teacher-vllm-timeout S HTTP timeout seconds for vLLM teacher (default: $TEACHER_VLLM_TIMEOUT)
  --seq-len N              Sequence length across stages (default: $SEQ_LEN)
  --pretrain-tokens N      Phase 2 token budget (default: $PRETRAIN_TOKENS)
  --kd-tokens N            Phase 3 KD token budget (default: $KD_TOKENS)
  --kd-min-loops N         Phase 3 KD min loop count (default: $KD_MIN_LOOPS)
  --kd-max-loops N         Phase 3 KD max loop count (default: $KD_MAX_LOOPS)
  --sft-tokens N           Stage 3 SFT token budget (default: $SFT_TOKENS)
  --sft-min-loops N        Stage 3 SFT min loop count (default: $SFT_MIN_LOOPS)
  --sft-max-loops N        Stage 3 SFT max loop count (default: $SFT_MAX_LOOPS)
  --sft-data PATH          Local Stage 3 SFT JSONL dataset path (optional)
  --sft-kd                 Run Stage 3 as online logit KD (train_kd.py --sft-data)
  --backup-dir DIR         Optional local/Drive checkpoint mirror dir
  --backup-url URL         Optional HTTP PUT backup URL (e.g. copyparty)
  --fp8                    Enable Blackwell FP8 linear training (torchao.float8)
  --fp8-recipe NAME        FP8 recipe: auto|tensorwise|rowwise (default: $FP8_RECIPE)
  --fp8-backend NAME       FP8 backend: torchao|native|mxfp8 (default: $FP8_BACKEND)
  --fp8-ce                 Enable FP8 for the cross-entropy / logit path
  --allow-fp8-ce-muon      Pass --allow-fp8-ce-with-muon to every trainer stage
                           (default: $ALLOW_FP8_CE_MUON; fp8-ce is force-disabled on
                           muon runs unless this is set, see #347)
  --cudagraphs             Enable static per-(shape,aux_exit) CUDA Graph capture
  --sdpa-backend NAME      SDPA backend: auto|cudnn|flash|efficient|math (default: $SDPA_BACKEND)
  --seq-warmup-frac F      Optional sequence-length warmup fraction (default: $SEQ_WARMUP_FRAC)
  --skip-deps              Skip pip/apt dependency checks
  --skip-pull              Skip downloading shards/eval bundle
  --skip-ablation          Skip 15-min 3-way sanity ablation
  --skip-pretrain          Skip Phase 2 pretraining
  --skip-kd                Skip Phase 3 online logit KD
  --skip-sft               Skip Stage 3 SFT
  --skip-eval              Skip final MC eval (R=2, 4, 6, 8)
  -h, --help               Show this help
EOF
}

require_arg() {
  if [[ "$#" -lt 2 || -z "${2:-}" ]]; then
    echo "Option $1 requires a value" >&2
    usage
    exit 1
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --cp-base-url) require_arg "$@"; CP_BASE_URL="$2"; shift 2 ;;
    --data-dir) require_arg "$@"; DATA_DIR="$2"; shift 2 ;;
    --eval-dir) require_arg "$@"; EVAL_DIR="$2"; shift 2 ;;
    --run-root) require_arg "$@"; RUN_ROOT="$2"; shift 2 ;;
    --variant) require_arg "$@"; VARIANT="$2"; shift 2 ;;
    --teacher) require_arg "$@"; TEACHER="$2"; shift 2 ;;
    --teacher-dtype) require_arg "$@"; TEACHER_DTYPE="$2"; shift 2 ;;
    --teacher-logits-dir) require_arg "$@"; TEACHER_LOGITS_DIR="$2"; shift 2 ;;
    --teacher-vllm-url) require_arg "$@"; TEACHER_VLLM_URL="$2"; shift 2 ;;
    --teacher-vllm-model) require_arg "$@"; TEACHER_VLLM_MODEL="$2"; shift 2 ;;
    --teacher-vllm-timeout) require_arg "$@"; TEACHER_VLLM_TIMEOUT="$2"; shift 2 ;;
    --seq-len) require_arg "$@"; SEQ_LEN="$2"; shift 2 ;;
    --pretrain-tokens) require_arg "$@"; PRETRAIN_TOKENS="$2"; shift 2 ;;
    --kd-tokens) require_arg "$@"; KD_TOKENS="$2"; shift 2 ;;
    --kd-min-loops) require_arg "$@"; KD_MIN_LOOPS="$2"; shift 2 ;;
    --kd-max-loops) require_arg "$@"; KD_MAX_LOOPS="$2"; shift 2 ;;
    --sft-tokens) require_arg "$@"; SFT_TOKENS="$2"; shift 2 ;;
    --sft-min-loops) require_arg "$@"; SFT_MIN_LOOPS="$2"; shift 2 ;;
    --sft-max-loops) require_arg "$@"; SFT_MAX_LOOPS="$2"; shift 2 ;;
    --sft-data) require_arg "$@"; SFT_DATA="$2"; shift 2 ;;
    --sft-kd) USE_SFT_KD=1; shift ;;
    --backup-dir) require_arg "$@"; BACKUP_DIR="$2"; shift 2 ;;
    --backup-url) require_arg "$@"; BACKUP_URL="$2"; shift 2 ;;
    --fp8) USE_FP8=1; shift ;;
    --fp8-recipe) require_arg "$@"; FP8_RECIPE="$2"; shift 2 ;;
    --fp8-backend) require_arg "$@"; FP8_BACKEND="$2"; shift 2 ;;
    --fp8-ce) USE_FP8_CE=1; shift ;;
    --allow-fp8-ce-muon) ALLOW_FP8_CE_MUON=1; shift ;;
    --cudagraphs) USE_CUDAGRAPHS=1; shift ;;
    --sdpa-backend) require_arg "$@"; SDPA_BACKEND="$2"; shift 2 ;;
    --seq-warmup-frac) require_arg "$@"; SEQ_WARMUP_FRAC="$2"; shift 2 ;;
    --skip-deps) SKIP_DEPS=1; shift ;;
    --skip-pull) SKIP_PULL=1; shift ;;
    --skip-ablation) SKIP_ABLATION=1; shift ;;
    --skip-pretrain) SKIP_PRETRAIN=1; shift ;;
    --skip-kd) SKIP_KD=1; shift ;;
    --skip-sft) SKIP_SFT=1; shift ;;
    --skip-eval) SKIP_EVAL=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage; exit 1 ;;
  esac
done

# Resolve variant-aware defaults AFTER CLI arg parsing so --variant takes effect.
IS_100M_VARIANT=0
case "$VARIANT" in
  looped_engram_100m_v2b|looped_engram_100m_v2c|looped_engram_100m_v4)
    IS_100M_VARIANT=1
    ;;
esac

# Pass 2B: sm_120 (Blackwell) GPU-aware presets. Detect VRAM and pick safe defaults
# for the two primary targets. Explicit env vars (PRETRAIN_BS, PRETRAIN_CKPT_MODE,
# RTX5090=1, G4_96GB=1) always win over auto-detection.
GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || true)"
GPU_VRAM_MB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1 || true)"
# P2-3/P2-D fix: trim whitespace, then guard against non-numeric nvidia-smi output
# before using -lt/-ge/-gt. Without this, a non-numeric GPU_VRAM_MB (e.g. "N/A",
# empty, error text, or " 32607 MiB"-style padded output) makes bash -lt fail with
# "integer expression expected" and silently skips the preset detection.
GPU_VRAM_MB="$(echo "$GPU_VRAM_MB" | tr -d '[:space:]')"
if ! [[ "$GPU_VRAM_MB" =~ ^[0-9]+$ ]]; then
  GPU_VRAM_MB=0
fi
GPU_VRAM_MB="${GPU_VRAM_MB:-0}"

IS_RTX5090=0
IS_G4_96GB=0
if [[ "${RTX5090:-0}" -eq 1 ]] || { [[ "$GPU_NAME" == *"5090"* ]] && [[ "$GPU_VRAM_MB" -lt 49152 ]] && [[ "$GPU_VRAM_MB" -gt 0 ]]; }; then
  IS_RTX5090=1
elif [[ "${G4_96GB:-0}" -eq 1 ]] || [[ "$GPU_VRAM_MB" -ge 90000 ]]; then
  IS_G4_96GB=1
fi

if [[ "$IS_100M_VARIANT" -eq 1 ]]; then
  # 100M variants (dim=768) use safer BS=32, GA=4 (same 262k tok/step) and
  # RowSparseAdamW for Engram tables unless explicitly overridden via env vars.
  # B2: 100m_v4 on G4 96 GiB defaults to ckpt=powlu (replays only down_proj instead
  # of the full FFN, saving ~68-102 ms/step while fitting the 96 GiB budget);
  # other 100M variants/cards keep ckpt=mlp. Env PRETRAIN_CKPT_MODE / CKPT_MODE wins.
  PRETRAIN_BS="${PRETRAIN_BS:-32}"
  PRETRAIN_GA="${PRETRAIN_GA:-4}"
  if [[ "${IS_G4_96GB:-0}" -eq 1 && "$VARIANT" == "looped_engram_100m_v4" ]]; then
    PRETRAIN_CKPT_MODE="${PRETRAIN_CKPT_MODE:-${CKPT_MODE:-powlu}}"
  else
    PRETRAIN_CKPT_MODE="${PRETRAIN_CKPT_MODE:-${CKPT_MODE:-mlp}}"
  fi
  ENGRAM_SPARSE_ADAMW="${ENGRAM_SPARSE_ADAMW:-1}"
elif [[ "$IS_RTX5090" -eq 1 ]]; then
  # Pass 2B preset: RTX 5090 32GB (sm_120) -> bs=16, partial-mlp activation ckpt.
  # P0-6: sparse Engram AdamW ON (was 0) -- it cuts optimizer-state VRAM on the
  # 32 GiB card (section 6 preset) at zero quality cost for wd=0 engram tables.
  PRETRAIN_BS="${PRETRAIN_BS:-16}"
  PRETRAIN_GA="${PRETRAIN_GA:-4}"
  PRETRAIN_CKPT_MODE="${PRETRAIN_CKPT_MODE:-${CKPT_MODE:-mlp}}"
  ENGRAM_SPARSE_ADAMW="${ENGRAM_SPARSE_ADAMW:-1}"
  echo "[g4] preset: RTX 5090 32GB (sm_120) -> bs=${PRETRAIN_BS}, ga=${PRETRAIN_GA}, ckpt=${PRETRAIN_CKPT_MODE}"
elif [[ "$IS_G4_96GB" -eq 1 ]]; then
  # Branch 3 preset: G4 / RTX PRO 6000 96GB (sm_120) -> bs=32, ga=2 (same 131,072
  # tokens/opt-step as bs=16 ga=4 at seq=2048), ckpt=none, sparse Engram AdamW ON
  # (pretrain + KD), and max-autotune-no-cudagraphs (Inductor template tuning
  # without cuDNN/cg trees). All env-overridable.
  PRETRAIN_BS="${PRETRAIN_BS:-32}"
  PRETRAIN_GA="${PRETRAIN_GA:-2}"
  PRETRAIN_CKPT_MODE="${PRETRAIN_CKPT_MODE:-${CKPT_MODE:-none}}"
  ENGRAM_SPARSE_ADAMW="${ENGRAM_SPARSE_ADAMW:-1}"
  COMPILE_MODE="${COMPILE_MODE:-max-autotune-no-cudagraphs}"
  echo "[g4] preset: G4 96GB (sm_120) -> bs=${PRETRAIN_BS}, ga=${PRETRAIN_GA}, ckpt=${PRETRAIN_CKPT_MODE}, compile=${COMPILE_MODE}, engram_sparse_adamw=${ENGRAM_SPARSE_ADAMW}"
else
  # P0-6: 3080-safe fallback (was PRETRAIN_BS=64 ckpt=none, which OOMs anything
  # below ~80 GiB). Small cards (e.g. RTX 3080 10 GiB) get bs=3 ckpt=none
  # (~7.2 GiB at T=2048 per the section-6 memory model); mid/unknown cards get
  # bs=8 ckpt=mlp. Sparse Engram AdamW ON to cut optimizer-state VRAM.
  if [[ "$GPU_VRAM_MB" -gt 0 && "$GPU_VRAM_MB" -lt 12288 ]]; then
    PRETRAIN_BS="${PRETRAIN_BS:-3}"
    PRETRAIN_GA="${PRETRAIN_GA:-8}"
    PRETRAIN_CKPT_MODE="${PRETRAIN_CKPT_MODE:-${CKPT_MODE:-none}}"
  else
    PRETRAIN_BS="${PRETRAIN_BS:-8}"
    PRETRAIN_GA="${PRETRAIN_GA:-4}"
    PRETRAIN_CKPT_MODE="${PRETRAIN_CKPT_MODE:-${CKPT_MODE:-mlp}}"
  fi
  ENGRAM_SPARSE_ADAMW="${ENGRAM_SPARSE_ADAMW:-1}"
fi
CKPT_MODE="${CKPT_MODE:-none}"
COMPILE_MODE="${COMPILE_MODE:-default}"

PYTHON="${PYTHON:-python3}"
PIP=("$PYTHON" -m pip)

# Persist Inductor's compiled-kernel cache across runs/leases so each fresh
# process does not pay the ~50s cold torch.compile cost again. Defaults under
# the run root's cache dir; override with TORCHINDUCTOR_CACHE_DIR if desired.
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$RUN_ROOT/cache/torchinductor}"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR"
echo "[g4] TORCHINDUCTOR_CACHE_DIR=$TORCHINDUCTOR_CACHE_DIR"

for req_script in train.py train_kd.py train_sft.py eval_mc.py; do
  if [[ ! -f "$SCRIPT_DIR/$req_script" ]]; then
    echo "[g4] ERROR: required script missing: $SCRIPT_DIR/$req_script" >&2
    exit 1
  fi
done

build_url() {
  local base_url="$1"
  local rel_path="$2"
  local path_part="${base_url%%\?*}"
  local query_part=""
  if [[ "$base_url" == *\?* ]]; then
    query_part="?${base_url#*\?}"
  fi
  printf '%s/%s%s\n' "${path_part%/}" "${rel_path#/}" "$query_part"
}

download_file() {
  local url="$1"
  local dst="$2"
  local force="${3:-0}"
  mkdir -p "$(dirname "$dst")"
  if [[ "$force" -eq 0 && -f "$dst" ]]; then
    return 0
  fi
  local tmp_name
  tmp_name="$(basename "$dst").$$.tmp"
  local tmp_dst="$(dirname "$dst")/$tmp_name"
  rm -f "$tmp_dst"
  if command -v aria2c >/dev/null 2>&1; then
    aria2c -x 8 -s 8 -k 1M --max-tries=5 --retry-wait=3 --connect-timeout=30 --timeout=60 \
      --allow-overwrite=true -d "$(dirname "$dst")" -o "$tmp_name" "$url" && mv "$tmp_dst" "$dst"
  else
    curl -fsSL --retry 5 --retry-delay 3 --connect-timeout 30 --max-time 1800 \
      "$url" -o "$tmp_dst" && mv "$tmp_dst" "$dst"
  fi
}

# 1. Verify / install dependencies
if [[ "$SKIP_DEPS" -eq 0 ]]; then
  echo "[g4] checking dependencies..."
  if ( ! command -v aria2c >/dev/null 2>&1 || ! command -v zstd >/dev/null 2>&1 ) && command -v apt-get >/dev/null 2>&1; then
    apt-get update -qq && apt-get install -y -qq aria2 zstd >/dev/null || true
  fi
  "$PYTHON" -c "import torch, datasets, numpy" 2>/dev/null || \
    "${PIP[@]}" install -q --upgrade torch datasets numpy
  # Qwen3.6 / Qwen4 FP8 teachers require transformers>=5.3.0 (+ qwen4_moe for Qwen4), accelerate, and kernels.
  "$PYTHON" -c "
import transformers
parts = [int(x) for x in transformers.__version__.split('.')[:2] if x.isdigit()]
assert len(parts) >= 2 and tuple(parts) >= (5, 3), transformers.__version__
" 2>/dev/null || "${PIP[@]}" install -q --upgrade 'transformers>=5.3.0'
  if [[ "$SKIP_KD" -eq 0 && -z "$TEACHER_VLLM_URL" && "${TEACHER,,}" == *qwen4* ]]; then
    if ! "$PYTHON" -c "from transformers.models.auto.configuration_auto import CONFIG_MAPPING; assert 'qwen4_moe' in CONFIG_MAPPING" 2>/dev/null; then
      echo "[g4] transformers lacks qwen4_moe support; upgrading transformers..."
      "${PIP[@]}" install -q --upgrade transformers || true
    fi
  fi
  "$PYTHON" -c "import accelerate, kernels" 2>/dev/null || \
    "${PIP[@]}" install -q --upgrade accelerate kernels
  "$PYTHON" -c "import liger_kernel" 2>/dev/null || \
    "${PIP[@]}" install -q liger-kernel || echo "[g4] note: liger-kernel unavailable, using built-in chunked CE"
  "$PYTHON" -c "import cut_cross_entropy" 2>/dev/null || \
    "${PIP[@]}" install -q "cut-cross-entropy @ git+https://github.com/apple/ml-cross-entropy.git" || echo "[g4] note: cut-cross-entropy unavailable, using built-in chunked CE"
  if "$PYTHON" -c "import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
    "$PYTHON" -c "import triton" 2>/dev/null || \
      "${PIP[@]}" install -q --upgrade triton || echo "[g4] note: triton unavailable"
    "$PYTHON" -c "import causal_conv1d" 2>/dev/null || \
      "${PIP[@]}" install -q causal-conv1d || echo "[g4] note: causal-conv1d unavailable"
    "$PYTHON" -c "import fla" 2>/dev/null || \
      "${PIP[@]}" install -q flash-linear-attention || echo "[g4] note: flash-linear-attention unavailable"
    if [[ "$USE_FP8" -eq 1 ]]; then
      "$PYTHON" -c "import torchao" 2>/dev/null || \
        "${PIP[@]}" install -q "torchao==${TORCHAO_VERSION}" || echo "[g4] note: torchao==${TORCHAO_VERSION} unavailable for --fp8"
    fi
  fi
  "$PYTHON" -c "import torch, transformers, accelerate, kernels; print('[g4] torch', torch.__version__, 'transformers', transformers.__version__, 'accelerate', accelerate.__version__, 'cuda:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"
fi

# 2. Pull pre-tokenized shards & eval bundle from CP_BASE_URL
if [[ "$SKIP_PULL" -eq 0 && -n "$CP_BASE_URL" ]]; then
  mkdir -p "$DATA_DIR" "$EVAL_DIR"

  echo "[g4] pulling manifest.json from ${CP_BASE_URL%%\?*} ..."
  download_file "$(build_url "$CP_BASE_URL" "manifest.json")" "$DATA_DIR/manifest.json" 1

  echo "[g4] pulling shard files listed in manifest.json ..."
  SHARD_LIST="$("$PYTHON" - "$DATA_DIR/manifest.json" <<'PY'
import json, sys
data = json.load(open(sys.argv[1], encoding="utf-8"))
entries = []
def add_item(item):
    if isinstance(item, str):
        entries.append((item, ""))
    elif isinstance(item, dict):
        fp = item.get("path") or item.get("file") or item.get("filename") or item.get("name")
        if fp:
            entries.append((str(fp), str(item.get("sha256") or "")))
if "sources" in data and isinstance(data["sources"], list):
    for s in data["sources"]:
        for item in s.get("shards", s.get("files", [])):
            add_item(item)
    for item in data.get("val_shards", data.get("val", [])):
        add_item(item)
elif "shards" in data and isinstance(data["shards"], list):
    for item in data["shards"]:
        add_item(item)
elif "train" in data:
    for item in list(data.get("train", [])) + list(data.get("val", [])):
        add_item(item)
seen = set()
for fp, sha in entries:
    if fp not in seen:
        seen.add(fp)
        print(f"{fp}\t{sha}")
PY
)"
  while IFS=$'\t' read -r rel sha; do
    [[ -z "$rel" ]] && continue
    if [[ "$rel" == *.bin.zst ]]; then
      bin_rel="${rel%.zst}"
      if [[ -f "$DATA_DIR/$bin_rel" ]]; then
        continue
      fi
      download_file "$(build_url "$CP_BASE_URL" "$rel")" "$DATA_DIR/$rel" 0
      if [[ -n "$sha" ]] && command -v sha256sum >/dev/null 2>&1; then
        got="$(sha256sum "$DATA_DIR/$rel" | awk '{print $1}')"
        if [[ "$got" != "$sha" ]]; then
          echo "[g4] sha256 mismatch for $rel (expected $sha, got $got)" >&2
          rm -f "$DATA_DIR/$rel"
          exit 1
        fi
      fi
      if ! command -v zstd >/dev/null 2>&1; then
        echo "[g4] ERROR: zstd is required to decompress $rel (install zstd or omit --skip-deps)" >&2
        exit 1
      fi
      echo "[g4] decompressing $rel -> $bin_rel ..."
      zstd -d -f --no-progress "$DATA_DIR/$rel" -o "$DATA_DIR/$bin_rel.tmp"
      mv "$DATA_DIR/$bin_rel.tmp" "$DATA_DIR/$bin_rel"
      rm -f "$DATA_DIR/$rel"
    else
      download_file "$(build_url "$CP_BASE_URL" "$rel")" "$DATA_DIR/$rel" 0
      if [[ -n "$sha" ]] && command -v sha256sum >/dev/null 2>&1; then
        got="$(sha256sum "$DATA_DIR/$rel" | awk '{print $1}')"
        if [[ "$got" != "$sha" ]]; then
          echo "[g4] sha256 mismatch for $rel (expected $sha, got $got)" >&2
          rm -f "$DATA_DIR/$rel"
          exit 1
        fi
      fi
    fi
  done <<< "$SHARD_LIST"

  echo "[g4] pulling eval_bundle.tar.gz ..."
  download_file "$(build_url "$CP_BASE_URL" "eval_bundle.tar.gz")" "$EVAL_DIR/eval_bundle.tar.gz"
  EVAL_SHA="$("$PYTHON" - "$DATA_DIR/manifest.json" <<'PY'
import json, sys
data = json.load(open(sys.argv[1], encoding="utf-8"))
eb = data.get("eval_bundle")
print(eb.get("sha256", "") if isinstance(eb, dict) else "")
PY
)"
  if [[ -n "$EVAL_SHA" ]] && command -v sha256sum >/dev/null 2>&1; then
    got="$(sha256sum "$EVAL_DIR/eval_bundle.tar.gz" | awk '{print $1}')"
    if [[ "$got" != "$EVAL_SHA" ]]; then
      echo "[g4] sha256 mismatch for eval_bundle.tar.gz (expected $EVAL_SHA, got $got)" >&2
      rm -f "$EVAL_DIR/eval_bundle.tar.gz"
      exit 1
    fi
  fi
  if [[ ! -f "$EVAL_DIR/.extracted" ]]; then
    tar --no-same-owner --no-same-permissions -xzf "$EVAL_DIR/eval_bundle.tar.gz" -C "$EVAL_DIR"
    touch "$EVAL_DIR/.extracted"
  fi
fi

DATA_ARGS=()
if [[ -f "$DATA_DIR/manifest.json" ]] || compgen -G "$DATA_DIR/*.bin" >/dev/null 2>&1; then
  DATA_ARGS=(--data-path "$DATA_DIR")
fi

stage_backup_args() {
  local stage="$1"
  STAGE_BACKUP_ARGS=()
  if [[ -n "$BACKUP_DIR" ]]; then
    STAGE_BACKUP_ARGS+=(--backup-dir "${BACKUP_DIR%/}/${stage}")
  fi
  if [[ -n "$BACKUP_URL" ]]; then
    local url_base="${BACKUP_URL%%\?*}"
    local url_query=""
    if [[ "$BACKUP_URL" == *\?* ]]; then
      url_query="?${BACKUP_URL#*\?}"
    fi
    STAGE_BACKUP_ARGS+=(--backup-url "${url_base%/}/${stage}${url_query}")
  fi
}

# Branch 3: train.py / train_kd.py / train_sft.py all accept `--fp8-recipe auto`
# and resolve it via fp8_utils.recommend_fp8_recipe (rowwise for looped R>1 models),
# so the launcher passes the recipe through unchanged instead of pre-resolving it
# by variant name (the old Pass-2B case statement).
FP8_ARGS=()
if [[ "$USE_FP8" -eq 1 ]]; then
  FP8_ARGS=(--fp8 --fp8-recipe "$FP8_RECIPE")
fi
# P0-2: backend + dW mode travel in a SEPARATE array so the FP8_ARGS line above
# stays byte-identical (source-checked by tests/test_kopt_train_io_v5.py).
FP8_BACKEND_ARGS=()
if [[ "$USE_FP8" -eq 1 ]]; then
  FP8_BACKEND_ARGS=(--fp8-backend "$FP8_BACKEND" --fp8-dw-mode "$FP8_DW_MODE")
fi
# --fp8-ce is parsed by train.py, train_kd.py, train_sft.py and train_grpo.py;
# pass it to every stage. P1-4 (r2): all four trainers now resolve fp8_ce through
# the same centralized helper (optim.resolve_fp8_ce_flag), which force-disables
# it on muon runs unless --allow-fp8-ce-with-muon is passed -- so ALLOW_FP8_CE_MUON
# must travel with FP8_CE_ARGS or the flag would be silently inert on the default
# OPTIMIZER=muon.
FP8_CE_ARGS=()
if [[ "$USE_FP8_CE" -eq 1 ]]; then
  FP8_CE_ARGS=(--fp8-ce)
  if [[ "$ALLOW_FP8_CE_MUON" -eq 1 ]]; then
    FP8_CE_ARGS+=(--allow-fp8-ce-with-muon)
  elif [[ "$OPTIMIZER" == "muon" ]]; then
    echo "[g4] warning: --fp8-ce with OPTIMIZER=muon is force-disabled by the trainers"
    echo "[g4]          unless ALLOW_FP8_CE_MUON=1 (or --allow-fp8-ce-muon) is set (#347)."
  fi
fi

# Pass 2B: when --cudagraphs is enabled together with max-autotune, step down to
# max-autotune-no-cudagraphs so Inductor's own cudagraph trees do not fight the
# launcher's static per-(shape,aux_exit) CUDA Graph capture.
if [[ "$USE_CUDAGRAPHS" -eq 1 && "$COMPILE_MODE" == "max-autotune" ]]; then
  COMPILE_MODE="max-autotune-no-cudagraphs"
  echo "[g4] cudagraphs enabled: compile-mode max-autotune -> max-autotune-no-cudagraphs"
fi

SDPA_ARGS=()
if [[ "$SDPA_BACKEND" != "auto" ]]; then
  SDPA_ARGS=(--sdpa-backend "$SDPA_BACKEND")
fi

FUSED_OPS_ARGS=()
if [[ "$NO_FUSED_OPS" -eq 1 ]]; then
  FUSED_OPS_ARGS=(--no-fused-ops)
fi

TEACHER_VLLM_ARGS=()
if [[ -n "$TEACHER_VLLM_URL" ]]; then
  TEACHER_VLLM_ARGS=(--teacher-vllm-url "$TEACHER_VLLM_URL" --teacher-vllm-timeout "$TEACHER_VLLM_TIMEOUT")
  if [[ -n "$TEACHER_VLLM_MODEL" ]]; then
    TEACHER_VLLM_ARGS+=(--teacher-vllm-model "$TEACHER_VLLM_MODEL")
  fi
fi

TEACHER_LOGITS_ARGS=()
if [[ -n "$TEACHER_LOGITS_DIR" ]]; then
  TEACHER_LOGITS_ARGS=(--teacher-logits-dir "$TEACHER_LOGITS_DIR")
  # Offline logit shards have 0 GiB teacher VRAM and exact tail_bucket requires T=1.0.
  # P0-6: KD_BS=32 only fits the 96 GiB G4; scale down for smaller cards.
  if [[ "$IS_G4_96GB" -eq 1 ]]; then
    KD_BS="${KD_BS:-32}"
    KD_GA="${KD_GA:-2}"
    KD_CKPT_MODE="${KD_CKPT_MODE:-none}"
  elif [[ "$IS_RTX5090" -eq 1 ]]; then
    KD_BS="${KD_BS:-16}"
    KD_GA="${KD_GA:-4}"
    KD_CKPT_MODE="${KD_CKPT_MODE:-mlp}"
  else
    KD_BS="${KD_BS:-8}"
    KD_GA="${KD_GA:-8}"
    KD_CKPT_MODE="${KD_CKPT_MODE:-mlp}"
  fi
  KD_TEMP="${KD_TEMP:-1.0}"
else
  KD_BS="${KD_BS:-8}"
  KD_GA="${KD_GA:-8}"
  KD_CKPT_MODE="${KD_CKPT_MODE:-mlp}"
  KD_TEMP="${KD_TEMP:-2.0}"
fi

# SFT online logit KD runs live teacher inference (HF or vLLM), not offline shards:
# default safely to KD_BS/KD_GA/KD_CKPT_MODE (or online-safe 8/8/mlp if Stage 2 used offline
# shards without vLLM) unless explicitly overridden via SFT_KD_BS/SFT_KD_GA/SFT_KD_CKPT_MODE.
if [[ -n "$TEACHER_LOGITS_DIR" && -z "$TEACHER_VLLM_URL" ]]; then
  SFT_KD_BS="${SFT_KD_BS:-8}"
  SFT_KD_GA="${SFT_KD_GA:-8}"
  SFT_KD_CKPT_MODE="${SFT_KD_CKPT_MODE:-mlp}"
else
  SFT_KD_BS="${SFT_KD_BS:-$KD_BS}"
  SFT_KD_GA="${SFT_KD_GA:-$KD_GA}"
  SFT_KD_CKPT_MODE="${SFT_KD_CKPT_MODE:-$KD_CKPT_MODE}"
fi

OPT_EXTRA_ARGS=()
if [[ "$OPTIMIZER" == "muon" && "$COMPILE_OPTIMIZER" -eq 1 ]]; then
  OPT_EXTRA_ARGS+=(--compile-optimizer)
fi

ENGRAM_SPARSE_ARGS=()
if [[ "$ENGRAM_SPARSE_ADAMW" -eq 1 ]]; then
  ENGRAM_SPARSE_ARGS=(--engram-sparse-adamw)
fi

EXTRA_TRAIN_ARGS=()
if [[ "$USE_CUDAGRAPHS" -eq 1 ]]; then
  EXTRA_TRAIN_ARGS+=(--cudagraphs)
fi
if [[ "$NO_FUSED_OPS" -eq 1 ]]; then
  EXTRA_TRAIN_ARGS+=(--no-fused-ops)
fi
if [[ "$SEQ_WARMUP_FRAC" != "0" && "$SEQ_WARMUP_FRAC" != "0.0" ]]; then
  EXTRA_TRAIN_ARGS+=(--seq-warmup-frac "$SEQ_WARMUP_FRAC")
fi

# 3. Optional 15-min 3-way sanity ablation
if [[ "$SKIP_ABLATION" -eq 0 ]]; then
  echo "[g4] running 3-way sanity ablation ($ABLATION_TOKENS tokens each)..."
  for v in plain_50m looped_50m looped_engram_50m; do
    stage_backup_args "ablation/$v"
    "$PYTHON" train.py \
      --variant "$v" \
      --out-dir "$RUN_ROOT/ablation/$v" \
      --optimizer "$OPTIMIZER" \
      --lr-schedule wsd \
      --muon-lr 2e-3 \
      --muon-wd 0.03 \
      --max-tokens "$ABLATION_TOKENS" \
      --seq-len "$SEQ_LEN" \
      --batch-size "$PRETRAIN_BS" \
      --grad-accum 2 \
      --dtype bf16 \
      --grad-checkpoint-mode "$PRETRAIN_CKPT_MODE" \
      --compile-mode "$COMPILE_MODE" \
      --ce-backend "$CE_BACKEND" \
      --deep-supervision stochastic \
      --ce-chunk-size 16384 \
      --keep-last-ckpts 3 \
      --resume auto \
      ${OPT_EXTRA_ARGS[@]+"${OPT_EXTRA_ARGS[@]}"} \
      ${ENGRAM_SPARSE_ARGS[@]+"${ENGRAM_SPARSE_ARGS[@]}"} \
      ${FP8_ARGS[@]+"${FP8_ARGS[@]}"} \
    ${FP8_BACKEND_ARGS[@]+"${FP8_BACKEND_ARGS[@]}"} \
      ${FP8_CE_ARGS[@]+"${FP8_CE_ARGS[@]}"} \
      ${SDPA_ARGS[@]+"${SDPA_ARGS[@]}"} \
      ${EXTRA_TRAIN_ARGS[@]+"${EXTRA_TRAIN_ARGS[@]}"} \
      ${DATA_ARGS[@]+"${DATA_ARGS[@]}"} \
      ${STAGE_BACKUP_ARGS[@]+"${STAGE_BACKUP_ARGS[@]}"}
  done
fi

# 4. Phase 2 full pretraining (15B-20B tokens, WSD + Muon)
PRETRAIN_DIR="$RUN_ROOT/pretrain/$VARIANT"
if [[ "$SKIP_PRETRAIN" -eq 0 ]]; then
  echo "[g4] running Phase 2 pretraining ($VARIANT, $PRETRAIN_TOKENS tokens, bs=$PRETRAIN_BS, ga=$PRETRAIN_GA, ckpt=$PRETRAIN_CKPT_MODE)..."
  stage_backup_args "pretrain"
  "$PYTHON" train.py \
    --variant "$VARIANT" \
    --out-dir "$PRETRAIN_DIR" \
    --optimizer "$OPTIMIZER" \
    --lr-schedule wsd \
    --lr 6e-4 \
    --muon-lr 2e-3 \
    --muon-wd 0.03 \
    --max-tokens "$PRETRAIN_TOKENS" \
    --seq-len "$SEQ_LEN" \
    --batch-size "$PRETRAIN_BS" \
    --grad-accum "$PRETRAIN_GA" \
    --dtype bf16 \
    --grad-checkpoint-mode "$PRETRAIN_CKPT_MODE" \
    --compile-mode "$COMPILE_MODE" \
    --ce-backend "$CE_BACKEND" \
    --deep-supervision stochastic \
    --ce-chunk-size 16384 \
    --eval-every 500 \
    --save-every 500 \
    --keep-last-ckpts 3 \
    --resume auto \
    ${OPT_EXTRA_ARGS[@]+"${OPT_EXTRA_ARGS[@]}"} \
    ${ENGRAM_SPARSE_ARGS[@]+"${ENGRAM_SPARSE_ARGS[@]}"} \
    ${FP8_ARGS[@]+"${FP8_ARGS[@]}"} \
    ${FP8_BACKEND_ARGS[@]+"${FP8_BACKEND_ARGS[@]}"} \
    ${FP8_CE_ARGS[@]+"${FP8_CE_ARGS[@]}"} \
    ${SDPA_ARGS[@]+"${SDPA_ARGS[@]}"} \
    ${EXTRA_TRAIN_ARGS[@]+"${EXTRA_TRAIN_ARGS[@]}"} \
    ${DATA_ARGS[@]+"${DATA_ARGS[@]}"} \
    ${STAGE_BACKUP_ARGS[@]+"${STAGE_BACKUP_ARGS[@]}"}
fi

# Branch Stage 2 KD from end of WSD stable phase if available, else final pretrain ckpt
KD_START_CKPT="$PRETRAIN_DIR/ckpt_stable_end.pt"
if [[ ! -f "$KD_START_CKPT" ]]; then
  KD_START_CKPT="$PRETRAIN_DIR/ckpt_final.pt"
fi

# 5. Phase 3 online logit KD from Qwen4 / Qwen3.6
KD_DIR="$RUN_ROOT/kd/$VARIANT"
if [[ "$SKIP_KD" -eq 0 ]]; then
  if [[ ! -f "$KD_START_CKPT" ]]; then
    echo "[g4] ERROR: KD student checkpoint not found: $KD_START_CKPT" >&2
    exit 1
  fi
  if [[ -z "$TEACHER_LOGITS_DIR" && -z "$TEACHER_VLLM_URL" ]]; then
    if [[ "${TEACHER,,}" == *qwen4* ]]; then
      if ! "$PYTHON" -c "from transformers.models.auto.configuration_auto import CONFIG_MAPPING; assert 'qwen4_moe' in CONFIG_MAPPING" 2>/dev/null; then
        echo "[g4] WARNING: installed transformers lacks 'qwen4_moe' in CONFIG_MAPPING; proceeding with trust_remote_code/dense fallback for $TEACHER." >&2
      fi
    fi
  fi
  echo "[g4] running Phase 3 logit KD from $TEACHER${TEACHER_LOGITS_DIR:+ offline shards $TEACHER_LOGITS_DIR}${TEACHER_VLLM_URL:+ via vLLM $TEACHER_VLLM_URL} ($KD_TOKENS tokens, loops=$KD_MIN_LOOPS..$KD_MAX_LOOPS, seq_len=$SEQ_LEN)..."
  stage_backup_args "kd"
  "$PYTHON" train_kd.py \
    --student-ckpt "$KD_START_CKPT" \
    --teacher "$TEACHER" \
    --teacher-dtype "$TEACHER_DTYPE" \
    --out-dir "$KD_DIR" \
    --optimizer "$OPTIMIZER" \
    --lr-schedule cosine \
    --lr "$KD_LR" \
    --muon-lr "$KD_MUON_LR" \
    --muon-wd 0.03 \
    --engram-lr-mult "$KD_ENGRAM_LR_MULT" \
    --z-loss-weight "$KD_Z_LOSS_WEIGHT" \
    --top-k 64 \
    --temperature "$KD_TEMP" \
    --alpha 0.7 \
    --min-loops "$KD_MIN_LOOPS" \
    --max-loops "$KD_MAX_LOOPS" \
    --max-tokens "$KD_TOKENS" \
    --seq-len "$SEQ_LEN" \
    --batch-size "$KD_BS" \
    --grad-accum "$KD_GA" \
    --dtype bf16 \
    --grad-checkpoint-mode "$KD_CKPT_MODE" \
    --compile-mode "$COMPILE_MODE" \
    --ce-backend "$CE_BACKEND" \
    --ce-chunk-size "$KD_CE_CHUNK_SIZE" \
    --teacher-chunk-size "$KD_TEACHER_CHUNK_SIZE" \
    --teacher-attn-impl "$KD_TEACHER_ATTN_IMPL" \
    --eval-every 250 \
    --save-every 250 \
    --keep-last-ckpts 3 \
    --resume auto \
    ${OPT_EXTRA_ARGS[@]+"${OPT_EXTRA_ARGS[@]}"} \
    ${ENGRAM_SPARSE_ARGS[@]+"${ENGRAM_SPARSE_ARGS[@]}"} \
    ${TEACHER_LOGITS_ARGS[@]+"${TEACHER_LOGITS_ARGS[@]}"} \
    ${TEACHER_VLLM_ARGS[@]+"${TEACHER_VLLM_ARGS[@]}"} \
    ${FUSED_OPS_ARGS[@]+"${FUSED_OPS_ARGS[@]}"} \
    ${FP8_ARGS[@]+"${FP8_ARGS[@]}"} \
    ${FP8_BACKEND_ARGS[@]+"${FP8_BACKEND_ARGS[@]}"} \
    ${FP8_CE_ARGS[@]+"${FP8_CE_ARGS[@]}"} \
    ${SDPA_ARGS[@]+"${SDPA_ARGS[@]}"} \
    ${DATA_ARGS[@]+"${DATA_ARGS[@]}"} \
    ${STAGE_BACKUP_ARGS[@]+"${STAGE_BACKUP_ARGS[@]}"}
fi

SFT_START_CKPT="$KD_DIR/ckpt_final.pt"
if [[ ! -f "$SFT_START_CKPT" ]]; then
  SFT_START_CKPT="$PRETRAIN_DIR/ckpt_final.pt"
fi

# 6. Stage 3 SFT (Qwen ChatML + assistant-only masking + packing; optional online logit KD)
SFT_DIR="$RUN_ROOT/sft/$VARIANT"
if [[ "$SKIP_SFT" -eq 0 ]]; then
  if [[ ! -f "$SFT_START_CKPT" ]]; then
    echo "[g4] ERROR: SFT start checkpoint not found: $SFT_START_CKPT" >&2
    exit 1
  fi
  stage_backup_args "sft"
  if [[ "$USE_SFT_KD" -eq 1 ]]; then
    if [[ -z "$SFT_DATA" ]]; then
      echo "[g4] ERROR: --sft-kd requires --sft-data PATH (or SFT_DATA env var)" >&2
      exit 1
    fi
    echo "[g4] running Stage 3 SFT online logit KD from $TEACHER${TEACHER_VLLM_URL:+ via vLLM $TEACHER_VLLM_URL} ($SFT_TOKENS tokens, loops=$SFT_MIN_LOOPS..$SFT_MAX_LOOPS, bs=$SFT_KD_BS, ga=$SFT_KD_GA, ckpt=$SFT_KD_CKPT_MODE, data=$SFT_DATA)..."
    "$PYTHON" train_kd.py \
      --student-ckpt "$SFT_START_CKPT" \
      --teacher "$TEACHER" \
      --teacher-dtype "$TEACHER_DTYPE" \
      --sft-data "$SFT_DATA" \
      --sft-assistant-only \
      --out-dir "$SFT_DIR" \
      --optimizer adamw \
      --lr-schedule cosine \
      --lr "$SFT_LR" \
      --engram-lr-mult "$SFT_ENGRAM_LR_MULT" \
      --top-k 64 \
      --temperature 2.0 \
      --alpha 0.7 \
      --min-loops "$SFT_MIN_LOOPS" \
      --max-loops "$SFT_MAX_LOOPS" \
      --max-tokens "$SFT_TOKENS" \
      --seq-len "$SEQ_LEN" \
      --batch-size "$SFT_KD_BS" \
      --grad-accum "$SFT_KD_GA" \
      --dtype bf16 \
      --grad-checkpoint-mode "$SFT_KD_CKPT_MODE" \
      --compile-mode "$COMPILE_MODE" \
      --ce-backend "$CE_BACKEND" \
      --ce-chunk-size "$KD_CE_CHUNK_SIZE" \
      --teacher-chunk-size "$KD_TEACHER_CHUNK_SIZE" \
      --teacher-attn-impl "$KD_TEACHER_ATTN_IMPL" \
      --eval-every 0 \
      --save-every 200 \
      --keep-last-ckpts 3 \
      --resume auto \
      ${TEACHER_VLLM_ARGS[@]+"${TEACHER_VLLM_ARGS[@]}"} \
      ${FUSED_OPS_ARGS[@]+"${FUSED_OPS_ARGS[@]}"} \
      ${FP8_ARGS[@]+"${FP8_ARGS[@]}"} \
    ${FP8_BACKEND_ARGS[@]+"${FP8_BACKEND_ARGS[@]}"} \
    ${FP8_CE_ARGS[@]+"${FP8_CE_ARGS[@]}"} \
      ${SDPA_ARGS[@]+"${SDPA_ARGS[@]}"} \
      ${STAGE_BACKUP_ARGS[@]+"${STAGE_BACKUP_ARGS[@]}"}
  else
    SFT_DATA_ARGS=()
    if [[ -n "$SFT_DATA" ]]; then
      SFT_DATA_ARGS=(--sft-data "$SFT_DATA")
    fi
    echo "[g4] running Stage 3 SFT ($SFT_TOKENS tokens, loops=$SFT_MIN_LOOPS..$SFT_MAX_LOOPS)..."
    "$PYTHON" train_sft.py \
      --ckpt "$SFT_START_CKPT" \
      --out-dir "$SFT_DIR" \
      --optimizer adamw \
      --lr-schedule cosine \
      --lr "$SFT_LR" \
      --engram-lr-mult "$SFT_ENGRAM_LR_MULT" \
      --min-loops "$SFT_MIN_LOOPS" \
      --max-loops "$SFT_MAX_LOOPS" \
      --max-tokens "$SFT_TOKENS" \
      --seq-len "$SEQ_LEN" \
      --batch-size "$SFT_BS" \
      --grad-accum "$SFT_GA" \
      --dtype bf16 \
      --grad-checkpoint-mode "$SFT_CKPT_MODE" \
      --compile-mode "$COMPILE_MODE" \
      --ce-backend "$CE_BACKEND" \
      --ce-chunk-size "$SFT_CE_CHUNK_SIZE" \
      --deep-supervision "$SFT_DEEP_SUPERVISION" \
      --save-every 200 \
      --keep-last-ckpts 3 \
      --resume auto \
      ${SFT_DATA_ARGS[@]+"${SFT_DATA_ARGS[@]}"} \
      ${FUSED_OPS_ARGS[@]+"${FUSED_OPS_ARGS[@]}"} \
      ${FP8_ARGS[@]+"${FP8_ARGS[@]}"} \
    ${FP8_BACKEND_ARGS[@]+"${FP8_BACKEND_ARGS[@]}"} \
    ${FP8_CE_ARGS[@]+"${FP8_CE_ARGS[@]}"} \
      ${SDPA_ARGS[@]+"${SDPA_ARGS[@]}"} \
      ${STAGE_BACKUP_ARGS[@]+"${STAGE_BACKUP_ARGS[@]}"}
  fi
fi

EVAL_CKPT="$SFT_DIR/ckpt_final.pt"
if [[ ! -f "$EVAL_CKPT" ]]; then
  EVAL_CKPT="$SFT_START_CKPT"
fi

# 7. Final 0-shot MC eval at R=2, 4, 6, 8
if [[ "$SKIP_EVAL" -eq 0 ]]; then
  if [[ ! -f "$EVAL_CKPT" ]]; then
    echo "[g4] ERROR: evaluation checkpoint not found: $EVAL_CKPT" >&2
    exit 1
  fi
  BUNDLE_ARGS=()
  if [[ -f "$EVAL_DIR/hellaswag.jsonl" ]]; then
    BUNDLE_ARGS=(--bundle-dir "$EVAL_DIR")
  fi
  mkdir -p "$RUN_ROOT/eval"
  for r in $EVAL_LOOPS; do
    echo "[g4] evaluating $EVAL_CKPT at R=$r ..."
    "$PYTHON" eval_mc.py \
      --checkpoint "$EVAL_CKPT" \
      --num-loops "$r" \
      --dtype bf16 \
      --out-json "$RUN_ROOT/eval/${VARIANT}_r${r}.json" \
      ${BUNDLE_ARGS[@]+"${BUNDLE_ARGS[@]}"}
  done
fi

echo "[g4] pipeline complete."
