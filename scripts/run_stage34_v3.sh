#!/usr/bin/env bash
# Stage 3 -> Stage 4 RL pipeline (v3) for Colab G4.
#
# Flow: data prep (3a/3b) -> Stage 3a SFT -> Stage 3b SFT -> pre-RL hard gate ->
#       optional on-policy GKD (reverse-KL/JSD) -> Stage 4 GRPO -> final eval +
#       WiSE-FT sweep.
#
# FLAG PROVENANCE (this script targets the MERGED branch where patch-core,
# patch-data-sft and patch-rl-eval are combined; every flag below was verified
# against the owning worktree's argparse):
#   train_sft.py ........... --embed-lr-mult / --engram-ple-lr-mult come from the
#                            patch-data-sft branch; --engram-lr-mult/--grad-accum/
#                            --loop-schedule/--min-loops/--max-loops are shared.
#   prepare_stage3_sft.py .. --math-format / --raw-text-replay-frac /
#                            --mc-replay-frac / --raw-text-files / --mc-replay-files
#                            come from the patch-data-sft branch.
#   train_kd.py ............ --on-policy-gkd / --gkd-* / --kl-mode come from the
#                            patch-core branch.
#   train_grpo.py, eval_reasoning.py, eval_mc.py, eval_chat_smoke.py,
#   scripts/merge_wise_ft.py, scripts/generate_rft_rollouts.py ... this branch.
#
# Usage:
#   bash scripts/run_stage34_v3.sh \
#     --variant looped_engram_50m_v4 \
#     --stage2-ckpt /path/to/stage2_kd/ckpt_final.pt \
#     --data-dir /path/to/stage3_data \
#     --work-root runs/stage34_v3 \
#     [--skip-prep] [--skip-3a] [--skip-3b] [--enable-gkd] [--dry-run]
#
# Defaults (overridable via env): see "KNOBS" below.
set -euo pipefail

# ----------------------------- KNOBS (env-overridable) -----------------------------
_BATCH_SIZE_SET="${BATCH_SIZE+1}"
_GRAD_ACCUM_SET="${GRAD_ACCUM+1}"
_SFT_PACK_SET="${SFT_PACK+1}"
_SFT_USE_EOT_DOC_MASK_SET="${SFT_USE_EOT_DOC_MASK+1}"
_SFT_GRAD_CKPT_MODE_SET="${SFT_GRAD_CKPT_MODE+1}"
_S3C_GRAD_CKPT_MODE_SET="${S3C_GRAD_CKPT_MODE+1}"
VARIANT="${VARIANT:-looped_engram_50m_v4}"
STAGE2_CKPT="${STAGE2_CKPT:-}"          # required unless --skip-3a
DATA_DIR="${DATA_DIR:-}"                # dir containing/ receiving stage3a.jsonl / stage3b.jsonl
WORK_ROOT="${WORK_ROOT:-runs/stage34_v3}"
PY="${PY:-python3}"
SEQ_LEN="${SEQ_LEN:-2048}"
BATCH_SIZE="${BATCH_SIZE:-4}"
GRAD_ACCUM="${GRAD_ACCUM:-32}"
DTYPE="${DTYPE:-bf16}"
# v5 packed doc-masked + tail_loop SFT knobs (auto-enabled for *_v5* variants
# after CLI arg parsing below; env-overridable for any variant).
SFT_PACK="${SFT_PACK:-}"
SFT_USE_EOT_DOC_MASK="${SFT_USE_EOT_DOC_MASK:-}"
SFT_GRAD_CKPT_MODE="${SFT_GRAD_CKPT_MODE:-}"
SFT_CKPT_TRIGGER_R="${SFT_CKPT_TRIGGER_R:-4}"
SFT_CKPT_FROM_LOOP="${SFT_CKPT_FROM_LOOP:-3}"
S3A_ENGRAM_UNI_LR_MULT="${S3A_ENGRAM_UNI_LR_MULT:-}"
S3B_ENGRAM_UNI_LR_MULT="${S3B_ENGRAM_UNI_LR_MULT:-}"

# ---- data prep (prepare_stage3_sft.py; patch-data-sft flags) ----
PREP_DATA="${PREP_DATA:-1}"
S3A_RAW_FRAC="${S3A_RAW_FRAC:-0.25}"    # raw-text replay fraction for 3a
S3A_MC_FRAC="${S3A_MC_FRAC:-0.05}"      # MC replay fraction for 3a
S3B_MATH_FORMAT="${S3B_MATH_FORMAT:-plain}"   # unified plain `#### N` arithmetic curriculum
S3B_3A_REPLAY_FRAC="${S3B_3A_REPLAY_FRAC:-0.35}"  # 30-40% stage3a replay in 3b
S3B_RAW_FRAC="${S3B_RAW_FRAC:-0.25}"
S3B_MC_FRAC="${S3B_MC_FRAC:-0.05}"
RAW_TEXT_FILES="${RAW_TEXT_FILES:-}"    # comma-separated raw-text replay files
MC_REPLAY_FILES="${MC_REPLAY_FILES:-}"  # comma-separated MC replay files

# ---- Stage 3a SFT: clean chat + raw/MC replay, low LR ----
S3A_MAX_TOKENS="${S3A_MAX_TOKENS:-22000000}"   # 20-25M tok
S3A_LR="${S3A_LR:-5e-6}"
S3A_MIN_LOOPS="${S3A_MIN_LOOPS:-4}"
S3A_MAX_LOOPS="${S3A_MAX_LOOPS:-8}"
S3A_LOOP_SCHEDULE="${S3A_LOOP_SCHEDULE:-uniform}"
S3A_EMBED_LR_MULT="${S3A_EMBED_LR_MULT:-0.15}"
S3A_ENGRAM_LR_MULT="${S3A_ENGRAM_LR_MULT:-0.0}"
S3A_ENGRAM_PLE_LR_MULT="${S3A_ENGRAM_PLE_LR_MULT:-0.1}"
SFT_SAVE_EVERY="${SFT_SAVE_EVERY:-25}"
SFT_KEEP_LAST_CKPTS="${SFT_KEEP_LAST_CKPTS:-8}"
EVAL_CACHE_DIR="${EVAL_CACHE_DIR:-}"

# ---- Stage 3b SFT: plain `#### N` arithmetic + 30-40% replay, uniform loops ----
S3B_MAX_TOKENS="${S3B_MAX_TOKENS:-20000000}"   # 20M tok
S3B_LR="${S3B_LR:-3e-6}"
S3B_MIN_LOOPS="${S3B_MIN_LOOPS:-4}"
S3B_MAX_LOOPS="${S3B_MAX_LOOPS:-8}"
S3B_LOOP_SCHEDULE="${S3B_LOOP_SCHEDULE:-uniform}"
S3B_EMBED_LR_MULT="${S3B_EMBED_LR_MULT:-0.15}"
S3B_ENGRAM_LR_MULT="${S3B_ENGRAM_LR_MULT:-0.0}"
S3B_ENGRAM_PLE_LR_MULT="${S3B_ENGRAM_PLE_LR_MULT:-0.1}"

# ---- pre-RL hard gate thresholds ----
GATE_CHAT_SMOKE="${GATE_CHAT_SMOKE:-1}"        # run eval_chat_smoke.py --gate
GATE_CHAT_MAX_NEW_TOKENS="${GATE_CHAT_MAX_NEW_TOKENS:-384}"
GATE_CHAT_MAX_TRUNCATED_FRAC="${GATE_CHAT_MAX_TRUNCATED_FRAC:-0.0}"
GATE_CHAT_MAX_REP_LOOPS="${GATE_CHAT_MAX_REP_LOOPS:-0}"
GATE_MC_TASKS="${GATE_MC_TASKS:-hellaswag,piqa,arc_easy,arc_challenge,winogrande,sciq}"
GATE_MC_MIN_ACC="${GATE_MC_MIN_ACC:-0.35}"
GATE_MC_PER_TASK_MARGIN="${GATE_MC_PER_TASK_MARGIN:-0.05}"
GATE_MC_PER_TASK_FLOORS="${GATE_MC_PER_TASK_FLOORS:-}"
GATE_MC_LOOP_FLOORS="${GATE_MC_LOOP_FLOORS:-}"
GATE_MC_MAX_UNSCORED_FRAC="${GATE_MC_MAX_UNSCORED_FRAC:-0.05}"
GATE_MC_MAX_TRUNCATED_FRAC="${GATE_MC_MAX_TRUNCATED_FRAC:-0.05}"
GATE_REASONING_TASKS="${GATE_REASONING_TASKS:-svamp,gsm8k,bbh_bool,bbh_nav,bbh_track3}"
GATE_REASONING_MIN_ACC="${GATE_REASONING_MIN_ACC:-0.30}"
GATE_REASONING_MIN_EXTRACT="${GATE_REASONING_MIN_EXTRACT:-0.60}"
GATE_REASONING_PER_TASK_MARGIN="${GATE_REASONING_PER_TASK_MARGIN:-0.05}"
GATE_REASONING_PER_TASK_FLOORS="${GATE_REASONING_PER_TASK_FLOORS:-}"
GATE_REASONING_LOOP_FLOORS="${GATE_REASONING_LOOP_FLOORS:-}"
GATE_CLOSED_THINK_MIN="${GATE_CLOSED_THINK_MIN:-0.80}"
GATE_THINK_OPEN_MIN="${GATE_THINK_OPEN_MIN:-0.20}"
GATE_CLOSED_GIVEN_OPEN_MIN="${GATE_CLOSED_GIVEN_OPEN_MIN:-0.90}"
GATE_FORCED_CLOSE_MAX="${GATE_FORCED_CLOSE_MAX:-0.05}"
# auto: plain/non-think runs (no think_mode metadata, closed-think floor 0) do not
# demand think_open_rate; 1 forces the think gates, 0 treats the run as plain.
GATE_REASONING_THINK_REQUIRED="${GATE_REASONING_THINK_REQUIRED:-auto}"
GATE_3A="${GATE_3A:-1}"
GATE_LIMIT="${GATE_LIMIT:-200}"
EVAL_NUM_LOOPS="${EVAL_NUM_LOOPS:-4,6,8}"
ALLOW_DECONTAM_OFF="${ALLOW_DECONTAM_OFF:-0}"

# ---- optional on-policy GKD (train_kd.py; patch-core flags) ----
ENABLE_GKD="${ENABLE_GKD:-0}"
GKD_KL_MODE="${GKD_KL_MODE:-reverse}"          # reverse | jsd
GKD_TEACHER_VLLM_URL="${GKD_TEACHER_VLLM_URL:-}"
GKD_TEACHER_LOGITS_DIR="${GKD_TEACHER_LOGITS_DIR:-}"
GKD_PROMPTS="${GKD_PROMPTS:-}"
GKD_MAX_NEW_TOKENS="${GKD_MAX_NEW_TOKENS:-128}"
GKD_MAX_TOKENS="${GKD_MAX_TOKENS:-20000000}"
GKD_LR="${GKD_LR:-5e-6}"
GKD_OPTIMIZER="${GKD_OPTIMIZER:-adamw}"
GKD_WEIGHT_DECAY="${GKD_WEIGHT_DECAY:-0.0}"
GKD_ENGRAM_LR_MULT="${GKD_ENGRAM_LR_MULT:-0.0}"
GKD_MIN_LOOPS="${GKD_MIN_LOOPS:-4}"
GKD_MAX_LOOPS="${GKD_MAX_LOOPS:-8}"
GKD_SEQ_LEN="${GKD_SEQ_LEN:-2048}"
GKD_BATCH_SIZE="${GKD_BATCH_SIZE:-4}"
GKD_GRAD_ACCUM="${GKD_GRAD_ACCUM:-32}"
GKD_LR_SCHEDULE="${GKD_LR_SCHEDULE:-wsd}"
GKD_EMBED_LR_MULT="${GKD_EMBED_LR_MULT:-0.15}"
GKD_ENGRAM_PLE_LR_MULT="${GKD_ENGRAM_PLE_LR_MULT:-0.1}"

# ---- optional Stage 3c on-policy RFT (off by default, finite budget) ----
ENABLE_RFT="${ENABLE_RFT:-0}"
RFT_OUT_DIR="${RFT_OUT_DIR:-}"
RFT_MAX_PROMPTS="${RFT_MAX_PROMPTS:-2000}"
RFT_MAX_KEPT_ROWS="${RFT_MAX_KEPT_ROWS:-4000}"
RFT_NUM_SAMPLES="${RFT_NUM_SAMPLES:-8}"
RFT_TEMPERATURE="${RFT_TEMPERATURE:-0.7}"
RFT_TOP_P="${RFT_TOP_P:-0.95}"
RFT_MAX_NEW_TOKENS="${RFT_MAX_NEW_TOKENS:-512}"
RFT_MAX_PER_PROMPT="${RFT_MAX_PER_PROMPT:-2}"
RFT_REPLAY_3A_FRAC="${RFT_REPLAY_3A_FRAC:-0.15}"
RFT_THINK_MODE="${RFT_THINK_MODE:-none}"
RFT_DTYPE="${RFT_DTYPE:-$DTYPE}"
RFT_BATCH_SIZE="${RFT_BATCH_SIZE:-8}"
RFT_NUM_LOOPS="${RFT_NUM_LOOPS:-}"
RFT_SEED="${RFT_SEED:-42}"
RFT_PROMPTS="${RFT_PROMPTS:-}"
# Stage 3c budget is derived from stage3c_rft_manifest.json (1-2 epochs) by
# default; S3C_MAX_TOKENS / S3C_MAX_STEPS are explicit operator overrides only.
S3C_EPOCHS="${S3C_EPOCHS:-2.0}"
S3C_MAX_TOKENS="${S3C_MAX_TOKENS:-}"
S3C_MAX_STEPS="${S3C_MAX_STEPS:-}"
S3C_LR="${S3C_LR:-2e-6}"
S3C_MIN_LOOPS="${S3C_MIN_LOOPS:-$S3B_MIN_LOOPS}"
S3C_MAX_LOOPS="${S3C_MAX_LOOPS:-$S3B_MAX_LOOPS}"
S3C_LOOP_SCHEDULE="${S3C_LOOP_SCHEDULE:-high_weighted}"
S3C_LR_SCHEDULE="${S3C_LR_SCHEDULE:-wsd}"
S3C_GRAD_CKPT_MODE="${S3C_GRAD_CKPT_MODE:-loop}"
S3C_DEEP_SUPERVISION="${S3C_DEEP_SUPERVISION:-stochastic}"
S3C_EMBED_LR_MULT="${S3C_EMBED_LR_MULT:-0.15}"
S3C_ENGRAM_PLE_LR_MULT="${S3C_ENGRAM_PLE_LR_MULT:-0.1}"
# Stage 3c comparative gate vs stage3b/GKD (fall back to 3b on fail).
S3C_REL_MC_TOL="${S3C_REL_MC_TOL:-0.005}"
S3C_REL_REAS_TOL="${S3C_REL_REAS_TOL:-0.005}"
S3C_REL_TASK_TOL="${S3C_REL_TASK_TOL:-0.02}"
S3C_REL_EXTRACT_TOL="${S3C_REL_EXTRACT_TOL:-0.005}"

# ---- Stage 4 GRPO (train_grpo.py) ----
GRPO_MAX_STEPS="${GRPO_MAX_STEPS:-200}"
GRPO_LR="${GRPO_LR:-5e-6}"
GRPO_WARMUP_FRAC="${GRPO_WARMUP_FRAC:-0.05}"
GRPO_MAX_NEW_TOKENS="${GRPO_MAX_NEW_TOKENS:-256}"
GRPO_MAX_THINK_TOKENS="${GRPO_MAX_THINK_TOKENS:-256}"
GRPO_MIN_LOOPS="${GRPO_MIN_LOOPS:-$S3B_MIN_LOOPS}"
GRPO_MAX_LOOPS="${GRPO_MAX_LOOPS:-$S3B_MAX_LOOPS}"
GRPO_KL_COEF="${GRPO_KL_COEF:-0.10}"
GRPO_THINK_MODE="${GRPO_THINK_MODE:-none}"
GRPO_PROMPTS_PER_STEP="${GRPO_PROMPTS_PER_STEP:-8}"
GRPO_GROUP_SIZE="${GRPO_GROUP_SIZE:-8}"
GRPO_PROMPT_JSONL="${GRPO_PROMPT_JSONL:-}"     # verifiable RL prompts (default: stage3b.jsonl)
GRPO_CHAT_ANCHOR_JSONL="${GRPO_CHAT_ANCHOR_JSONL:-}"  # default: stage3a.jsonl
GRPO_CHAT_ANCHOR_WEIGHT="${GRPO_CHAT_ANCHOR_WEIGHT:-0.25}"
GRPO_REF_CKPT="${GRPO_REF_CKPT:-}"             # default: STAGE2_CKPT if set, else Stage 3a
GRPO_RATIO_MODE="${GRPO_RATIO_MODE:-cispo}"    # safe upper-only CISPO default; do NOT
                                               # pass --cispo-clip-low 0.0 (lower-floor guard)
GRPO_SAVE_EVERY="${GRPO_SAVE_EVERY:-25}"
GRPO_KEEP_LAST_CKPTS="${GRPO_KEEP_LAST_CKPTS:-8}"
GRPO_EVAL_CACHE_DIR="${GRPO_EVAL_CACHE_DIR:-}"
GRPO_EMBED_LR_MULT="${GRPO_EMBED_LR_MULT:-0.15}"
GRPO_ENGRAM_PLE_LR_MULT="${GRPO_ENGRAM_PLE_LR_MULT:-0.1}"

# ---- final eval + WiSE-FT sweep ----
WISE_FT_ALPHAS="${WISE_FT_ALPHAS:-0.2,0.3,0.5}"
WISE_FT_ENGRAM_ALPHA="${WISE_FT_ENGRAM_ALPHA:-}"        # empty = keep engram from ft
WISE_FT_ENGRAM_PLE_ALPHA="${WISE_FT_ENGRAM_PLE_ALPHA:-}" # optional PLE-gate decoupling
WISE_FT_MIN_ENGRAM_RETENTION="${WISE_FT_MIN_ENGRAM_RETENTION:-0.80}"
WISE_FT_BASE_CKPT="${WISE_FT_BASE_CKPT:-}"        # default: STAGE2_CKPT if set, else Stage 3a
WISE_FT_EVAL_TOL="${WISE_FT_EVAL_TOL:-0.015}"
WISE_FT_MERGE_METHOD="${WISE_FT_MERGE_METHOD:-linear}"
WISE_FT_COMPONENT_ALPHA_MAP="${WISE_FT_COMPONENT_ALPHA_MAP:-}"
WISE_FT_ADAPTIVE_COMPONENT_ALPHA="${WISE_FT_ADAPTIVE_COMPONENT_ALPHA:-0}"
WISE_FT_DARE_P="${WISE_FT_DARE_P:-0.1}"
WISE_FT_TIES_DENSITY="${WISE_FT_TIES_DENSITY:-0.2}"
WISE_FT_CONFIG_MERGE_POLICY="${WISE_FT_CONFIG_MERGE_POLICY:-v31}"
WISE_FT_RUN_ON_GRPO_CHAT_FAIL="${WISE_FT_RUN_ON_GRPO_CHAT_FAIL:-1}"
FINAL_EVAL_TASKS_MC="${FINAL_EVAL_TASKS_MC:-hellaswag,piqa,arc_easy,arc_challenge,winogrande,sciq,lambada}"
FINAL_EVAL_TASKS_REASONING="${FINAL_EVAL_TASKS_REASONING:-svamp,gsm8k,bbh_bool,bbh_nav,bbh_track3}"
FINAL_EVAL_LIMIT="${FINAL_EVAL_LIMIT:-200}"

SFT_EXTRA_ARGS="${SFT_EXTRA_ARGS:-}"
S3A_EXTRA_ARGS="${S3A_EXTRA_ARGS-$SFT_EXTRA_ARGS}"
S3B_EXTRA_ARGS="${S3B_EXTRA_ARGS-$SFT_EXTRA_ARGS}"
GRPO_EXTRA_ARGS="${GRPO_EXTRA_ARGS:-}"
# SFT padding/prefetch tuning (verified on the real Stage-3 dataset: padding waste
# 1.241x -> 1.062x, ~1.16x wall clock; prefetch 32 avoids the bucket-window queue stall).
SFT_PAD_ARGS=(--bucket-window-mult 32 --pad-multiple 16 --prefetch-batches 32)
# ----------------------------------------------------------------------------------

SKIP_PREP=0
SKIP_3A=0
SKIP_3B=0
RESUME="${RESUME:-0}"
DRY_RUN=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --variant) VARIANT="$2"; shift 2;;
    --stage2-ckpt) STAGE2_CKPT="$2"; shift 2;;
    --data-dir) DATA_DIR="$2"; shift 2;;
    --work-root) WORK_ROOT="$2"; shift 2;;
    --skip-prep) SKIP_PREP=1; shift;;
    --skip-3a) SKIP_3A=1; shift;;
    --skip-3b) SKIP_3B=1; shift;;
    --enable-gkd) ENABLE_GKD=1; shift;;
    --resume) RESUME=1; shift;;
    --dry-run) DRY_RUN=1; shift;;
    *) echo "unknown arg: $1" >&2; exit 2;;
  esac
done

[[ -z "$EVAL_CACHE_DIR" ]] && EVAL_CACHE_DIR="$DATA_DIR/eval_cache"
[[ -z "$GRPO_EVAL_CACHE_DIR" ]] && GRPO_EVAL_CACHE_DIR="$EVAL_CACHE_DIR"
[[ -z "$RFT_OUT_DIR" ]] && RFT_OUT_DIR="$WORK_ROOT/rft"

# Resolve packed doc-masked tail_loop defaults for v5 variants while keeping
# legacy v4 defaults and explicit env overrides backward-compatible (P0-05/P1-13).
_IS_V5_VARIANT=0
if [[ "$VARIANT" == *_v5* ]]; then
  _IS_V5_VARIANT=1
fi
if [[ "$_IS_V5_VARIANT" == "1" ]]; then
  if [[ -z "$_BATCH_SIZE_SET" && -z "$_GRAD_ACCUM_SET" ]]; then
    if [[ "$VARIANT" == *100m* ]]; then
      BATCH_SIZE=8
      GRAD_ACCUM=4
    else
      BATCH_SIZE=16
      GRAD_ACCUM=2
    fi
  fi
  [[ -z "$_SFT_PACK_SET" && -z "$SFT_PACK" ]] && SFT_PACK=1
  [[ -z "$_SFT_USE_EOT_DOC_MASK_SET" && -z "$SFT_USE_EOT_DOC_MASK" ]] && SFT_USE_EOT_DOC_MASK=1
  [[ -z "$_SFT_GRAD_CKPT_MODE_SET" && -z "$SFT_GRAD_CKPT_MODE" ]] && SFT_GRAD_CKPT_MODE="tail_loop"
  [[ -z "$_S3C_GRAD_CKPT_MODE_SET" ]] && S3C_GRAD_CKPT_MODE="tail_loop"
else
  [[ -z "$SFT_PACK" ]] && SFT_PACK=0
  [[ -z "$SFT_USE_EOT_DOC_MASK" ]] && SFT_USE_EOT_DOC_MASK=0
fi

SFT_V5_ARGS=()
if [[ "$SFT_PACK" == "1" ]]; then
  SFT_V5_ARGS+=(--pack)
  if [[ "$SFT_USE_EOT_DOC_MASK" == "1" ]]; then
    SFT_V5_ARGS+=(--use-eot-doc-mask)
  fi
fi
if [[ -n "$SFT_GRAD_CKPT_MODE" ]]; then
  SFT_V5_ARGS+=(--grad-checkpoint-mode "$SFT_GRAD_CKPT_MODE")
  if [[ "$SFT_GRAD_CKPT_MODE" == "tail_loop" ]]; then
    SFT_V5_ARGS+=(--ckpt-trigger-r "$SFT_CKPT_TRIGGER_R" --ckpt-from-loop "$SFT_CKPT_FROM_LOOP")
  fi
fi

S3C_V5_ARGS=()
if [[ "$SFT_PACK" == "1" ]]; then
  S3C_V5_ARGS+=(--pack)
  if [[ "$SFT_USE_EOT_DOC_MASK" == "1" ]]; then
    S3C_V5_ARGS+=(--use-eot-doc-mask)
  fi
fi
if [[ "$S3C_GRAD_CKPT_MODE" == "tail_loop" ]]; then
  S3C_V5_ARGS+=(--ckpt-trigger-r "$SFT_CKPT_TRIGGER_R" --ckpt-from-loop "$SFT_CKPT_FROM_LOOP")
fi

run() {
  echo "+ $*"
  if [[ "$DRY_RUN" == "1" ]]; then return 0; fi
  "$@"
}

# ----------------------------- provenance helpers -----------------------------
# Each marker records SHA-256 content hashes of every input artifact plus a
# config snapshot. Resume/skip paths require an exact match (fail-closed).
_write_provenance_marker() {
  local marker="$1"
  shift
  "$PY" - "$marker" "$@" <<'PYEOF'
import hashlib
import json
import os
import sys
import time

marker = sys.argv[1]
out = {"version": 1, "written_at": time.time(), "files": {}, "config": {}}
for arg in sys.argv[2:]:
    kind, rest = arg.split(":", 1)
    if kind == "file":
        key, path = rest.split("=", 1)
        if not os.path.isfile(path):
            raise SystemExit(f"provenance: input file missing for {key}: {path}")
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        out["files"][key] = {
            "path": os.path.abspath(path),
            "realpath": os.path.realpath(path),
            "size": os.path.getsize(path),
            "sha256": h.hexdigest(),
        }
    elif kind == "cfg":
        key, val = rest.split("=", 1)
        out["config"][key] = val
    else:
        raise SystemExit(f"provenance: bad marker spec {arg!r}")
os.makedirs(os.path.dirname(marker) or ".", exist_ok=True)
tmp = marker + ".tmp"
with open(tmp, "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2, sort_keys=True)
os.replace(tmp, marker)
PYEOF
}

_verify_provenance_marker() {
  local marker="$1"
  shift
  [[ -f "$marker" ]] || return 1
  "$PY" - "$marker" "$@" <<'PYEOF'
import hashlib
import json
import os
import sys

marker = sys.argv[1]
try:
    with open(marker, encoding="utf-8") as f:
        meta = json.load(f)
except Exception:
    raise SystemExit(1)
if not isinstance(meta, dict):
    raise SystemExit(1)
for arg in sys.argv[2:]:
    kind, rest = arg.split(":", 1)
    if kind == "file":
        key, path = rest.split("=", 1)
        rec = (meta.get("files") or {}).get(key)
        if not isinstance(rec, dict) or not isinstance(rec.get("sha256"), str):
            raise SystemExit(1)
        if not os.path.isfile(path):
            raise SystemExit(1)
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        if h.hexdigest() != rec["sha256"]:
            raise SystemExit(1)
    elif kind == "cfg":
        key, val = rest.split("=", 1)
        rec = (meta.get("config") or {}).get(key)
        if rec is None or str(rec) != str(val):
            raise SystemExit(1)
    else:
        raise SystemExit(1)
PYEOF
}

_update_state_json() {
  [[ "$DRY_RUN" == "1" ]] && return 0
  "$PY" - "$WORK_ROOT/state.json" "$@" <<'PYEOF'
import json
import os
import sys
import time

path = sys.argv[1]
try:
    with open(path, encoding="utf-8") as f:
        state = json.load(f)
    if not isinstance(state, dict):
        state = {}
except Exception:
    state = {}
for arg in sys.argv[2:]:
    if "=" not in arg:
        continue
    key, val = arg.split("=", 1)
    if val in ("true", "false"):
        state[key] = val == "true"
    else:
        try:
            state[key] = int(val)
        except ValueError:
            try:
                state[key] = float(val)
            except ValueError:
                state[key] = val
state["updated_at"] = time.time()
os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
tmp = path + ".tmp"
with open(tmp, "w", encoding="utf-8") as f:
    json.dump(state, f, indent=2, sort_keys=True)
os.replace(tmp, path)
PYEOF
}

# Fail-closed comparison of an existing stage's provenance marker.
_require_provenance_match() {
  local stage="$1"
  local marker="$2"
  shift 2
  if [[ ! -f "$marker" ]]; then
    echo "error: [$stage] missing provenance marker $marker for pre-existing checkpoint; refusing resume/skip (use a fresh work-root or re-run from scratch)" >&2
    return 2
  fi
  if ! _verify_provenance_marker "$marker" "$@"; then
    echo "error: [$stage] content/config provenance mismatch against $marker; refusing resume/skip" >&2
    return 2
  fi
  return 0
}

# Match train.py::find_resume_checkpoint(dir, "auto"): ckpt_latest.pt or numeric ckpt_step_<N>.pt.
_has_resume_ckpt() {
  local dir="$1"
  [[ -f "$dir/ckpt_latest.pt" ]] && return 0
  local f base
  for f in "$dir"/ckpt_step_*.pt; do
    [[ -f "$f" ]] || continue
    base="${f##*/}"
    if [[ "$base" =~ ^ckpt_step_[0-9]+\.pt$ ]]; then
      return 0
    fi
  done
  return 1
}

_dir_has_ckpt_artifacts() {
  local dir="$1"
  [[ -f "$dir/ckpt_final.pt" ]] || _has_resume_ckpt "$dir"
}

if [[ -z "$DATA_DIR" ]]; then
  echo "error: --data-dir (or DATA_DIR) is required" >&2
  exit 2
fi

S3A_DIR="$WORK_ROOT/sft_3a"
S3B_DIR="$WORK_ROOT/sft_3b"
S3C_DIR="$WORK_ROOT/sft_3c"
GKD_DIR="$WORK_ROOT/gkd"
GRPO_DIR="$WORK_ROOT/grpo"
EVAL_DIR="$WORK_ROOT/eval"
WISE_DIR="$WORK_ROOT/wise_ft"
GKD_READY=0
RFT_READY=0

_preflight_fail() {
  echo "error: preflight: $*" >&2
  exit 2
}

_require_file() {
  local label="$1"
  local path="$2"
  [[ -n "$path" && -f "$path" ]] || _preflight_fail "$label missing: ${path:-<empty>}"
}

_require_nonempty_file() {
  local label="$1"
  local path="$2"
  [[ -n "$path" && -s "$path" ]] || _preflight_fail "$label missing or empty: ${path:-<empty>}"
}

_require_nonempty_dir() {
  local label="$1"
  local path="$2"
  if [[ -z "$path" || ! -d "$path" ]]; then
    _preflight_fail "$label missing: ${path:-<empty>}"
  fi
  if [[ -z "$(ls -A "$path" 2>/dev/null)" ]]; then
    _preflight_fail "$label is empty: $path"
  fi
}

preflight() {
  local prep_active=0
  [[ "$SKIP_PREP" != "1" && "$PREP_DATA" != "0" ]] && prep_active=1

  # Validate loop spec and numeric thresholds up front (same checks in dry-run).
  local tok
  local IFS=','
  for tok in $EVAL_NUM_LOOPS; do
    [[ "$tok" =~ ^[0-9]+$ ]] || _preflight_fail "EVAL_NUM_LOOPS has non-integer entry: ${tok!r}"
  done
  IFS=$' \t\n'

  # Core scripts used by active stages.
  local req_scripts=(eval_chat_smoke.py eval_mc.py eval_reasoning.py train_grpo.py scripts/merge_wise_ft.py)
  [[ "$SKIP_3A" != "1" || "$SKIP_3B" != "1" || "$ENABLE_RFT" == "1" ]] && req_scripts+=(train_sft.py)
  [[ "$prep_active" == "1" ]] && req_scripts+=(scripts/prepare_stage3_sft.py)
  [[ "$ENABLE_RFT" == "1" ]] && req_scripts+=(scripts/generate_rft_rollouts.py)
  if [[ "$ENABLE_GKD" == "1" && -n "$GKD_TEACHER_VLLM_URL" ]]; then
    req_scripts+=(train_kd.py)
  fi
  local rs
  for rs in "${req_scripts[@]}"; do
    [[ -f "$rs" ]] || _preflight_fail "required script missing: $rs"
  done

  # Fail-closed eval-cache validation unless decontamination is explicitly waived.
  if [[ "$ALLOW_DECONTAM_OFF" == "1" ]]; then
    echo "[preflight] WARNING: ALLOW_DECONTAM_OFF=1: eval-cache decontamination disabled." >&2
  else
    _require_nonempty_dir "EVAL_CACHE_DIR (set ALLOW_DECONTAM_OFF=1 to waive)" "$EVAL_CACHE_DIR"
  fi

  # Stage 2 input needed by stage3a unless resuming a completed stage3a.
  if [[ "$SKIP_3A" != "1" ]]; then
    if [[ "$RESUME" == "1" && -f "$S3A_DIR/ckpt_final.pt" ]]; then
      : # validated by train_3a provenance check
    else
      _require_file "--stage2-ckpt (or STAGE2_CKPT)" "$STAGE2_CKPT"
    fi
  fi
  if [[ "$SKIP_3A" == "1" ]]; then
    _require_file "--skip-3a checkpoint" "$S3A_DIR/ckpt_final.pt"
  fi
  if [[ "$SKIP_3B" == "1" ]]; then
    _require_file "--skip-3b checkpoint" "$S3B_DIR/ckpt_final.pt"
  fi

  # Data inputs: if prep runs, 3a/3b jsonl are produced by it; otherwise require them.
  if [[ "$prep_active" == "0" ]]; then
    _require_nonempty_file "stage3a.jsonl" "$DATA_DIR/stage3a.jsonl"
    _require_nonempty_file "stage3b.jsonl" "$DATA_DIR/stage3b.jsonl"
  fi
  local raw
  if [[ -n "$RAW_TEXT_FILES" ]]; then
    local IFS=','
    for raw in $RAW_TEXT_FILES; do
      IFS=$' \t\n'
      [[ -z "$raw" ]] && continue
      _require_file "RAW_TEXT_FILES entry" "$raw"
      IFS=','
    done
    IFS=$' \t\n'
  fi
  if [[ -n "$MC_REPLAY_FILES" ]]; then
    local IFS=','
    for raw in $MC_REPLAY_FILES; do
      IFS=$' \t\n'
      [[ -z "$raw" ]] && continue
      _require_file "MC_REPLAY_FILES entry" "$raw"
      IFS=','
    done
    IFS=$' \t\n'
  fi

  # GKD inputs.
  if [[ "$ENABLE_GKD" == "1" ]]; then
    if [[ -n "$GKD_TEACHER_LOGITS_DIR" ]]; then
      _preflight_fail "on-policy GKD requires GKD_TEACHER_VLLM_URL, not GKD_TEACHER_LOGITS_DIR"
    fi
    if [[ -n "$GKD_PROMPTS" ]]; then
      _require_nonempty_file "GKD_PROMPTS" "$GKD_PROMPTS"
    elif [[ "$prep_active" == "0" ]]; then
      _require_nonempty_file "GKD prompts (stage3b.jsonl)" "$DATA_DIR/stage3b.jsonl"
    fi
  fi

  # RFT generation inputs.
  if [[ "$ENABLE_RFT" == "1" && -n "$RFT_PROMPTS" ]]; then
    local IFS=','
    for raw in $RFT_PROMPTS; do
      IFS=$' \t\n'
      [[ -z "$raw" ]] && continue
      _require_nonempty_file "RFT_PROMPTS entry" "$raw"
      IFS=','
    done
    IFS=$' \t\n'
  fi

  # GRPO inputs (prompts, chat anchor, ref ckpt, eval cache).
  local grpo_prompt_jsonl="$GRPO_PROMPT_JSONL"
  [[ -z "$grpo_prompt_jsonl" ]] && grpo_prompt_jsonl="$DATA_DIR/stage3b.jsonl"
  local grpo_anchor_jsonl="$GRPO_CHAT_ANCHOR_JSONL"
  [[ -z "$grpo_anchor_jsonl" ]] && grpo_anchor_jsonl="$DATA_DIR/stage3a.jsonl"
  if [[ -n "$GRPO_PROMPT_JSONL" || "$prep_active" == "0" ]]; then
    _require_nonempty_file "GRPO prompt JSONL" "$grpo_prompt_jsonl"
  fi
  if [[ -n "$GRPO_CHAT_ANCHOR_JSONL" || "$prep_active" == "0" ]]; then
    _require_nonempty_file "GRPO chat anchor JSONL" "$grpo_anchor_jsonl"
  fi
  if [[ -n "$GRPO_REF_CKPT" ]]; then
    _require_file "GRPO_REF_CKPT" "$GRPO_REF_CKPT"
  elif [[ -n "$STAGE2_CKPT" ]]; then
    _require_file "GRPO ref checkpoint (STAGE2_CKPT)" "$STAGE2_CKPT"
  elif [[ "$SKIP_3A" == "1" || ( "$RESUME" == "1" && -f "$S3A_DIR/ckpt_final.pt" ) ]]; then
    _require_file "GRPO ref checkpoint (stage3a)" "$S3A_DIR/ckpt_final.pt"
  fi
  if [[ "$ALLOW_DECONTAM_OFF" != "1" ]]; then
    _require_nonempty_dir "GRPO_EVAL_CACHE_DIR (set ALLOW_DECONTAM_OFF=1 to waive)" "$GRPO_EVAL_CACHE_DIR"
  fi
}

preflight

if [[ "$DRY_RUN" != "1" ]]; then
  mkdir -p "$WORK_ROOT"
  # Wipe eval/wise directories on FRESH live runs so stale JSONs or candidates
  # never leak across runs. On --resume preserve them (P2-20).
  if [[ "$RESUME" != "1" ]]; then
    rm -rf "$EVAL_DIR" "$WISE_DIR"
  fi
  mkdir -p "$EVAL_DIR" "$WISE_DIR"
fi

# ----------------------------- data prep -----------------------------
prep_data() {
  [[ "$SKIP_PREP" == "1" || "$PREP_DATA" == "0" ]] && return 0
  local prep_args=(--out-dir "$DATA_DIR" --seed 42)
  [[ -n "$EVAL_CACHE_DIR" ]] && prep_args+=(--eval-cache-dir "$EVAL_CACHE_DIR")
  [[ -n "$RAW_TEXT_FILES" ]] && prep_args+=(--raw-text-files "$RAW_TEXT_FILES")
  [[ -n "$MC_REPLAY_FILES" ]] && prep_args+=(--mc-replay-files "$MC_REPLAY_FILES")
  # Stage 3a data: shuffled clean chat + raw/MC replay.
  run "$PY" scripts/prepare_stage3_sft.py --stage 3a \
    --raw-text-replay-frac "$S3A_RAW_FRAC" --mc-replay-frac "$S3A_MC_FRAC" \
    "${prep_args[@]}"
  # Stage 3b data: unified plain `#### N` arithmetic curriculum + 30-40% 3a/raw/MC replay.
  run "$PY" scripts/prepare_stage3_sft.py --stage 3b \
    --math-format "$S3B_MATH_FORMAT" \
    --stage3a-replay-frac "$S3B_3A_REPLAY_FRAC" \
    --raw-text-replay-frac "$S3B_RAW_FRAC" --mc-replay-frac "$S3B_MC_FRAC" \
    --replay-from "$DATA_DIR" \
    "${prep_args[@]}"
}

# ----------------------------- Stage 3a SFT -----------------------------
train_3a() {
  local marker="$S3A_DIR/.stage_provenance.json"
  local prov_args=(
    file:sft_data="$DATA_DIR/stage3a.jsonl"
    cfg:stage=stage3a
    cfg:variant="$VARIANT"
    cfg:data_dir="$DATA_DIR"
    cfg:max_tokens="$S3A_MAX_TOKENS"
    cfg:lr="$S3A_LR"
    cfg:min_loops="$S3A_MIN_LOOPS"
    cfg:max_loops="$S3A_MAX_LOOPS"
    cfg:loop_schedule="$S3A_LOOP_SCHEDULE"
    cfg:seq_len="$SEQ_LEN"
    cfg:batch_size="$BATCH_SIZE"
    cfg:grad_accum="$GRAD_ACCUM"
    cfg:embed_lr_mult="$S3A_EMBED_LR_MULT"
    cfg:engram_lr_mult="$S3A_ENGRAM_LR_MULT"
    cfg:engram_uni_lr_mult="$S3A_ENGRAM_UNI_LR_MULT"
    cfg:engram_ple_lr_mult="$S3A_ENGRAM_PLE_LR_MULT"
    cfg:sft_pack="$SFT_PACK"
    cfg:sft_use_eot_doc_mask="$SFT_USE_EOT_DOC_MASK"
    cfg:sft_grad_ckpt_mode="$SFT_GRAD_CKPT_MODE"
    cfg:sft_ckpt_trigger_r="$SFT_CKPT_TRIGGER_R"
    cfg:sft_ckpt_from_loop="$SFT_CKPT_FROM_LOOP"
    cfg:dtype="$DTYPE"
    cfg:save_every="$SFT_SAVE_EVERY"
    cfg:keep_last_ckpts="$SFT_KEEP_LAST_CKPTS"
    cfg:sft_extra_args="$S3A_EXTRA_ARGS"
  )
  if [[ -n "$STAGE2_CKPT" ]]; then
    prov_args+=(file:stage2_ckpt="$STAGE2_CKPT")
  fi
  if [[ "$SKIP_3A" == "1" ]]; then
    if [[ "$DRY_RUN" != "1" && -f "$marker" ]]; then
      _require_provenance_match "stage3a" "$marker" "${prov_args[@]}" || exit 2
    fi
    return 0
  fi
  if [[ "$DRY_RUN" != "1" ]]; then
    if [[ -f "$S3A_DIR/ckpt_final.pt" || -n "$(_has_resume_ckpt "$S3A_DIR" && echo 1 || true)" ]]; then
      _require_provenance_match "stage3a" "$marker" "${prov_args[@]}" || exit 2
      if [[ "$RESUME" == "1" && -f "$S3A_DIR/ckpt_final.pt" ]]; then
        echo "[stage3a] --resume: found $S3A_DIR/ckpt_final.pt with verified provenance; skipping completed stage."
        return 0
      fi
      if [[ "$RESUME" != "1" ]]; then
        echo "error: [stage3a] existing checkpoint(s) in $S3A_DIR; use --resume or a fresh --work-root" >&2
        exit 2
      fi
    fi
  fi
  local ckpt_args=()
  local resume_args=()
  if [[ "$RESUME" == "1" && "$DRY_RUN" != "1" ]] && _has_resume_ckpt "$S3A_DIR"; then
    # Omit --ckpt when resuming an existing out-dir: train_sft.py restores weights,
    # optimizer state, and data cursor from the resume checkpoint and refuses --ckpt + --resume.
    resume_args=(--resume auto)
  else
    if [[ -z "$STAGE2_CKPT" ]]; then
      echo "error: --stage2-ckpt (or STAGE2_CKPT) is required unless --skip-3a" >&2
      exit 2
    fi
    ckpt_args=(--ckpt "$STAGE2_CKPT")
    [[ "$RESUME" == "1" ]] && resume_args=(--resume auto)
  fi
  if [[ "$DRY_RUN" != "1" ]]; then
    mkdir -p "$S3A_DIR"
    if [[ ! -f "$marker" ]] || ! _dir_has_ckpt_artifacts "$S3A_DIR"; then
      _write_provenance_marker "$marker" "${prov_args[@]}"
    fi
  fi
  local s3a_uni_args=()
  [[ -n "$S3A_ENGRAM_UNI_LR_MULT" ]] && s3a_uni_args=(--engram-uni-lr-mult "$S3A_ENGRAM_UNI_LR_MULT")
  run "$PY" train_sft.py \
    --preset stage3a \
    --variant "$VARIANT" \
    "${ckpt_args[@]}" \
    --sft-data "$DATA_DIR/stage3a.jsonl" \
    --out-dir "$S3A_DIR" \
    --seq-len "$SEQ_LEN" \
    --batch-size "$BATCH_SIZE" \
    --grad-accum "$GRAD_ACCUM" \
    --max-tokens "$S3A_MAX_TOKENS" \
    --lr "$S3A_LR" \
    --min-loops "$S3A_MIN_LOOPS" \
    --max-loops "$S3A_MAX_LOOPS" \
    --loop-schedule "$S3A_LOOP_SCHEDULE" \
    --embed-lr-mult "$S3A_EMBED_LR_MULT" \
    --engram-lr-mult "$S3A_ENGRAM_LR_MULT" \
    ${s3a_uni_args[@]+"${s3a_uni_args[@]}"} \
    --engram-ple-lr-mult "$S3A_ENGRAM_PLE_LR_MULT" \
    --dtype "$DTYPE" \
    --stage-tag stage3a \
    --save-every "$SFT_SAVE_EVERY" \
    --keep-last-ckpts "$SFT_KEEP_LAST_CKPTS" \
    "${resume_args[@]}" \
    ${SFT_V5_ARGS[@]+"${SFT_V5_ARGS[@]}"} \
    "${SFT_PAD_ARGS[@]}" \
    $S3A_EXTRA_ARGS
}

# ----------------------------- Stage 3b SFT -----------------------------
train_3b() {
  local marker="$S3B_DIR/.stage_provenance.json"
  local prov_args=(
    file:stage3a_ckpt="$S3A_DIR/ckpt_final.pt"
    file:sft_data="$DATA_DIR/stage3b.jsonl"
    cfg:stage=stage3b
    cfg:variant="$VARIANT"
    cfg:data_dir="$DATA_DIR"
    cfg:max_tokens="$S3B_MAX_TOKENS"
    cfg:lr="$S3B_LR"
    cfg:min_loops="$S3B_MIN_LOOPS"
    cfg:max_loops="$S3B_MAX_LOOPS"
    cfg:loop_schedule="$S3B_LOOP_SCHEDULE"
    cfg:seq_len="$SEQ_LEN"
    cfg:batch_size="$BATCH_SIZE"
    cfg:grad_accum="$GRAD_ACCUM"
    cfg:embed_lr_mult="$S3B_EMBED_LR_MULT"
    cfg:engram_lr_mult="$S3B_ENGRAM_LR_MULT"
    cfg:engram_uni_lr_mult="$S3B_ENGRAM_UNI_LR_MULT"
    cfg:engram_ple_lr_mult="$S3B_ENGRAM_PLE_LR_MULT"
    cfg:sft_pack="$SFT_PACK"
    cfg:sft_use_eot_doc_mask="$SFT_USE_EOT_DOC_MASK"
    cfg:sft_grad_ckpt_mode="$SFT_GRAD_CKPT_MODE"
    cfg:sft_ckpt_trigger_r="$SFT_CKPT_TRIGGER_R"
    cfg:sft_ckpt_from_loop="$SFT_CKPT_FROM_LOOP"
    cfg:dtype="$DTYPE"
    cfg:save_every="$SFT_SAVE_EVERY"
    cfg:keep_last_ckpts="$SFT_KEEP_LAST_CKPTS"
    cfg:sft_extra_args="$S3B_EXTRA_ARGS"
  )
  if [[ "$SKIP_3B" == "1" ]]; then
    if [[ "$DRY_RUN" != "1" && -f "$marker" ]]; then
      _require_provenance_match "stage3b" "$marker" "${prov_args[@]}" || exit 2
    fi
    return 0
  fi
  if [[ "$DRY_RUN" != "1" ]]; then
    if [[ -f "$S3B_DIR/ckpt_final.pt" || -n "$(_has_resume_ckpt "$S3B_DIR" && echo 1 || true)" ]]; then
      _require_provenance_match "stage3b" "$marker" "${prov_args[@]}" || exit 2
      if [[ "$RESUME" == "1" && -f "$S3B_DIR/ckpt_final.pt" ]]; then
        echo "[stage3b] --resume: found $S3B_DIR/ckpt_final.pt with verified provenance; skipping completed stage."
        return 0
      fi
      if [[ "$RESUME" != "1" ]]; then
        echo "error: [stage3b] existing checkpoint(s) in $S3B_DIR; use --resume or a fresh --work-root" >&2
        exit 2
      fi
    fi
  fi
  local ckpt_args=()
  local resume_args=()
  if [[ "$RESUME" == "1" && "$DRY_RUN" != "1" ]] && _has_resume_ckpt "$S3B_DIR"; then
    resume_args=(--resume auto)
  else
    ckpt_args=(--ckpt "$S3A_DIR/ckpt_final.pt")
    [[ "$RESUME" == "1" ]] && resume_args=(--resume auto)
  fi
  if [[ "$DRY_RUN" != "1" ]]; then
    mkdir -p "$S3B_DIR"
    if [[ ! -f "$marker" ]] || ! _dir_has_ckpt_artifacts "$S3B_DIR"; then
      _write_provenance_marker "$marker" "${prov_args[@]}"
    fi
  fi
  local s3b_uni_args=()
  [[ -n "$S3B_ENGRAM_UNI_LR_MULT" ]] && s3b_uni_args=(--engram-uni-lr-mult "$S3B_ENGRAM_UNI_LR_MULT")
  run "$PY" train_sft.py \
    --preset stage3b \
    --variant "$VARIANT" \
    "${ckpt_args[@]}" \
    --sft-data "$DATA_DIR/stage3b.jsonl" \
    --out-dir "$S3B_DIR" \
    --seq-len "$SEQ_LEN" \
    --batch-size "$BATCH_SIZE" \
    --grad-accum "$GRAD_ACCUM" \
    --max-tokens "$S3B_MAX_TOKENS" \
    --lr "$S3B_LR" \
    --min-loops "$S3B_MIN_LOOPS" \
    --max-loops "$S3B_MAX_LOOPS" \
    --loop-schedule "$S3B_LOOP_SCHEDULE" \
    --embed-lr-mult "$S3B_EMBED_LR_MULT" \
    --engram-lr-mult "$S3B_ENGRAM_LR_MULT" \
    ${s3b_uni_args[@]+"${s3b_uni_args[@]}"} \
    --engram-ple-lr-mult "$S3B_ENGRAM_PLE_LR_MULT" \
    --dtype "$DTYPE" \
    --stage-tag stage3b \
    --save-every "$SFT_SAVE_EVERY" \
    --keep-last-ckpts "$SFT_KEEP_LAST_CKPTS" \
    "${resume_args[@]}" \
    ${SFT_V5_ARGS[@]+"${SFT_V5_ARGS[@]}"} \
    "${SFT_PAD_ARGS[@]}" \
    $S3B_EXTRA_ARGS
}

# ----------------------------- pre-RL hard gate -----------------------------
# v3.1 fail-closed gate: mean_acc_norm (never raw acc), exact task/loop sets,
# finite per-loop acc_norm, per-task MC floors at every r, per-task + per-r
# reasoning extract floors, explicit think_open/closed_given_open/forced_close
# handling, strict chat gate counters, and pair-correct health denominators.
_is_positive_number() {
  awk -v x="$1" 'BEGIN { if (x ~ /^[0-9]*\.?[0-9]+([eE][-+]?[0-9]+)?$/ && x + 0 > 0) exit 0; exit 1 }'
}

_gate_check_json() {
  local mc_path="$1"
  local reas_path="$2"
  local chat_path="$3"
  local stage="$4"
  local expected_mc_tasks="$5"
  local expected_reas_tasks="$6"
  local chat_smoke="$7"
  run "$PY" - "$mc_path" "$reas_path" "$chat_path" "$stage" \
    "$GATE_MC_MIN_ACC" "$GATE_REASONING_MIN_ACC" "$GATE_REASONING_MIN_EXTRACT" \
    "$GATE_CLOSED_THINK_MIN" "$GATE_MC_PER_TASK_MARGIN" "$GATE_REASONING_PER_TASK_MARGIN" \
    "$GATE_MC_PER_TASK_FLOORS" "$GATE_MC_LOOP_FLOORS" \
    "$GATE_REASONING_PER_TASK_FLOORS" "$GATE_REASONING_LOOP_FLOORS" \
    "$EVAL_NUM_LOOPS" "$expected_mc_tasks" "$expected_reas_tasks" \
    "$GATE_MC_MAX_UNSCORED_FRAC" "$GATE_MC_MAX_TRUNCATED_FRAC" \
    "$GATE_CHAT_MAX_TRUNCATED_FRAC" "$chat_smoke" \
    "$GATE_REASONING_THINK_REQUIRED" "$GATE_THINK_OPEN_MIN" \
    "$GATE_CLOSED_GIVEN_OPEN_MIN" "$GATE_FORCED_CLOSE_MAX" \
    "$GATE_CHAT_MAX_REP_LOOPS" <<'GATE_PYEOF'
import json
import math
import os
import sys

(
    mc_path, reas_path, chat_path, stage,
    mc_min_s, reas_min_acc_s, reas_min_extract_s, closed_think_min_s,
    mc_margin_s, reas_margin_s,
    mc_task_floors_s, mc_loop_floors_s, reas_task_floors_s, reas_loop_floors_s,
    expected_loops_s, mc_tasks_s, reas_tasks_s,
    mc_max_unscored_s, mc_max_truncated_s, chat_max_trunc_s, chat_smoke_s,
) = sys.argv[1:22]
extra = sys.argv[22:]
think_required_s = extra[0] if len(extra) > 0 else os.environ.get("GATE_REASONING_THINK_REQUIRED", "auto")
think_open_min_s = extra[1] if len(extra) > 1 else os.environ.get("GATE_THINK_OPEN_MIN", "0.20")
closed_given_open_min_s = extra[2] if len(extra) > 2 else os.environ.get("GATE_CLOSED_GIVEN_OPEN_MIN", "0.90")
forced_close_max_s = extra[3] if len(extra) > 3 else os.environ.get("GATE_FORCED_CLOSE_MAX", "0.05")
chat_max_rep_loops_s = (
    extra[4] if len(extra) > 4 else os.environ.get("GATE_CHAT_MAX_REP_LOOPS", "0")
)

mc_min = float(mc_min_s)
reas_min_acc = float(reas_min_acc_s)
reas_min_extract = float(reas_min_extract_s)
closed_think_min = float(closed_think_min_s)
mc_margin = float(mc_margin_s)
reas_margin = float(reas_margin_s)
mc_max_unscored = float(mc_max_unscored_s)
mc_max_truncated = float(mc_max_truncated_s)
chat_max_trunc = float(chat_max_trunc_s)
think_open_min = float(think_open_min_s)
closed_given_open_min = max(float(closed_given_open_min_s), closed_think_min)
forced_close_max = float(forced_close_max_s)

MC_CHANCE = {
    "hellaswag": 0.25, "piqa": 0.5, "arc_easy": 0.25, "arc_challenge": 0.25,
    "winogrande": 0.5, "sciq": 0.25, "lambada": 0.0, "openbookqa": 0.25,
    "boolq": 0.5, "mmlu": 0.25, "arc": 0.25,
}
MC_CHOICE_COUNTS = {
    "hellaswag": 4, "arc_easy": 4, "arc_challenge": 4, "sciq": 4,
    "openbookqa": 4, "mmlu": 4, "arc": 4, "piqa": 2, "winogrande": 2,
    "boolq": 2, "lambada": 1,
}
REASONING_CHANCE = {
    "svamp": 0.0, "gsm8k": 0.0, "math500": 0.0,
    "bbh_bool": 0.5, "bbh_nav": 0.5, "bbh_track3": 1.0 / 3.0,
}

def fail(msg):
    sys.exit(f"hard-gate FAIL[{stage}]: {msg}")

def load(p):
    try:
        with open(p) as f:
            return json.load(f)
    except Exception as exc:
        fail(f"cannot read eval JSON {p}: {exc}")

def _finite_float(v):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    fv = float(v)
    return fv if math.isfinite(fv) else None

def _finite_int(v):
    fv = _finite_float(v)
    if fv is None or fv != int(fv):
        return None
    return int(fv)

def _parse_floors(spec):
    out = {}
    for part in str(spec or "").split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            fail(f"bad floor override {part!r}")
        k, v = part.rsplit("=", 1)
        try:
            fv = float(v)
        except ValueError:
            fail(f"bad floor override {part!r}")
        if not math.isfinite(fv):
            fail(f"non-finite floor override {part!r}")
        out[k.strip()] = fv
    return out

def _parse_expected(spec, label):
    vals = [tok.strip() for tok in str(spec or "").split(",") if tok.strip()]
    if not vals:
        fail(f"{label} is empty")
    dups = sorted({v for v in vals if vals.count(v) > 1})
    if dups:
        fail(f"{label} contains duplicate task(s): {dups}")
    return vals

def _check_exact_task_set(actual_names, expected, label):
    dup = sorted({n for n in actual_names if actual_names.count(n) > 1})
    if dup:
        fail(f"{label} has duplicate task result(s): {dup}")
    missing = [t for t in expected if t not in actual_names]
    extra = [t for t in actual_names if t not in expected]
    if missing:
        fail(f"{label} missing requested task(s): {missing}")
    if extra:
        fail(f"{label} has unexpected task(s): {extra}")

expected_loops = []
for tok in str(expected_loops_s).split(","):
    tok = tok.strip()
    if not tok:
        continue
    try:
        rv = int(tok)
    except ValueError:
        fail(f"bad EVAL_NUM_LOOPS value {tok!r}")
    if rv in expected_loops:
        fail(f"duplicate loop in EVAL_NUM_LOOPS: r{rv}")
    expected_loops.append(rv)
if not expected_loops:
    fail("EVAL_NUM_LOOPS is empty")

expected_mc = _parse_expected(mc_tasks_s, "GATE_MC_TASKS")
expected_reas = _parse_expected(reas_tasks_s, "GATE_REASONING_TASKS")

mc_task_floors = _parse_floors(mc_task_floors_s)
mc_loop_floors = {int(k): v for k, v in _parse_floors(mc_loop_floors_s).items()}
reas_task_floors = _parse_floors(reas_task_floors_s)
reas_loop_floors = {int(k): v for k, v in _parse_floors(reas_loop_floors_s).items()}

# ---- eval_chat_smoke gate: strict passed is True + consistent counters ----
if chat_smoke_s == "1":
    chat = load(chat_path)
    if not isinstance(chat, dict):
        fail("chat smoke JSON is not an object")
    gate_info = chat.get("gate")
    if not isinstance(gate_info, dict):
        fail("chat smoke JSON missing/malformed gate dict")
    gate_keys = ("n_turns", "n_empty", "n_slop", "n_rep_loop", "n_format_leak", "n_truncated")
    gate_counts = {}
    for k in gate_keys:
        if k not in gate_info:
            fail(f"chat smoke gate missing counter {k}")
        iv = _finite_int(gate_info.get(k))
        if iv is None or iv < 0:
            fail(f"chat smoke gate counter {k} is non-integer/negative: {gate_info.get(k)!r}")
        gate_counts[k] = iv
    for k in ("n_turns", "n_empty", "n_slop", "n_truncated"):
        if k not in chat:
            fail(f"chat smoke summary missing counter {k}")
        iv = _finite_int(chat.get(k))
        if iv is None or iv < 0:
            fail(f"chat smoke summary counter {k} is non-integer/negative: {chat.get(k)!r}")
        if iv != gate_counts[k]:
            fail(f"chat smoke counter {k} inconsistent: summary={iv} gate={gate_counts[k]}")
    results = chat.get("results")
    if not isinstance(results, list) or not results:
        fail("chat smoke results missing or empty")
    result_turns = 0
    saw_turns = False
    for item in results:
        if not isinstance(item, dict):
            fail("malformed chat smoke result entry")
        if "turns" in item:
            saw_turns = True
            turns = item.get("turns")
            if not isinstance(turns, list):
                fail("malformed chat smoke turns list")
            result_turns += len(turns)
    n_turns = gate_counts["n_turns"]
    if n_turns <= 0:
        fail("chat smoke reported 0 turns")
    if saw_turns and result_turns <= 0:
        fail("chat smoke results contain 0 turns")
    if saw_turns and result_turns != n_turns:
        fail(f"chat smoke n_turns={n_turns} inconsistent with results turn count={result_turns}")
    for k in gate_keys:
        if gate_counts[k] > n_turns:
            fail(f"chat smoke gate counter {k}={gate_counts[k]} exceeds n_turns={n_turns}")
    for k in ("n_empty", "n_slop", "n_format_leak"):
        if gate_counts[k] != 0:
            fail(f"chat smoke reported {k}={gate_counts[k]}")
    try:
        cfg_max_rep = int(str(chat_max_rep_loops_s).strip())
    except (TypeError, ValueError):
        cfg_max_rep = None
    if cfg_max_rep is None or cfg_max_rep < 0:
        fail(f"invalid configured GATE_CHAT_MAX_REP_LOOPS={chat_max_rep_loops_s!r}")
    if "max_rep_loops" in gate_info:
        declared_max_rep = _finite_int(gate_info.get("max_rep_loops"))
        if declared_max_rep is None or declared_max_rep < 0:
            fail(
                "chat smoke gate max_rep_loops is non-integer/negative: "
                f"{gate_info.get('max_rep_loops')!r}"
            )
    else:
        # Backwards compatibility for older chat-smoke JSON payloads.
        declared_max_rep = cfg_max_rep
    if declared_max_rep > cfg_max_rep:
        fail(
            f"chat smoke gate max_rep_loops={declared_max_rep} exceeds configured "
            f"GATE_CHAT_MAX_REP_LOOPS={cfg_max_rep}"
        )
    if gate_counts["n_rep_loop"] > declared_max_rep:
        fail(
            f"chat smoke reported n_rep_loop={gate_counts['n_rep_loop']} > "
            f"max_rep_loops={declared_max_rep}"
        )
    chat_trunc_frac = gate_counts["n_truncated"] / float(n_turns)
    if chat_trunc_frac > chat_max_trunc:
        fail(
            f"chat smoke truncated {gate_counts['n_truncated']}/{n_turns} "
            f"({chat_trunc_frac:.3f}) > {chat_max_trunc}"
        )
    if gate_info.get("passed") is not True:
        fail(
            f"chat smoke gate did not pass (passed={gate_info.get('passed')!r}, "
            f"failures={gate_info.get('failures')})"
        )

# ---- MC gate: mean_acc_norm, exact sets, per-task floors at every r ----
mc = load(mc_path)
if not isinstance(mc, dict):
    fail("MC eval JSON is not an object")
raw_tasks = mc.get("tasks")
if not isinstance(raw_tasks, list):
    raw_tasks = mc.get("results", [])
if not isinstance(raw_tasks, list):
    fail("MC eval JSON has no task list")
raw_dict_tasks = [t for t in raw_tasks if isinstance(t, dict)]
if not raw_dict_tasks:
    fail("MC eval JSON has no task results")
actual_all_names = [str(t.get("task") or t.get("name") or "unknown") for t in raw_dict_tasks]
_check_exact_task_set(actual_all_names, expected_mc, "MC task set")
mc_tasks = [t for t in raw_dict_tasks if t.get("kind", "mc") != "generative"]
if not mc_tasks:
    fail("MC eval JSON has no MC task results")

def _pair_denominator(t, name, n_items):
    for key in ("n_pairs", "num_pairs", "total_pairs"):
        v = _finite_float(t.get(key))
        if v is not None and v > 0:
            return v
    for key in ("n_choices", "num_choices", "choices_per_item", "choice_count", "num_options"):
        v = _finite_float(t.get(key))
        if v is not None and v > 0:
            return n_items * v
    ch = MC_CHOICE_COUNTS.get(name)
    if ch is not None:
        return n_items * float(ch)
    return None

def _status_health_frac(t):
    raw = t.get("status_fraction")
    if isinstance(raw, dict):
        for key in ("unscored_fraction", "unscored", "truncated_fraction", "truncated"):
            v = _finite_float(raw.get(key))
            if v is not None and 0.0 <= v <= 1.0:
                return v
        return None
    v = _finite_float(raw)
    if v is None or not (0.0 <= v <= 1.0):
        return None
    # status_fraction is an error/unscored fraction. Never flip values > 0.5
    # (flipping 0.8 -> 0.2 silently passed catastrophically broken runs).
    return v

task_rows = {}
loop_task_vals = {r: [] for r in expected_loops}
mc_health_bad = []
for t in mc_tasks:
    name = str(t.get("task") or t.get("name") or "unknown")
    acc_norm = _finite_float(t.get("acc_norm"))
    if acc_norm is None:
        fail(f"MC task {name} missing finite acc_norm (mean_acc_norm required)")
    floor = mc_task_floors.get(name, MC_CHANCE.get(name, 0.0) + mc_margin)
    if acc_norm < floor:
        fail(
            f"MC task {name} acc_norm {acc_norm:.4f} < chance-adjusted floor {floor:.4f}"
        )
    n_items = _finite_float(t.get("n"))
    if n_items is None or n_items <= 0:
        fail(f"MC task {name} missing finite positive n counter")
    health = {}
    for key in ("items_fully_unscored", "unscored_count", "truncated_count"):
        if key not in t:
            fail(f"MC task {name} missing health counter {key}")
        iv = _finite_int(t.get(key))
        if iv is None or iv < 0:
            fail(f"MC task {name} non-finite/negative health counter {key}: {t.get(key)!r}")
        health[key] = iv
    n_pairs = _pair_denominator(t, name, n_items)
    fully_frac = _finite_float(t.get("fully_unscored_fraction"))
    if fully_frac is None:
        fully_frac = health["items_fully_unscored"] / n_items
    if fully_frac > mc_max_unscored:
        mc_health_bad.append(
            f"{name}:items_fully_unscored={health['items_fully_unscored']}/{int(n_items)} "
            f"({fully_frac:.4f}>{mc_max_unscored})"
        )
    unscored_frac = _finite_float(t.get("unscored_fraction"))
    status_frac = _status_health_frac(t)
    if unscored_frac is None and status_frac is not None:
        unscored_frac = status_frac
    if unscored_frac is None:
        if health["unscored_count"] == 0:
            unscored_frac = 0.0
        elif status_frac is not None:
            unscored_frac = status_frac
        elif n_pairs is None or n_pairs <= 0:
            fail(
                f"MC task {name} cannot determine pair denominator for "
                f"unscored_count={health['unscored_count']} (emit unscored_fraction/"
                f"status_fraction or n_pairs/n_choices)"
            )
        else:
            unscored_frac = health["unscored_count"] / n_pairs
    if unscored_frac > mc_max_unscored:
        mc_health_bad.append(
            f"{name}:unscored_count={health['unscored_count']} "
            f"(frac={unscored_frac:.4f}>{mc_max_unscored})"
        )
    trunc_frac = _finite_float(t.get("truncated_fraction"))
    if trunc_frac is None:
        if health["truncated_count"] == 0:
            trunc_frac = 0.0
        elif status_frac is not None:
            trunc_frac = status_frac
        elif n_pairs is None or n_pairs <= 0:
            fail(
                f"MC task {name} cannot determine pair denominator for "
                f"truncated_count={health['truncated_count']} (emit truncated_fraction/"
                f"status_fraction or n_pairs/n_choices)"
            )
        else:
            trunc_frac = health["truncated_count"] / n_pairs
    if trunc_frac > mc_max_truncated:
        mc_health_bad.append(
            f"{name}:truncated_count={health['truncated_count']} "
            f"(frac={trunc_frac:.4f}>{mc_max_truncated})"
        )
    ens = t.get("ensemble")
    per = ens.get("per_loop") if isinstance(ens, dict) else None
    if not isinstance(per, list) or not per:
        fail(f"MC task {name} missing ensemble.per_loop metrics")
    loop_map = {}
    loop_health = {}
    for pl in per:
        if not isinstance(pl, dict):
            fail(f"MC task {name} malformed per_loop entry")
        nl = _finite_int(pl.get("num_loops"))
        if nl is None:
            fail(f"MC task {name} non-integer per_loop num_loops={pl.get('num_loops')!r}")
        if nl in loop_map:
            fail(f"MC task {name} duplicate per-loop metric for r{nl}")
        val = _finite_float(pl.get("acc_norm"))
        if val is None:
            fail(f"MC task {name} missing finite acc_norm for r{nl} (raw acc fallback removed)")
        loop_map[nl] = val
        if "truncated_count" in pl or "unscored_count" in pl:
            lh = {}
            for key in ("truncated_count", "unscored_count"):
                if key not in pl:
                    fail(f"MC task {name} r{nl} missing per-loop health counter {key}")
                iv = _finite_int(pl.get(key))
                if iv is None or iv < 0:
                    fail(f"MC task {name} r{nl} bad per-loop health counter {key}={pl.get(key)!r}")
                lh[key] = iv
            loop_health[nl] = lh
    missing_loops = [r for r in expected_loops if r not in loop_map]
    extra_loops = [r for r in loop_map if r not in expected_loops]
    if missing_loops:
        fail(
            f"MC task {name} missing finite per-loop metric(s): "
            + ",".join(f"r{r}" for r in missing_loops)
        )
    if extra_loops:
        fail(
            f"MC task {name} has unexpected per-loop metric(s): "
            + ",".join(f"r{r}" for r in extra_loops)
        )
    for rloop in expected_loops:
        val = loop_map[rloop]
        if val < floor:
            fail(
                f"MC task {name} r{rloop} acc_norm {val:.4f} < chance-adjusted floor {floor:.4f}"
            )
        loop_task_vals[rloop].append(val)
        if rloop in loop_health:
            lh = loop_health[rloop]
            if n_pairs is not None and n_pairs > 0:
                if lh["unscored_count"] / n_pairs > mc_max_unscored:
                    mc_health_bad.append(
                        f"{name}:r{rloop}:unscored_count={lh['unscored_count']} "
                        f"(frac={lh['unscored_count']/n_pairs:.4f})"
                    )
                if lh["truncated_count"] / n_pairs > mc_max_truncated:
                    mc_health_bad.append(
                        f"{name}:r{rloop}:truncated_count={lh['truncated_count']} "
                        f"(frac={lh['truncated_count']/n_pairs:.4f})"
                    )
    task_rows[name] = {"acc_norm": acc_norm, "floor": floor, "loops": loop_map}
if mc_health_bad:
    fail("MC unscored/truncated fraction exceeded: " + "; ".join(mc_health_bad))

top_mc = _finite_float(mc.get("mean_acc_norm"))
if top_mc is None:
    top_mc = sum(r["acc_norm"] for r in task_rows.values()) / len(task_rows)
if not math.isfinite(top_mc) or top_mc < mc_min:
    fail(f"MC mean_acc_norm {top_mc:.4f} < {mc_min}")

mc_loop_means = {}
for rloop in expected_loops:
    vals = loop_task_vals[rloop]
    if len(vals) != len(task_rows) or not vals:
        fail(f"missing MC task values for loop r{rloop}")
    mean_loop = sum(vals) / len(vals)
    floor = mc_loop_floors.get(rloop, mc_min)
    if mean_loop < floor:
        fail(f"MC loop r{rloop} mean_acc_norm {mean_loop:.4f} < {floor}")
    mc_loop_means[rloop] = mean_loop

print(f"[hard-gate:{stage}] MC per-task/per-loop summary (mean_acc_norm floor={mc_min}):")
loop_hdr = " ".join(f"r{r}={mc_loop_means[r]:.4f}" for r in expected_loops)
for name in sorted(task_rows):
    row = task_rows[name]
    loop_txt = " ".join(f"r{r}={row['loops'][r]:.4f}" for r in expected_loops)
    print(f"  MC {name:14s} acc_norm={row['acc_norm']:.4f} floor={row['floor']:.4f} | {loop_txt}")
print(f"  MC {'MEAN':14s} acc_norm={top_mc:.4f} | {loop_hdr}")

# ---- Reasoning gate: exact tasks, finite counters, floors, think metrics ----
reas = load(reas_path)
if not isinstance(reas, dict):
    fail("reasoning eval JSON is not an object")
runs = reas.get("runs")
task_floor_vals = {}
loop_acc_means = {}
loop_extract_means = {}
loop_think_open_means = {}
loop_closed_means = {}
loop_forced_means = {}
all_reas_metrics = []

def _mode_flag():
    mode = str(think_required_s or "auto").strip().lower()
    if mode in ("1", "true", "yes", "on", "required"):
        return True
    if mode in ("0", "false", "no", "off", "plain", "none"):
        return False
    metas = [reas.get("think_mode"), reas.get("math_format")]
    if isinstance(runs, list):
        for rr in runs:
            if isinstance(rr, dict):
                metas += [rr.get("think_mode"), rr.get("math_format")]
                if isinstance(rr.get("tasks"), list):
                    for tt in rr["tasks"]:
                        if isinstance(tt, dict):
                            metas += [tt.get("think_mode"), tt.get("math_format")]
    vals = [str(v).strip().lower() for v in metas if v is not None and str(v).strip()]
    if any(v in ("required", "optional") for v in vals):
        return True
    if any(v in ("none", "plain") for v in vals):
        return False
    return closed_think_min > 0.0

THINK_REQUIRED = _mode_flag()

def _parse_think_metrics(t, name, loop_label):
    n_val = _finite_float(t.get("n"))
    if n_val is None or n_val <= 0:
        fail(f"reasoning task {name}{loop_label} missing finite positive n counter")
    n_think_open = None
    if "n_think_open" in t:
        n_think_open = _finite_int(t.get("n_think_open"))
        if n_think_open is None or n_think_open < 0:
            fail(f"reasoning task {name}{loop_label} bad n_think_open={t.get('n_think_open')!r}")
        if n_think_open > n_val:
            fail(f"reasoning task {name}{loop_label} n_think_open={n_think_open} > n={n_val}")
    think_open_rate = _finite_float(t.get("think_open_rate"))
    if think_open_rate is None:
        if "think_open_rate" in t:
            fail(f"reasoning task {name}{loop_label} non-finite think_open_rate")
        if n_think_open is None:
            fail(f"reasoning task {name}{loop_label} missing think_open_rate/n_think_open counter")
        think_open_rate = n_think_open / n_val
    if not (0.0 <= think_open_rate <= 1.0):
        fail(f"reasoning task {name}{loop_label} think_open_rate out of range: {think_open_rate}")
    closed_given_open = None
    explicit_closed = False
    if "closed_given_open" in t:
        explicit_closed = True
        if t.get("closed_given_open") is None:
            if think_open_rate > 0.0:
                fail(
                    f"reasoning task {name}{loop_label} closed_given_open is null "
                    f"with think_open_rate={think_open_rate:.4f}"
                )
            closed_given_open = None
        else:
            closed_given_open = _finite_float(t.get("closed_given_open"))
            if closed_given_open is None or not (0.0 <= closed_given_open <= 1.0):
                fail(f"reasoning task {name}{loop_label} bad closed_given_open={t.get('closed_given_open')!r}")
    if closed_given_open is None and not explicit_closed:
        if "n_think_unclosed" not in t:
            fail(f"reasoning task {name}{loop_label} missing closed_given_open/n_think_unclosed counter")
        n_unclosed = _finite_int(t.get("n_think_unclosed"))
        if n_unclosed is None or n_unclosed < 0:
            fail(f"reasoning task {name}{loop_label} bad n_think_unclosed={t.get('n_think_unclosed')!r}")
        if n_think_open is not None and n_unclosed > n_think_open:
            fail(f"reasoning task {name}{loop_label} n_think_unclosed={n_unclosed} > n_think_open={n_think_open}")
        if n_think_open is not None:
            closed_given_open = (n_think_open - n_unclosed) / n_think_open if n_think_open > 0 else None
    forced_close_rate = _finite_float(t.get("forced_close_rate"))
    if forced_close_rate is None:
        if "forced_close_rate" in t:
            fail(f"reasoning task {name}{loop_label} non-finite forced_close_rate")
        if "n_forced_close" in t:
            n_forced = _finite_int(t.get("n_forced_close"))
            if n_forced is None or n_forced < 0:
                fail(f"reasoning task {name}{loop_label} bad n_forced_close={t.get('n_forced_close')!r}")
            if n_think_open is not None and n_think_open > 0:
                forced_close_rate = n_forced / n_think_open
            else:
                forced_close_rate = 0.0 if n_forced == 0 else 1.0
        else:
            fail(f"reasoning task {name}{loop_label} missing forced_close_rate/n_forced_close counter")
    if not (0.0 <= forced_close_rate <= 1.0):
        fail(f"reasoning task {name}{loop_label} forced_close_rate out of range: {forced_close_rate}")
    if "closed_think_rate" in t:
        ctr = _finite_float(t.get("closed_think_rate"))
        if ctr is None or not (0.0 <= ctr <= 1.0):
            fail(f"reasoning task {name}{loop_label} bad closed_think_rate={t.get('closed_think_rate')!r}")
    return think_open_rate, closed_given_open, forced_close_rate

def _check_reas_task(name, acc, extract, think_open_rate, closed_given_open, forced, loop_label):
    floor = reas_task_floors.get(name, REASONING_CHANCE.get(name, 0.0) + reas_margin)
    if acc < floor:
        fail(
            f"reasoning task {name}{loop_label} acc {acc:.4f} < "
            f"chance-adjusted floor {floor:.4f}"
        )
    if extract < reas_min_extract:
        fail(
            f"reasoning task {name}{loop_label} extract_rate {extract:.4f} < {reas_min_extract}"
        )
    if forced > forced_close_max:
        fail(
            f"reasoning task {name}{loop_label} forced_close_rate {forced:.4f} > {forced_close_max}"
        )
    if THINK_REQUIRED and think_open_rate < think_open_min:
        fail(
            f"reasoning task {name}{loop_label} think_open_rate {think_open_rate:.4f} < {think_open_min}"
        )
    if think_open_rate > 0.0 or THINK_REQUIRED:
        if closed_given_open is None:
            fail(
                f"reasoning task {name}{loop_label} closed_given_open missing for "
                f"think_open_rate={think_open_rate:.4f}"
            )
        if closed_given_open < closed_given_open_min:
            fail(
                f"reasoning task {name}{loop_label} closed_given_open {closed_given_open:.4f} < "
                f"{closed_given_open_min}"
            )

if isinstance(runs, list) and runs:
    run_by_loop = {}
    for r in runs:
        if not isinstance(r, dict):
            fail("malformed reasoning run entry")
        nl = _finite_int(r.get("num_loops"))
        if nl is None:
            fail(f"reasoning run has non-integer/missing num_loops={r.get('num_loops')!r}")
        if nl in run_by_loop:
            fail(f"reasoning runs contain duplicate loop r{nl}")
        run_by_loop[nl] = r
    missing_loops = [r for r in expected_loops if r not in run_by_loop]
    extra_loops = [r for r in run_by_loop if r not in expected_loops]
    if missing_loops:
        fail("reasoning runs missing expected loop(s): " + ",".join(f"r{r}" for r in missing_loops))
    if extra_loops:
        fail("reasoning runs contain unexpected loop(s): " + ",".join(f"r{r}" for r in extra_loops))
    for rloop in expected_loops:
        tasks = run_by_loop[rloop].get("tasks")
        if not isinstance(tasks, list) or not tasks:
            fail(f"reasoning r{rloop} task breakdown missing or empty")
        actual_names = []
        for t in tasks:
            if not isinstance(t, dict):
                fail(f"malformed reasoning task entry at r{rloop}")
            actual_names.append(str(t.get("task") or t.get("name") or "unknown"))
        _check_exact_task_set(actual_names, expected_reas, f"reasoning r{rloop} task set")
        accs, exts, think_opens, closeds, forceds = [], [], [], [], []
        for t in tasks:
            name = str(t.get("task") or t.get("name") or "unknown")
            acc = _finite_float(t.get("acc"))
            ext = _finite_float(t.get("extract_rate"))
            if acc is None or ext is None:
                fail(
                    f"reasoning task {name} r{rloop} has non-finite or missing "
                    f"acc/extract_rate"
                )
            think_open_rate, closed_given_open, forced = _parse_think_metrics(t, name, f" r{rloop}")
            _check_reas_task(
                name, acc, ext, think_open_rate, closed_given_open, forced, f" r{rloop}"
            )
            accs.append(acc)
            exts.append(ext)
            think_opens.append(think_open_rate)
            if closed_given_open is not None:
                closeds.append(closed_given_open)
            forceds.append(forced)
            all_reas_metrics.append(
                (name, rloop, acc, ext, think_open_rate, closed_given_open, forced)
            )
            task_floor_vals.setdefault(name, []).append(acc)
        mean_acc_l = sum(accs) / len(accs)
        mean_ext_l = sum(exts) / len(exts)
        mean_open_l = sum(think_opens) / len(think_opens)
        mean_closed_l = sum(closeds) / len(closeds) if closeds else None
        mean_forced_l = sum(forceds) / len(forceds)
        floor = reas_loop_floors.get(rloop, reas_min_acc)
        if mean_acc_l < floor:
            fail(f"reasoning loop r{rloop} mean acc {mean_acc_l:.4f} < {floor}")
        if mean_ext_l < reas_min_extract:
            fail(f"reasoning loop r{rloop} extract {mean_ext_l:.4f} < {reas_min_extract}")
        if mean_forced_l > forced_close_max:
            fail(
                f"reasoning loop r{rloop} forced_close_rate {mean_forced_l:.4f} > {forced_close_max}"
            )
        if THINK_REQUIRED and mean_open_l < think_open_min:
            fail(
                f"reasoning loop r{rloop} think_open_rate {mean_open_l:.4f} < {think_open_min}"
            )
        if (mean_open_l > 0.0 or THINK_REQUIRED) and (
            mean_closed_l is None or mean_closed_l < closed_given_open_min
        ):
            fail(
                f"reasoning loop r{rloop} closed_given_open {mean_closed_l!r} < "
                f"{closed_given_open_min}"
            )
        loop_acc_means[rloop] = mean_acc_l
        loop_extract_means[rloop] = mean_ext_l
        loop_think_open_means[rloop] = mean_open_l
        if mean_closed_l is not None:
            loop_closed_means[rloop] = mean_closed_l
        loop_forced_means[rloop] = mean_forced_l
    mean_acc = sum(loop_acc_means.values()) / len(loop_acc_means)
    mean_extract = sum(loop_extract_means.values()) / len(loop_extract_means)
    mean_open = sum(loop_think_open_means.values()) / len(loop_think_open_means)
    mean_closed = (
        sum(loop_closed_means.values()) / len(loop_closed_means)
        if loop_closed_means
        else None
    )
    mean_forced = sum(loop_forced_means.values()) / len(loop_forced_means)
else:
    tasks = reas.get("tasks") if isinstance(reas.get("tasks"), list) else []
    if tasks:
        actual_names = []
        for t in tasks:
            if not isinstance(t, dict):
                continue
            actual_names.append(str(t.get("task") or t.get("name") or "unknown"))
        _check_exact_task_set(actual_names, expected_reas, "reasoning task set")
        accs, exts, think_opens, closeds, forceds = [], [], [], [], []
        for t in tasks:
            name = str(t.get("task") or t.get("name") or "unknown")
            acc = _finite_float(t.get("acc"))
            ext = _finite_float(t.get("extract_rate"))
            if acc is None or ext is None:
                fail(f"reasoning task {name} has non-finite or missing acc/extract_rate")
            think_open_rate, closed_given_open, forced = _parse_think_metrics(t, name, "")
            _check_reas_task(name, acc, ext, think_open_rate, closed_given_open, forced, "")
            accs.append(acc)
            exts.append(ext)
            think_opens.append(think_open_rate)
            if closed_given_open is not None:
                closeds.append(closed_given_open)
            forceds.append(forced)
            task_floor_vals.setdefault(name, []).append(acc)
            all_reas_metrics.append(
                (name, 0, acc, ext, think_open_rate, closed_given_open, forced)
            )
        mean_acc = sum(accs) / len(accs)
        mean_extract = sum(exts) / len(exts)
        mean_open = sum(think_opens) / len(think_opens)
        mean_closed = sum(closeds) / len(closeds) if closeds else None
        mean_forced = sum(forceds) / len(forceds)
    else:
        mean_acc = _finite_float(reas.get("mean_acc"))
        if mean_acc is None:
            mean_acc = 0.0
        mean_extract = _finite_float(reas.get("mean_extract_rate"))
        if mean_extract is None:
            mean_extract = 0.0
        mean_open = 0.0
        mean_closed = None
        mean_forced = 0.0

if not math.isfinite(mean_acc) or mean_acc < reas_min_acc:
    fail(f"reasoning acc {mean_acc:.4f} < {reas_min_acc}")
if not math.isfinite(mean_extract) or mean_extract < reas_min_extract:
    fail(f"reasoning extract {mean_extract:.4f} < {reas_min_extract}")
if not math.isfinite(mean_forced) or mean_forced > forced_close_max:
    fail(f"reasoning forced_close_rate {mean_forced:.4f} > {forced_close_max}")
if THINK_REQUIRED and mean_open < think_open_min:
    fail(f"reasoning think_open_rate {mean_open:.4f} < {think_open_min}")
if (mean_open > 0.0 or THINK_REQUIRED) and (
    mean_closed is None or mean_closed < closed_given_open_min
):
    fail(f"reasoning closed_given_open {mean_closed!r} < {closed_given_open_min}")

print(
    f"[hard-gate:{stage}] reasoning per-task/per-loop summary "
    f"(closed_given_open_min={closed_given_open_min}, think_required={THINK_REQUIRED}):"
)
for name in sorted(task_floor_vals):
    vals = task_floor_vals[name]
    floor = reas_task_floors.get(name, REASONING_CHANCE.get(name, 0.0) + reas_margin)
    print(
        f"  REAS {name:14s} mean_acc={sum(vals)/len(vals):.4f} floor={floor:.4f} "
        f"loops={len(vals)}"
    )
for rloop in expected_loops:
    if rloop in loop_acc_means:
        closed_txt = (
            f"{loop_closed_means[rloop]:.4f}"
            if rloop in loop_closed_means
            else "n/a(plain)"
        )
        print(
            f"  REAS loop r{rloop}: acc={loop_acc_means[rloop]:.4f} "
            f"extract={loop_extract_means[rloop]:.4f} "
            f"think_open={loop_think_open_means[rloop]:.4f} "
            f"closed_given_open={closed_txt} "
            f"forced_close={loop_forced_means[rloop]:.4f}"
        )
closed_summary_txt = f"{mean_closed:.4f}" if mean_closed is not None else "n/a(plain)"
print(
    f"hard-gate PASS: stage={stage} mc_acc_norm={top_mc:.4f} "
    f"reas_acc={mean_acc:.4f} extract={mean_extract:.4f} "
    f"think_open={mean_open:.4f} closed_given_open={closed_summary_txt} "
    f"forced_close={mean_forced:.4f}"
)
GATE_PYEOF
}

hard_gate() {
  local ckpt="${1:-$S3B_DIR/ckpt_final.pt}"
  local stage="${2:-stage3b}"
  local soft="${3:-0}"
  local prefix="gate"
  if [[ "$stage" != "stage3b" ]]; then prefix="gate_${stage}"; fi
  if [[ "$DRY_RUN" != "1" && ! -f "$ckpt" ]]; then
    echo "error: hard_gate($stage): checkpoint missing: $ckpt" >&2
    exit 2
  fi
  local soft_rc=0
  if [[ "$GATE_CHAT_SMOKE" == "1" ]]; then
    local chat_args=(--checkpoint "$ckpt" --gate
      --max-new-tokens "$GATE_CHAT_MAX_NEW_TOKENS"
      --max-rep-loops "$GATE_CHAT_MAX_REP_LOOPS"
      --out "$EVAL_DIR/${prefix}_chat_smoke.md"
      --out-json "$EVAL_DIR/${prefix}_chat_smoke.json")
    if _is_positive_number "$GATE_CHAT_MAX_TRUNCATED_FRAC"; then
      # eval_chat_smoke defaults to failing on any truncation; disable its
      # hard fail so the embedded frac threshold is the single authority.
      chat_args+=(--no-fail-on-truncation)
    fi
    if run "$PY" eval_chat_smoke.py "${chat_args[@]}"; then
      :
    else
      soft_rc=$?
      if [[ "$soft" == "1" ]]; then return "$soft_rc"; fi
      exit "$soft_rc"
    fi
  fi
  if run "$PY" eval_mc.py --checkpoint "$ckpt" --variant "$VARIANT" \
    --bos off \
    --tasks "$GATE_MC_TASKS" --limit "$GATE_LIMIT" \
    --loop-ensemble "$EVAL_NUM_LOOPS" \
    --out-json "$EVAL_DIR/${prefix}_mc.json"; then
    :
  else
    soft_rc=$?
    if [[ "$soft" == "1" ]]; then return "$soft_rc"; fi
    exit "$soft_rc"
  fi
  if run "$PY" eval_reasoning.py --checkpoint "$ckpt" \
    --tasks "$GATE_REASONING_TASKS" --limit "$GATE_LIMIT" \
    --num-loops "$EVAL_NUM_LOOPS" \
    --output "$EVAL_DIR/${prefix}_reasoning.json"; then
    :
  else
    soft_rc=$?
    if [[ "$soft" == "1" ]]; then return "$soft_rc"; fi
    exit "$soft_rc"
  fi
  local gate_rc=0
  if _gate_check_json \
    "$EVAL_DIR/${prefix}_mc.json" "$EVAL_DIR/${prefix}_reasoning.json" \
    "$EVAL_DIR/${prefix}_chat_smoke.json" "$stage" \
    "$GATE_MC_TASKS" "$GATE_REASONING_TASKS" "$GATE_CHAT_SMOKE"; then
    gate_rc=0
  else
    gate_rc=$?
  fi
  if [[ "$gate_rc" != "0" ]]; then
    if [[ "$soft" == "1" ]]; then return "$gate_rc"; fi
    exit "$gate_rc"
  fi
  return 0
}

# ----------------------------- optional on-policy GKD -----------------------------
# Runs only when ENABLE_GKD=1 AND an online vLLM teacher URL is configured.
# The provenance marker is written BEFORE training and verified before any
# resume/skip; unmarked pre-existing resume dirs are rejected.
optional_gkd() {
  [[ "$ENABLE_GKD" == "1" ]] || return 0
  if [[ -n "$GKD_TEACHER_LOGITS_DIR" ]]; then
    echo "error: on-policy GKD requires GKD_TEACHER_VLLM_URL, not GKD_TEACHER_LOGITS_DIR" >&2
    exit 2
  fi
  if [[ -z "$GKD_TEACHER_VLLM_URL" ]]; then
    echo "[gkd] ENABLE_GKD=1 but GKD_TEACHER_VLLM_URL is unset; skipping on-policy GKD cleanly."
    return 0
  fi
  local marker="$GKD_DIR/.stage3b_source.json"
  local gkd_prompts="$GKD_PROMPTS"
  [[ -z "$gkd_prompts" ]] && gkd_prompts="$DATA_DIR/stage3b.jsonl"
  local prov_args=(
    file:source_ckpt="$S3B_DIR/ckpt_final.pt"
    file:prompts="$gkd_prompts"
    cfg:stage=gkd
    cfg:variant="$VARIANT"
    cfg:kl_mode="$GKD_KL_MODE"
    cfg:teacher_vllm_url="$GKD_TEACHER_VLLM_URL"
    cfg:max_new_tokens="$GKD_MAX_NEW_TOKENS"
    cfg:max_tokens="$GKD_MAX_TOKENS"
    cfg:lr="$GKD_LR"
    cfg:optimizer="$GKD_OPTIMIZER"
    cfg:weight_decay="$GKD_WEIGHT_DECAY"
    cfg:engram_lr_mult="$GKD_ENGRAM_LR_MULT"
    cfg:min_loops="$GKD_MIN_LOOPS"
    cfg:max_loops="$GKD_MAX_LOOPS"
    cfg:seq_len="$GKD_SEQ_LEN"
    cfg:batch_size="$GKD_BATCH_SIZE"
    cfg:grad_accum="$GKD_GRAD_ACCUM"
    cfg:lr_schedule="$GKD_LR_SCHEDULE"
  )
  local have_artifacts=0
  if [[ -f "$GKD_DIR/ckpt_final.pt" ]] || _has_resume_ckpt "$GKD_DIR"; then
    have_artifacts=1
  fi
  if [[ "$DRY_RUN" != "1" && "$have_artifacts" == "1" ]]; then
    if ! _verify_provenance_marker "$marker" "${prov_args[@]}"; then
      if [[ ! -f "$marker" ]]; then
        echo "error: [gkd] unmarked pre-existing GKD resume dir ($GKD_DIR); refusing to reuse stale GKD checkpoint. Use a fresh --work-root or remove $GKD_DIR." >&2
      else
        echo "error: [gkd] stale GKD checkpoint: provenance mismatch against $marker; refusing resume." >&2
      fi
      exit 2
    fi
    if [[ "$RESUME" == "1" && -f "$GKD_DIR/ckpt_final.pt" ]]; then
      echo "[gkd] --resume: found $GKD_DIR/ckpt_final.pt with verified Stage 3b source metadata; skipping completed stage."
      GKD_READY=1
      return 0
    fi
    if [[ "$RESUME" != "1" ]]; then
      echo "error: [gkd] existing GKD artifacts in $GKD_DIR; use --resume or a fresh --work-root" >&2
      exit 2
    fi
  fi
  if [[ "$DRY_RUN" != "1" && "$RESUME" == "1" && -f "$marker" && "$have_artifacts" == "0" ]]; then
    _require_provenance_match "gkd" "$marker" "${prov_args[@]}" || exit 2
  fi
  local kd_damp_args=()
  if grep -q -- '--embed-lr-mult' train_kd.py; then
    kd_damp_args+=(--embed-lr-mult "$GKD_EMBED_LR_MULT")
  fi
  if grep -q -- '--engram-ple-lr-mult' train_kd.py; then
    kd_damp_args+=(--engram-ple-lr-mult "$GKD_ENGRAM_PLE_LR_MULT")
  fi
  if [[ "$DRY_RUN" != "1" ]]; then
    mkdir -p "$GKD_DIR"
    if [[ ! -f "$marker" ]] || ! _dir_has_ckpt_artifacts "$GKD_DIR"; then
      _write_provenance_marker "$marker" "${prov_args[@]}"
    fi
  fi
  local kd_args=(--student-ckpt "$S3B_DIR/ckpt_final.pt" --variant "$VARIANT"
    --out-dir "$GKD_DIR" --on-policy-gkd --kl-mode "$GKD_KL_MODE"
    --teacher-vllm-url "$GKD_TEACHER_VLLM_URL"
    --gkd-prompts "$gkd_prompts"
    --gkd-max-new-tokens "$GKD_MAX_NEW_TOKENS"
    --max-tokens "$GKD_MAX_TOKENS" --lr "$GKD_LR" --dtype "$DTYPE"
    --optimizer "$GKD_OPTIMIZER" --weight-decay "$GKD_WEIGHT_DECAY"
    --engram-lr-mult "$GKD_ENGRAM_LR_MULT"
    --min-loops "$GKD_MIN_LOOPS" --max-loops "$GKD_MAX_LOOPS"
    --seq-len "$GKD_SEQ_LEN" --batch-size "$GKD_BATCH_SIZE"
    --grad-accum "$GKD_GRAD_ACCUM" --lr-schedule "$GKD_LR_SCHEDULE"
    "${kd_damp_args[@]}")
  [[ "$RESUME" == "1" ]] && kd_args+=(--resume auto)
  if run "$PY" train_kd.py "${kd_args[@]}"; then
    if [[ "$DRY_RUN" == "1" ]]; then
      GKD_READY=1
      return 0
    fi
    if [[ ! -f "$GKD_DIR/ckpt_final.pt" ]]; then
      echo "error: GKD completed but $GKD_DIR/ckpt_final.pt is missing" >&2
      exit 1
    fi
    GKD_READY=1
  else
    return $?
  fi
}

# ----------------------------- optional Stage 3c RFT -----------------------------
# Off by default. Rollout generation provenance is hash-checked and resume-safe;
# the SFT budget is derived from stage3c_rft_manifest.json (1-2 epochs) using the
# stage3b preset recipe. The main flow gates 3c comparatively vs 3b and falls
# back to 3b instead of aborting.
_validate_rft_manifest() {
  local manifest="$1"
  local base_ckpt="$2"
  if [[ ! -f "$manifest" ]]; then
    echo "error: [rft] manifest missing: $manifest" >&2
    return 2
  fi
  "$PY" - "$manifest" "$base_ckpt" "$VARIANT" "$RFT_NUM_SAMPLES" \
    "$RFT_TEMPERATURE" "$RFT_TOP_P" "$RFT_MAX_NEW_TOKENS" "$RFT_MAX_PER_PROMPT" \
    "$RFT_THINK_MODE" "$RFT_SEED" "$RFT_REPLAY_3A_FRAC" "$RFT_NUM_LOOPS" <<'PYEOF'
import json
import math
import os
import sys

(
    manifest_path, base_ckpt, variant, num_samples, temperature, top_p,
    max_new_tokens, max_per_prompt, think_mode, seed, replay_frac, num_loops,
) = sys.argv[1:13]
try:
    with open(manifest_path, encoding="utf-8") as f:
        meta = json.load(f)
except Exception as exc:
    raise SystemExit(f"error: [rft] cannot read manifest {manifest_path}: {exc}")
if not isinstance(meta, dict):
    raise SystemExit("error: [rft] manifest is not a JSON object")
if str(meta.get("status", "")) == "aborted_kept_rows_zero":
    raise SystemExit("error: [rft] manifest status is aborted_kept_rows_zero")
kept = meta.get("kept_rows")
if not isinstance(kept, int) or isinstance(kept, bool) or kept <= 0:
    raise SystemExit(f"error: [rft] manifest kept_rows invalid: {kept!r}")
ckpt = meta.get("ckpt")
if not isinstance(ckpt, str) or not ckpt:
    raise SystemExit("error: [rft] manifest missing ckpt provenance")
if os.path.realpath(ckpt) != os.path.realpath(base_ckpt):
    raise SystemExit(
        f"error: [rft] manifest ckpt={ckpt!r} does not match base checkpoint {base_ckpt!r}"
    )
if str(meta.get("variant")) != str(variant):
    raise SystemExit(f"error: [rft] manifest variant={meta.get('variant')!r} != {variant!r}")
def _int_match(key, expected):
    got = meta.get(key)
    if isinstance(got, bool) or not isinstance(got, (int, float)) or int(got) != int(expected):
        raise SystemExit(f"error: [rft] manifest {key}={got!r} != {expected!r}")
def _float_match(key, expected, tol=1e-9):
    got = meta.get(key)
    if isinstance(got, bool) or not isinstance(got, (int, float)) or not math.isfinite(float(got)):
        raise SystemExit(f"error: [rft] manifest {key}={got!r} invalid")
    if abs(float(got) - float(expected)) > tol:
        raise SystemExit(f"error: [rft] manifest {key}={got!r} != {expected!r}")
_int_match("num_samples", num_samples)
_float_match("temperature", temperature)
_float_match("top_p", top_p)
_int_match("max_new_tokens", max_new_tokens)
_int_match("max_per_prompt", max_per_prompt)
_int_match("seed", seed)
if str(meta.get("think_mode")) != str(think_mode):
    raise SystemExit(
        f"error: [rft] manifest think_mode={meta.get('think_mode')!r} != {think_mode!r}"
    )
if str(num_loops).strip():
    got_loops = meta.get("num_loops")
    if isinstance(got_loops, bool) or not isinstance(got_loops, (int, float)) or int(got_loops) != int(float(num_loops)):
        raise SystemExit(f"error: [rft] manifest num_loops={got_loops!r} != {num_loops!r}")
replay = meta.get("replay")
if isinstance(replay, dict) and "replay_3a_frac_requested" in replay:
    got = replay.get("replay_3a_frac_requested")
    if isinstance(got, bool) or not isinstance(got, (int, float)) or abs(float(got) - float(replay_frac)) > 1e-9:
        raise SystemExit(
            f"error: [rft] manifest replay_3a_frac={got!r} != {replay_frac!r}"
        )
PYEOF
}

# Derive 1-2 epoch S3C token/step budgets from stage3c_rft_manifest.json.
_derive_s3c_budget() {
  local manifest="$1"
  S3C_DERIVED_TOKENS=""
  S3C_DERIVED_STEPS=""
  if [[ -f "$manifest" ]]; then
    local out
    if ! out="$("$PY" - "$manifest" "$S3C_EPOCHS" "$BATCH_SIZE" "$GRAD_ACCUM" "$RFT_REPLAY_3A_FRAC" <<'PYEOF'
import json
import math
import sys

manifest_path, epochs_s, batch_s, accum_s, replay_s = sys.argv[1:6]
epochs = float(epochs_s)
batch = int(batch_s)
accum = int(accum_s)
if not math.isfinite(epochs) or epochs <= 0:
    raise SystemExit("bad S3C_EPOCHS")
if batch <= 0 or accum <= 0:
    raise SystemExit("bad batch/accum")
with open(manifest_path, encoding="utf-8") as f:
    meta = json.load(f)
kept = meta.get("kept_rows")
if isinstance(kept, bool) or not isinstance(kept, int) or kept <= 0:
    raise SystemExit(f"bad manifest kept_rows: {kept!r}")
pct = meta.get("kept_assistant_token_percentiles")
if not isinstance(pct, dict):
    raise SystemExit("manifest missing kept_assistant_token_percentiles")
mean = pct.get("mean")
if not isinstance(mean, (int, float)) or isinstance(mean, bool) or not math.isfinite(float(mean)) or float(mean) <= 0:
    for k in ("p50", "p90"):
        v = pct.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) and float(v) > 0:
            mean = v
            break
if not isinstance(mean, (int, float)) or isinstance(mean, bool) or not math.isfinite(float(mean)) or float(mean) <= 0:
    raise SystemExit("manifest missing usable assistant token stats")
replay = meta.get("replay")
rfrac = replay.get("replay_3a_frac_requested") if isinstance(replay, dict) else replay_s
try:
    rfrac = float(rfrac)
except (TypeError, ValueError):
    rfrac = 0.0
if not math.isfinite(rfrac) or rfrac < 0 or rfrac >= 1:
    rfrac = 0.0
final_rows = kept / (1.0 - rfrac) if rfrac > 0 else float(kept)
tokens = int(math.ceil(epochs * final_rows * float(mean)))
steps = int(math.ceil(epochs * final_rows / float(batch * accum)))
print(tokens, max(1, steps))
PYEOF
    )"; then
      if [[ "$DRY_RUN" == "1" ]]; then
        # Dry-run with no completed manifest yet: conservative preview only.
        out="$(awk -v e="$S3C_EPOCHS" -v r="$RFT_MAX_KEPT_ROWS" -v n="$RFT_MAX_NEW_TOKENS" -v b="$BATCH_SIZE" -v a="$GRAD_ACCUM" 'BEGIN { tok=int(e*r*n + 0.999999); if (tok < 1) tok=1; st=int(e*r/(b*a) + 0.999999); if (st < 1) st=1; printf "%d %d\n", tok, st }')"
      else
        echo "error: [rft] cannot derive S3C budget from $manifest" >&2
        return 2
      fi
    fi
    if [[ "$DRY_RUN" == "1" && -z "${out// /}" ]]; then
      out="$(awk -v e="$S3C_EPOCHS" -v r="$RFT_MAX_KEPT_ROWS" -v n="$RFT_MAX_NEW_TOKENS" -v b="$BATCH_SIZE" -v a="$GRAD_ACCUM" 'BEGIN { tok=int(e*r*n + 0.999999); if (tok < 1) tok=1; st=int(e*r/(b*a) + 0.999999); if (st < 1) st=1; printf "%d %d\n", tok, st }')"
    fi
    read -r S3C_DERIVED_TOKENS S3C_DERIVED_STEPS <<< "$out"
  else
    if [[ "$DRY_RUN" == "1" ]]; then
      read -r S3C_DERIVED_TOKENS S3C_DERIVED_STEPS <<< "$(awk -v e="$S3C_EPOCHS" -v r="$RFT_MAX_KEPT_ROWS" -v n="$RFT_MAX_NEW_TOKENS" -v b="$BATCH_SIZE" -v a="$GRAD_ACCUM" 'BEGIN { tok=int(e*r*n + 0.999999); if (tok < 1) tok=1; st=int(e*r/(b*a) + 0.999999); if (st < 1) st=1; printf "%d %d\n", tok, st }')"
      echo "[rft] dry-run: no manifest yet; preview budget from config bounds (tokens=$S3C_DERIVED_TOKENS steps=$S3C_DERIVED_STEPS)" >&2
    else
      echo "error: [rft] manifest missing: $manifest; cannot derive stage3c budget" >&2
      return 2
    fi
  fi
  [[ -n "$S3C_DERIVED_TOKENS" && -n "$S3C_DERIVED_STEPS" ]] || return 2
  if [[ -n "$S3C_MAX_TOKENS" ]]; then S3C_DERIVED_TOKENS="$S3C_MAX_TOKENS"; fi
  if [[ -n "$S3C_MAX_STEPS" ]]; then S3C_DERIVED_STEPS="$S3C_MAX_STEPS"; fi
  return 0
}

optional_rft() {
  [[ "$ENABLE_RFT" == "1" ]] || return 0
  local base_ckpt="$S3B_DIR/ckpt_final.pt"
  if [[ "$GKD_READY" == "1" && ( "$DRY_RUN" == "1" || -f "$GKD_DIR/ckpt_final.pt" ) ]]; then
    base_ckpt="$GKD_DIR/ckpt_final.pt"
  fi
  local rft_jsonl="$RFT_OUT_DIR/stage3c_rft.jsonl"
  local manifest="$RFT_OUT_DIR/stage3c_rft_manifest.json"
  local gen_marker="$RFT_OUT_DIR/.rft_provenance.json"
  local gen_prov_args=(
    file:base_ckpt="$base_ckpt"
    cfg:stage=rft_generation
    cfg:variant="$VARIANT"
    cfg:num_samples="$RFT_NUM_SAMPLES"
    cfg:temperature="$RFT_TEMPERATURE"
    cfg:top_p="$RFT_TOP_P"
    cfg:max_new_tokens="$RFT_MAX_NEW_TOKENS"
    cfg:max_per_prompt="$RFT_MAX_PER_PROMPT"
    cfg:replay_3a_frac="$RFT_REPLAY_3A_FRAC"
    cfg:think_mode="$RFT_THINK_MODE"
    cfg:seed="$RFT_SEED"
    cfg:max_prompts="$RFT_MAX_PROMPTS"
    cfg:max_kept_rows="$RFT_MAX_KEPT_ROWS"
    cfg:prompts="$RFT_PROMPTS"
    cfg:num_loops="$RFT_NUM_LOOPS"
  )
  local skip_all=0
  if [[ "$RESUME" == "1" && "$DRY_RUN" != "1" && -f "$S3C_DIR/ckpt_final.pt" ]]; then
    skip_all=1
  fi
  local gen_needed=1
  if [[ "$skip_all" == "1" ]]; then
    gen_needed=0
  elif [[ "$RESUME" == "1" && "$DRY_RUN" != "1" && -s "$rft_jsonl" ]]; then
    if ! _validate_rft_manifest "$manifest" "$base_ckpt"; then
      echo "error: [rft] --resume found existing $rft_jsonl but manifest validation failed" >&2
      exit 2
    fi
    if [[ -f "$gen_marker" ]]; then
      _require_provenance_match "rft-generation" "$gen_marker" "${gen_prov_args[@]}" || exit 2
    else
      echo "[rft] warning: existing rollout artifacts have no sidecar provenance marker; manifest validated." >&2
    fi
    echo "[rft] --resume: validated manifest and provenance; skipping rollout generation."
    gen_needed=0
  fi
  if [[ "$gen_needed" == "1" ]]; then
    if [[ "$DRY_RUN" != "1" && "$RESUME" != "1" ]]; then
      if [[ -f "$RFT_OUT_DIR/stage3c_rft_checkpoint.json" || -s "$RFT_OUT_DIR/stage3c_rft.rows.jsonl" || -s "$rft_jsonl" ]]; then
        echo "error: [rft] existing rollout artifacts in $RFT_OUT_DIR; use --resume or a fresh RFT_OUT_DIR" >&2
        exit 2
      fi
    fi
    if [[ "$DRY_RUN" != "1" && "$RESUME" == "1" ]]; then
      if [[ -f "$RFT_OUT_DIR/stage3c_rft_checkpoint.json" || -s "$RFT_OUT_DIR/stage3c_rft.rows.jsonl" ]]; then
        _require_provenance_match "rft-generation" "$gen_marker" "${gen_prov_args[@]}" || exit 2
      fi
    fi
    if [[ "$DRY_RUN" != "1" ]]; then
      mkdir -p "$RFT_OUT_DIR"
      if [[ ! -f "$gen_marker" ]] || { [[ ! -f "$RFT_OUT_DIR/stage3c_rft_checkpoint.json" ]] && [[ ! -s "$RFT_OUT_DIR/stage3c_rft.rows.jsonl" ]] && [[ ! -s "$rft_jsonl" ]]; }; then
        _write_provenance_marker "$gen_marker" "${gen_prov_args[@]}"
      fi
    fi
    local gen_args=(--ckpt "$base_ckpt" --variant "$VARIANT"
      --dtype "$RFT_DTYPE" --batch-size "$RFT_BATCH_SIZE"
      --num-samples "$RFT_NUM_SAMPLES" --temperature "$RFT_TEMPERATURE"
      --top-p "$RFT_TOP_P" --max-new-tokens "$RFT_MAX_NEW_TOKENS"
      --max-per-prompt "$RFT_MAX_PER_PROMPT"
      --replay-3a-frac "$RFT_REPLAY_3A_FRAC"
      --from-stage3b "$DATA_DIR" --out-dir "$RFT_OUT_DIR"
      --max-prompts "$RFT_MAX_PROMPTS" --max-kept-rows "$RFT_MAX_KEPT_ROWS"
      --think-mode "$RFT_THINK_MODE" --seed "$RFT_SEED")
    [[ -n "$EVAL_CACHE_DIR" ]] && gen_args+=(--eval-cache-dir "$EVAL_CACHE_DIR")
    [[ -n "$RFT_NUM_LOOPS" ]] && gen_args+=(--num-loops "$RFT_NUM_LOOPS")
    [[ -n "$RFT_PROMPTS" ]] && gen_args+=(--prompts "$RFT_PROMPTS")
    [[ "$RESUME" == "1" ]] && gen_args+=(--resume)
    run "$PY" scripts/generate_rft_rollouts.py "${gen_args[@]}"
  fi
  if [[ "$DRY_RUN" != "1" ]]; then
    if ! _validate_rft_manifest "$manifest" "$base_ckpt"; then
      echo "error: [rft] $manifest missing or inconsistent with current RFT config" >&2
      exit 2
    fi
  fi
  if [[ "$DRY_RUN" != "1" && ! -s "$rft_jsonl" ]]; then
    echo "error: $rft_jsonl is missing or empty (kept_rows == 0); refusing to run stage 3c sft on empty data" >&2
    exit 3
  fi
  _derive_s3c_budget "$manifest" || exit 2
  local s3c_prov_args=(
    file:base_ckpt="$base_ckpt"
    file:rft_jsonl="$rft_jsonl"
    file:rft_manifest="$manifest"
    cfg:stage=stage3c
    cfg:variant="$VARIANT"
    cfg:preset=stage3b
    cfg:max_tokens="$S3C_DERIVED_TOKENS"
    cfg:max_steps="$S3C_DERIVED_STEPS"
    cfg:lr="$S3C_LR"
    cfg:lr_schedule="$S3C_LR_SCHEDULE"
    cfg:grad_checkpoint_mode="$S3C_GRAD_CKPT_MODE"
    cfg:sft_pack="$SFT_PACK"
    cfg:sft_use_eot_doc_mask="$SFT_USE_EOT_DOC_MASK"
    cfg:sft_ckpt_trigger_r="$SFT_CKPT_TRIGGER_R"
    cfg:sft_ckpt_from_loop="$SFT_CKPT_FROM_LOOP"
    cfg:deep_supervision="$S3C_DEEP_SUPERVISION"
    cfg:min_loops="$S3C_MIN_LOOPS"
    cfg:max_loops="$S3C_MAX_LOOPS"
    cfg:loop_schedule="$S3C_LOOP_SCHEDULE"
    cfg:embed_lr_mult="$S3C_EMBED_LR_MULT"
    cfg:engram_ple_lr_mult="$S3C_ENGRAM_PLE_LR_MULT"
    cfg:seq_len="$SEQ_LEN"
    cfg:batch_size="$BATCH_SIZE"
    cfg:grad_accum="$GRAD_ACCUM"
    cfg:dtype="$DTYPE"
    cfg:sft_extra_args="$SFT_EXTRA_ARGS"
  )
  if [[ "$skip_all" == "1" ]]; then
    _require_provenance_match "stage3c" "$S3C_DIR/.stage_provenance.json" "${s3c_prov_args[@]}" || exit 2
    echo "[rft] --resume: validated manifest and provenance; found completed $S3C_DIR/ckpt_final.pt; skipping rollout generation and stage3c SFT."
    RFT_READY=1
    return 0
  fi
  if [[ "$DRY_RUN" != "1" ]]; then
    if [[ -f "$S3C_DIR/ckpt_final.pt" || -n "$(_has_resume_ckpt "$S3C_DIR" && echo 1 || true)" ]]; then
      _require_provenance_match "stage3c" "$S3C_DIR/.stage_provenance.json" "${s3c_prov_args[@]}" || exit 2
      if [[ "$RESUME" != "1" ]]; then
        echo "error: [stage3c] existing checkpoint(s) in $S3C_DIR; use --resume or a fresh --work-root" >&2
        exit 2
      fi
    fi
    mkdir -p "$S3C_DIR"
    if [[ ! -f "$S3C_DIR/.stage_provenance.json" ]] || ! _dir_has_ckpt_artifacts "$S3C_DIR"; then
      _write_provenance_marker "$S3C_DIR/.stage_provenance.json" "${s3c_prov_args[@]}"
    fi
  fi
  local ckpt_args=()
  local resume_args=()
  if [[ "$RESUME" == "1" && "$DRY_RUN" != "1" ]] && _has_resume_ckpt "$S3C_DIR"; then
    resume_args=(--resume auto)
  else
    ckpt_args=(--ckpt "$base_ckpt")
    [[ "$RESUME" == "1" ]] && resume_args=(--resume auto)
  fi
  run "$PY" train_sft.py \
    --preset stage3b \
    --variant "$VARIANT" \
    "${ckpt_args[@]}" \
    --sft-data "$rft_jsonl" \
    --out-dir "$S3C_DIR" \
    --seq-len "$SEQ_LEN" \
    --batch-size "$BATCH_SIZE" \
    --grad-accum "$GRAD_ACCUM" \
    --max-tokens "$S3C_DERIVED_TOKENS" \
    --max-steps "$S3C_DERIVED_STEPS" \
    --lr "$S3C_LR" \
    --lr-schedule "$S3C_LR_SCHEDULE" \
    --grad-checkpoint-mode "$S3C_GRAD_CKPT_MODE" \
    --deep-supervision "$S3C_DEEP_SUPERVISION" \
    --min-loops "$S3C_MIN_LOOPS" \
    --max-loops "$S3C_MAX_LOOPS" \
    --loop-schedule "$S3C_LOOP_SCHEDULE" \
    --embed-lr-mult "$S3C_EMBED_LR_MULT" \
    --engram-lr-mult 0.0 \
    --engram-ple-lr-mult "$S3C_ENGRAM_PLE_LR_MULT" \
    --save-every "$SFT_SAVE_EVERY" \
    --keep-last-ckpts "$SFT_KEEP_LAST_CKPTS" \
    --dtype "$DTYPE" \
    --stage-tag stage3c \
    "${resume_args[@]}" \
    ${S3C_V5_ARGS[@]+"${S3C_V5_ARGS[@]}"} \
    "${SFT_PAD_ARGS[@]}" \
    $SFT_EXTRA_ARGS
  RFT_READY=1
}

# Comparative Stage 3c gate vs the adopted base (stage3b or GKD). Returns
# nonzero on regression/extract/truncation worsening; caller falls back to base.
_stage3c_compare_gate() {
  local base_tag="$1"
  local base_mc="$EVAL_DIR/gate_${base_tag}_mc.json"
  local base_reas="$EVAL_DIR/gate_${base_tag}_reasoning.json"
  local cand_mc="$EVAL_DIR/gate_stage3c_mc.json"
  local cand_reas="$EVAL_DIR/gate_stage3c_reasoning.json"
  run "$PY" - "$cand_mc" "$base_mc" "$cand_reas" "$base_reas" \
    "$S3C_REL_MC_TOL" "$S3C_REL_REAS_TOL" "$S3C_REL_TASK_TOL" \
    "$S3C_REL_EXTRACT_TOL" "$EVAL_NUM_LOOPS" <<'PYEOF'
import json
import math
import sys

cand_mc_p, base_mc_p, cand_reas_p, base_reas_p, mc_tol_s, reas_tol_s, task_tol_s, extract_tol_s, loops_s = sys.argv[1:10]
mc_tol = float(mc_tol_s)
reas_tol = float(reas_tol_s)
task_tol = float(task_tol_s)
extract_tol = float(extract_tol_s)

def load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)

def finite(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))

def mc_task_map(d):
    out = {}
    for t in d.get("tasks", []) or []:
        if isinstance(t, dict) and t.get("kind", "mc") != "generative":
            if finite(t.get("acc_norm")):
                out[str(t.get("task") or t.get("name"))] = float(t["acc_norm"])
    return out

def mc_headline(d, tasks):
    if finite(d.get("mean_acc_norm")):
        return float(d["mean_acc_norm"])
    if tasks:
        return sum(tasks.values()) / len(tasks)
    return None

def reas_task_map(d):
    out = {}
    for r in d.get("runs", []) or []:
        if not isinstance(r, dict):
            continue
        nl = r.get("num_loops")
        for t in r.get("tasks", []) or []:
            if not isinstance(t, dict):
                continue
            name = str(t.get("task") or t.get("name"))
            if finite(t.get("acc")):
                out.setdefault(name, []).append((nl, float(t["acc"])))
    return out

def reas_headline(d):
    vals = []
    for r in d.get("runs", []) or []:
        if isinstance(r, dict) and finite(r.get("mean_acc")):
            vals.append(float(r["mean_acc"]))
    if vals:
        return sum(vals) / len(vals)
    tmap = reas_task_map(d)
    if tmap:
        per = [sum(v for _, v in lst) / len(lst) for lst in tmap.values() if lst]
        if per:
            return sum(per) / len(per)
    if finite(d.get("mean_acc")):
        return float(d["mean_acc"])
    return None

def fail(msg):
    print(f"[stage3c-gate] FAIL: {msg}", flush=True)
    sys.exit(4)

try:
    c_mc = load(cand_mc_p)
    b_mc = load(base_mc_p)
    c_r = load(cand_reas_p)
    b_r = load(base_reas_p)
except Exception as exc:
    fail(f"cannot read comparative eval JSON: {exc}")

c_tasks = mc_task_map(c_mc)
b_tasks = mc_task_map(b_mc)
c_mc_h = mc_headline(c_mc, c_tasks)
b_mc_h = mc_headline(b_mc, b_tasks)
if c_mc_h is None or b_mc_h is None:
    fail("missing finite MC mean_acc_norm for comparative gate")
if b_mc_h - c_mc_h > mc_tol:
    fail(f"MC mean_acc_norm dropped {b_mc_h:.4f}->{c_mc_h:.4f} (> {mc_tol})")
for name in sorted(set(c_tasks) | set(b_tasks)):
    if name not in c_tasks or name not in b_tasks:
        fail(f"MC task set changed: {name}")
    if b_tasks[name] - c_tasks[name] > task_tol:
        fail(f"MC task {name} dropped {b_tasks[name]:.4f}->{c_tasks[name]:.4f} (> {task_tol})")

c_reas_h = reas_headline(c_r)
b_reas_h = reas_headline(b_r)
if c_reas_h is None or b_reas_h is None:
    fail("missing finite reasoning mean acc for comparative gate")
if b_reas_h - c_reas_h > reas_tol:
    fail(f"reasoning mean acc dropped {b_reas_h:.4f}->{c_reas_h:.4f} (> {reas_tol})")
c_rmap = reas_task_map(c_r)
b_rmap = reas_task_map(b_r)
for name in sorted(set(c_rmap) | set(b_rmap)):
    if name not in c_rmap or name not in b_rmap:
        fail(f"reasoning task set changed: {name}")
    c_mean = sum(v for _, v in c_rmap[name]) / len(c_rmap[name])
    b_mean = sum(v for _, v in b_rmap[name]) / len(b_rmap[name])
    if b_mean - c_mean > task_tol:
        fail(f"reasoning task {name} dropped {b_mean:.4f}->{c_mean:.4f} (> {task_tol})")

# Extract rate and truncation/unscored health must not worsen.
def reas_extract_map(d):
    out = {}
    for r in d.get("runs", []) or []:
        if not isinstance(r, dict):
            continue
        for t in r.get("tasks", []) or []:
            if not isinstance(t, dict):
                continue
            name = str(t.get("task") or t.get("name"))
            if finite(t.get("extract_rate")):
                out.setdefault(name, []).append(float(t["extract_rate"]))
    return out
c_ext = reas_extract_map(c_r)
b_ext = reas_extract_map(b_r)
for name in sorted(set(c_ext) & set(b_ext)):
    c_mean = sum(c_ext[name]) / len(c_ext[name])
    b_mean = sum(b_ext[name]) / len(b_ext[name])
    if b_mean - c_mean > extract_tol:
        fail(f"reasoning task {name} extract_rate dropped {b_mean:.4f}->{c_mean:.4f} (> {extract_tol})")

def mc_health_frac(d, key):
    if finite(d.get(key)):
        return float(d[key])
    return None
for key in ("truncated_fraction",):
    c_v = mc_health_frac(c_mc, key)
    b_v = mc_health_frac(b_mc, key)
    if c_v is not None and b_v is not None and c_v - b_v > extract_tol:
        fail(f"MC {key} worsened {b_v:.4f}->{c_v:.4f} (> {extract_tol})")
print(
    f"[stage3c-gate] PASS: mc {b_mc_h:.4f}->{c_mc_h:.4f}, "
    f"reasoning {b_reas_h:.4f}->{c_reas_h:.4f}",
    flush=True,
)
PYEOF
}

# ----------------------------- Stage 4 GRPO -----------------------------
train_grpo() {
  local start_ckpt="$S3B_DIR/ckpt_final.pt"
  if [[ "$GKD_READY" == "1" && ( "$DRY_RUN" == "1" || -f "$GKD_DIR/ckpt_final.pt" ) ]]; then
    start_ckpt="$GKD_DIR/ckpt_final.pt"
  fi
  if [[ "$RFT_READY" == "1" && ( "$DRY_RUN" == "1" || -f "$S3C_DIR/ckpt_final.pt" ) ]]; then
    start_ckpt="$S3C_DIR/ckpt_final.pt"
  fi
  local ref_ckpt="$GRPO_REF_CKPT"
  if [[ -z "$ref_ckpt" ]]; then
    if [[ -n "$STAGE2_CKPT" ]]; then
      ref_ckpt="$STAGE2_CKPT"      # P1-1: prefer Stage 2 KD anchor when configured
    else
      ref_ckpt="$S3A_DIR/ckpt_final.pt"
    fi
  fi
  local prompt_jsonl="$GRPO_PROMPT_JSONL"
  [[ -z "$prompt_jsonl" ]] && prompt_jsonl="$DATA_DIR/stage3b.jsonl"
  local anchor_jsonl="$GRPO_CHAT_ANCHOR_JSONL"
  [[ -z "$anchor_jsonl" ]] && anchor_jsonl="$DATA_DIR/stage3a.jsonl"
  local marker="$GRPO_DIR/.stage_provenance.json"
  local prov_args=(
    file:start_ckpt="$start_ckpt"
    file:prompt_jsonl="$prompt_jsonl"
    file:anchor_jsonl="$anchor_jsonl"
    file:ref_ckpt="$ref_ckpt"
    cfg:stage=grpo
    cfg:variant="$VARIANT"
    cfg:max_steps="$GRPO_MAX_STEPS"
    cfg:lr="$GRPO_LR"
    cfg:warmup_frac="$GRPO_WARMUP_FRAC"
    cfg:max_seq_len="$SEQ_LEN"
    cfg:max_new_tokens="$GRPO_MAX_NEW_TOKENS"
    cfg:max_think_tokens="$GRPO_MAX_THINK_TOKENS"
    cfg:min_loops="$GRPO_MIN_LOOPS"
    cfg:max_loops="$GRPO_MAX_LOOPS"
    cfg:think_mode="$GRPO_THINK_MODE"
    cfg:kl_coef="$GRPO_KL_COEF"
    cfg:chat_anchor_weight="$GRPO_CHAT_ANCHOR_WEIGHT"
    cfg:prompts_per_step="$GRPO_PROMPTS_PER_STEP"
    cfg:group_size="$GRPO_GROUP_SIZE"
    cfg:ratio_mode="$GRPO_RATIO_MODE"
    cfg:dtype="$DTYPE"
    cfg:save_every="$GRPO_SAVE_EVERY"
    cfg:keep_last_ckpts="$GRPO_KEEP_LAST_CKPTS"
    cfg:eval_cache_dir="$GRPO_EVAL_CACHE_DIR"
    cfg:embed_lr_mult="$GRPO_EMBED_LR_MULT"
    cfg:engram_ple_lr_mult="$GRPO_ENGRAM_PLE_LR_MULT"
    cfg:grpo_extra_args="$GRPO_EXTRA_ARGS"
  )
  if [[ "$DRY_RUN" != "1" ]]; then
    if [[ -f "$GRPO_DIR/ckpt_final.pt" || -n "$(_has_resume_ckpt "$GRPO_DIR" && echo 1 || true)" ]]; then
      _require_provenance_match "grpo" "$marker" "${prov_args[@]}" || exit 2
      if [[ "$RESUME" == "1" && -f "$GRPO_DIR/ckpt_final.pt" ]]; then
        echo "[grpo] --resume: found $GRPO_DIR/ckpt_final.pt with verified provenance; skipping completed stage."
        return 0
      fi
      if [[ "$RESUME" != "1" ]]; then
        echo "error: [grpo] existing checkpoint(s) in $GRPO_DIR; use --resume or a fresh --work-root" >&2
        exit 2
      fi
    elif [[ "$RESUME" == "1" && -f "$marker" ]]; then
      _require_provenance_match "grpo" "$marker" "${prov_args[@]}" || exit 2
    fi
  fi
  local resume_args=()
  [[ "$RESUME" == "1" ]] && resume_args=(--resume auto)
  local eval_cache_args=()
  if [[ -n "$GRPO_EVAL_CACHE_DIR" ]]; then
    if [[ "$DRY_RUN" == "1" || ( -d "$GRPO_EVAL_CACHE_DIR" && -n "$(ls -A "$GRPO_EVAL_CACHE_DIR" 2>/dev/null)" ) ]]; then
      eval_cache_args=(--eval-cache-dir "$GRPO_EVAL_CACHE_DIR")
    else
      echo "[grpo] warning: $GRPO_EVAL_CACHE_DIR missing or empty; not passing --eval-cache-dir (decontam disabled)." >&2
    fi
  fi
  local grpo_lr_damp_args=()
  if grep -q -- '--embed-lr-mult' train_grpo.py; then
    grpo_lr_damp_args+=(--embed-lr-mult "$GRPO_EMBED_LR_MULT")
  fi
  if grep -q -- '--engram-ple-lr-mult' train_grpo.py; then
    grpo_lr_damp_args+=(--engram-ple-lr-mult "$GRPO_ENGRAM_PLE_LR_MULT")
  fi
  if [[ "$DRY_RUN" != "1" ]]; then
    mkdir -p "$GRPO_DIR"
    if [[ ! -f "$marker" ]] || ! _dir_has_ckpt_artifacts "$GRPO_DIR"; then
      _write_provenance_marker "$marker" "${prov_args[@]}"
    fi
  fi
  # Safe upper-only CISPO: --ratio-mode cispo with the DEFAULT --cispo-clip-low
  # (1.0). Do NOT pass --cispo-clip-low 0.0 (trips the lower-floor guard).
  run "$PY" train_grpo.py \
    --variant "$VARIANT" \
    --ckpt "$start_ckpt" \
    --out-dir "$GRPO_DIR" \
    --prompt-jsonl "$prompt_jsonl" \
    --max-steps "$GRPO_MAX_STEPS" \
    --lr "$GRPO_LR" \
    --warmup-frac "$GRPO_WARMUP_FRAC" \
    --max-seq-len "$SEQ_LEN" \
    --max-new-tokens "$GRPO_MAX_NEW_TOKENS" \
    --max-think-tokens "$GRPO_MAX_THINK_TOKENS" \
    --min-loops "$GRPO_MIN_LOOPS" \
    --max-loops "$GRPO_MAX_LOOPS" \
    --think-mode "$GRPO_THINK_MODE" \
    --kl-coef "$GRPO_KL_COEF" \
    --ref-ckpt "$ref_ckpt" \
    --chat-anchor-jsonl "$anchor_jsonl" \
    --chat-anchor-weight "$GRPO_CHAT_ANCHOR_WEIGHT" \
    --prompts-per-step "$GRPO_PROMPTS_PER_STEP" \
    --group-size "$GRPO_GROUP_SIZE" \
    --ratio-mode "$GRPO_RATIO_MODE" \
    --dtype "$DTYPE" \
    --save-every "$GRPO_SAVE_EVERY" \
    --keep-last-ckpts "$GRPO_KEEP_LAST_CKPTS" \
    "${eval_cache_args[@]}" \
    "${grpo_lr_damp_args[@]}" \
    "${resume_args[@]}" \
    $GRPO_EXTRA_ARGS
}

# Atomic publish helper: copy to .tmp then rename so ckpt_best.pt is never half-written.
publish_best() {
  run cp "$1" "$WORK_ROOT/ckpt_best.pt.tmp" && run mv "$WORK_ROOT/ckpt_best.pt.tmp" "$WORK_ROOT/ckpt_best.pt"
}

# ----------------------------- final eval + WiSE-FT sweep -----------------------------
_run_chat_smoke_gate() {
  local ckpt="$1"
  local out_stem="$2"
  local chat_args=(--checkpoint "$ckpt" --gate
    --max-new-tokens "$GATE_CHAT_MAX_NEW_TOKENS"
    --max-rep-loops "$GATE_CHAT_MAX_REP_LOOPS"
    --out "$EVAL_DIR/${out_stem}.md"
    --out-json "$EVAL_DIR/${out_stem}.json")
  if _is_positive_number "$GATE_CHAT_MAX_TRUNCATED_FRAC"; then
    chat_args+=(--no-fail-on-truncation)
  fi
  run "$PY" eval_chat_smoke.py "${chat_args[@]}"
}

_chat_gate_json_passed() {
  local chat_path="$1"
  [[ -f "$chat_path" ]] || return 1
  "$PY" - "$chat_path" <<'PYEOF'
import json
import sys

try:
    with open(sys.argv[1], encoding="utf-8") as f:
        data = json.load(f)
except Exception:
    raise SystemExit(1)
gate = data.get("gate") if isinstance(data, dict) else None
raise SystemExit(0 if isinstance(gate, dict) and gate.get("passed") is True else 1)
PYEOF
}

# Final publication gate: run chat smoke --gate and an absolute MC floor on the
# exact checkpoint about to be atomically published as ckpt_best.pt.
_validate_publish_ckpt() {
  local ckpt="$1"
  local reas_json="$2"
  local pub_mc="$EVAL_DIR/publish_mc.json"
  local pub_chat="$EVAL_DIR/publish_chat_smoke.json"
  if [[ "$GATE_CHAT_SMOKE" == "1" ]]; then
    if ! _run_chat_smoke_gate "$ckpt" "publish_chat_smoke"; then
      echo "[publish-gate] chat smoke command failed for $ckpt" >&2
      return 1
    fi
  fi
  if ! run "$PY" eval_mc.py --checkpoint "$ckpt" --variant "$VARIANT" \
    --bos off \
    --tasks "$FINAL_EVAL_TASKS_MC" --limit "$FINAL_EVAL_LIMIT" \
    --loop-ensemble "$EVAL_NUM_LOOPS" \
    --save-preds "$EVAL_DIR/publish_mc_preds.jsonl" \
    --out-json "$pub_mc"; then
    echo "[publish-gate] MC eval command failed for $ckpt" >&2
    return 1
  fi
  if ! _gate_check_json "$pub_mc" "$reas_json" "$pub_chat" "publish" \
    "$FINAL_EVAL_TASKS_MC" "$FINAL_EVAL_TASKS_REASONING" "$GATE_CHAT_SMOKE"; then
    echo "[publish-gate] absolute MC floor / chat gate failed for $ckpt" >&2
    return 1
  fi
  return 0
}

final_eval_and_wise() {
  local final_ckpt="$GRPO_DIR/ckpt_final.pt"
  # Final eval of the GRPO checkpoint (reasoning + MC).
  run "$PY" eval_reasoning.py --checkpoint "$final_ckpt" \
    --tasks "$FINAL_EVAL_TASKS_REASONING" --limit "$FINAL_EVAL_LIMIT" \
    --num-loops "$EVAL_NUM_LOOPS" \
    --save-preds \
    --output "$EVAL_DIR/final_reasoning.json"
  run "$PY" eval_mc.py --checkpoint "$final_ckpt" --variant "$VARIANT" \
    --bos off \
    --tasks "$FINAL_EVAL_TASKS_MC" --limit "$FINAL_EVAL_LIMIT" \
    --loop-ensemble "$EVAL_NUM_LOOPS" \
    --save-preds "$EVAL_DIR/final_mc_preds.jsonl" \
    --out-json "$EVAL_DIR/final_mc.json"
  # p0-1: chat gate + absolute MC floor must pass on the unmerged GRPO final.
  local final_chat="$EVAL_DIR/final_chat_smoke.json"
  local grpo_chat_failed=0
  if [[ "$GATE_CHAT_SMOKE" == "1" ]]; then
    if ! _run_chat_smoke_gate "$final_ckpt" "final_chat_smoke"; then
      if [[ "$WISE_FT_RUN_ON_GRPO_CHAT_FAIL" == "1" ]]; then
        echo "[wise-ft] warning: GRPO final chat smoke --gate failed; continuing to WiSE-FT (WISE_FT_RUN_ON_GRPO_CHAT_FAIL=1) and gating the merged checkpoint." >&2
        grpo_chat_failed=1
      else
        echo "error: GRPO final chat smoke --gate failed" >&2
        exit 1
      fi
    fi
  fi
  if [[ "$grpo_chat_failed" == "1" ]]; then
    echo "[wise-ft] warning: skipping unmerged GRPO gate after chat smoke failure; WiSE-FT candidates will be gated before publication." >&2
  elif ! _gate_check_json "$EVAL_DIR/final_mc.json" "$EVAL_DIR/final_reasoning.json" \
    "$final_chat" "grpo_final" \
    "$FINAL_EVAL_TASKS_MC" "$FINAL_EVAL_TASKS_REASONING" "$GATE_CHAT_SMOKE"; then
    if [[ "$WISE_FT_RUN_ON_GRPO_CHAT_FAIL" == "1" && "$GATE_CHAT_SMOKE" == "1" ]] \
      && ! _chat_gate_json_passed "$final_chat"; then
      echo "[wise-ft] warning: GRPO final failed chat smoke gate; continuing to WiSE-FT (WISE_FT_RUN_ON_GRPO_CHAT_FAIL=1) and gating the merged checkpoint." >&2
    else
      echo "error: GRPO final failed absolute MC floor / chat gate; refusing to continue" >&2
      exit 1
    fi
  fi
  # Initialize the WiSE-FT comparison baseline from the unmerged GRPO evals.
  local baseline_score=""
  if [[ "$DRY_RUN" != "1" ]]; then
    if baseline_score=$("$PY" - "$EVAL_DIR/final_mc.json" "$EVAL_DIR/final_reasoning.json" <<'PYEOF'
import json, math, sys
def _metric(d):
    if not isinstance(d, dict):
        return None
    for key in ("mean_acc_norm", "mean_acc"):
        v = d.get(key)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
            return float(v)
    runs = d.get("runs")
    if isinstance(runs, list) and runs:
        vals = [
            float(r["mean_acc"])
            for r in runs
            if isinstance(r, dict)
            and isinstance(r.get("mean_acc"), (int, float))
            and not isinstance(r.get("mean_acc"), bool)
            and math.isfinite(float(r["mean_acc"]))
        ]
        if vals:
            return sum(vals) / len(vals)
    return None
try:
    with open(sys.argv[1], encoding="utf-8") as f:
        mc_v = _metric(json.load(f))
    with open(sys.argv[2], encoding="utf-8") as f:
        reas_v = _metric(json.load(f))
except Exception:
    raise SystemExit(1)
if mc_v is None or reas_v is None:
    raise SystemExit(1)
print(f"{0.5 * (mc_v + reas_v):.12g}")
PYEOF
    ); then
      if [[ -z "$baseline_score" ]]; then
        echo "error: cannot extract finite unmerged GRPO baseline score from final evals" >&2
        exit 1
      fi
    else
      echo "error: cannot extract finite unmerged GRPO baseline score from final evals" >&2
      exit 1
    fi
  fi
  # P1-1: WiSE-FT base defaults to STAGE2_CKPT when configured (recovers Stage 2
  # general knowledge), falling back to Stage 3a. GRPO ref uses the same rule.
  local base_ckpt="$WISE_FT_BASE_CKPT"
  if [[ -z "$base_ckpt" ]]; then
    if [[ -n "$STAGE2_CKPT" ]]; then
      base_ckpt="$STAGE2_CKPT"
    else
      base_ckpt="$S3A_DIR/ckpt_final.pt"
    fi
  fi
  local best_ckpt="$final_ckpt"
  local best_score="$baseline_score"
  local best_reas_json="$EVAL_DIR/final_reasoning.json"
  local old_ifs="$IFS"
  IFS=',' read -ra wise_alphas <<< "$WISE_FT_ALPHAS"
  IFS="$old_ifs"
  for alpha in "${wise_alphas[@]}"; do
    local tag="a${alpha}"
    local out_ckpt="$WISE_DIR/ckpt_${tag}.pt"
    local cand_mc_json="$EVAL_DIR/wise_${tag}_mc.json"
    local cand_reas_json="$EVAL_DIR/wise_${tag}_reasoning.json"
    local cand_chat_json="$EVAL_DIR/wise_${tag}_chat_smoke.json"
    local merge_args=(--base-ckpt "$base_ckpt" --ft-ckpt "$final_ckpt"
      --alpha "$alpha" --out "$out_ckpt"
      --min-engram-retention "$WISE_FT_MIN_ENGRAM_RETENTION"
      --merge-method "$WISE_FT_MERGE_METHOD"
      --config-merge-policy "${WISE_FT_CONFIG_MERGE_POLICY:-v31}")
    if [[ -n "$WISE_FT_ENGRAM_ALPHA" ]]; then
      merge_args+=(--engram-alpha "$WISE_FT_ENGRAM_ALPHA")
    else
      # Keep the frozen Engram tables from ft; merge_wise_ft.py interpolates the
      # PLE adapter at `alpha` unless --engram-ple-alpha is explicitly set.
      merge_args+=(--keep-engram-from ft)
    fi
    [[ -n "$WISE_FT_ENGRAM_PLE_ALPHA" ]] && merge_args+=(--engram-ple-alpha "$WISE_FT_ENGRAM_PLE_ALPHA")
    [[ "$WISE_FT_MERGE_METHOD" == "dare" ]] && merge_args+=(--dare-p "$WISE_FT_DARE_P")
    [[ "$WISE_FT_MERGE_METHOD" == "ties" ]] && merge_args+=(--ties-density "$WISE_FT_TIES_DENSITY")
    [[ -n "$WISE_FT_COMPONENT_ALPHA_MAP" ]] && merge_args+=(--component-alpha-map "$WISE_FT_COMPONENT_ALPHA_MAP")
    [[ "$WISE_FT_ADAPTIVE_COMPONENT_ALPHA" == "1" ]] && merge_args+=(--adaptive-component-alpha)
    local merge_rc=0
    if run "$PY" scripts/merge_wise_ft.py "${merge_args[@]}"; then
      merge_rc=0
    else
      merge_rc=$?
    fi
    if [[ "$merge_rc" == "3" ]]; then
      echo "[wise-ft] alpha=$alpha rejected by engram retention gate (rc=3); continuing sweep."
      continue
    elif [[ "$merge_rc" == "4" ]]; then
      echo "[wise-ft] alpha=$alpha rejected by eval gate (rc=4); continuing sweep."
      continue
    elif [[ "$merge_rc" == "2" ]]; then
      echo "[wise-ft] ERROR: config/shape/validation error (rc=2) merging alpha=$alpha; aborting." >&2
      exit 2
    elif [[ "$merge_rc" != "0" ]]; then
      echo "[wise-ft] ERROR: unexpected merge failure (rc=$merge_rc) for alpha=$alpha; aborting." >&2
      exit "$merge_rc"
    fi
    # P1-2: evaluate candidates on BOTH MC and reasoning, then dual-eval gate.
    if ! run "$PY" eval_mc.py --checkpoint "$out_ckpt" --variant "$VARIANT" \
      --bos off \
      --tasks "$FINAL_EVAL_TASKS_MC" --limit "$FINAL_EVAL_LIMIT" \
      --loop-ensemble "$EVAL_NUM_LOOPS" \
      --save-preds "$EVAL_DIR/wise_${tag}_mc_preds.jsonl" \
      --out-json "$cand_mc_json"; then
      echo "[wise-ft] alpha=$alpha candidate MC eval failed; continuing sweep."
      continue
    fi
    if ! run "$PY" eval_reasoning.py --checkpoint "$out_ckpt" \
      --tasks "$FINAL_EVAL_TASKS_REASONING" --limit "$FINAL_EVAL_LIMIT" \
      --num-loops "$EVAL_NUM_LOOPS" \
      --save-preds \
      --output "$cand_reas_json"; then
      echo "[wise-ft] alpha=$alpha candidate reasoning eval failed; continuing sweep."
      continue
    fi
    # p0-1: every WiSE candidate needs chat smoke --gate and an absolute MC floor.
    if [[ "$GATE_CHAT_SMOKE" == "1" ]]; then
      if ! _run_chat_smoke_gate "$out_ckpt" "wise_${tag}_chat_smoke"; then
        echo "[wise-ft] alpha=$alpha rejected by chat smoke gate (command failed); continuing sweep."
        continue
      fi
    fi
    if ! _gate_check_json "$cand_mc_json" "$cand_reas_json" "$cand_chat_json" \
      "wise_${tag}" "$FINAL_EVAL_TASKS_MC" "$FINAL_EVAL_TASKS_REASONING" "$GATE_CHAT_SMOKE"; then
      echo "[wise-ft] alpha=$alpha rejected by chat smoke / absolute MC floor gate; continuing sweep."
      continue
    fi
    local gate_rc=0
    if run "$PY" scripts/merge_wise_ft.py --eval-gate \
      --candidate-eval-json "$cand_mc_json" \
      --baseline-eval-json "$EVAL_DIR/final_mc.json" \
      --reasoning-candidate-eval-json "$cand_reas_json" \
      --reasoning-baseline-eval-json "$EVAL_DIR/final_reasoning.json" \
      --eval-tol "$WISE_FT_EVAL_TOL"; then
      gate_rc=0
    else
      gate_rc=$?
    fi
    if [[ "$gate_rc" == "4" || "$gate_rc" == "3" ]]; then
      echo "[wise-ft] alpha=$alpha rejected by eval gate (rc=$gate_rc); continuing sweep."
      continue
    elif [[ "$gate_rc" == "2" ]]; then
      echo "[wise-ft] ERROR: eval-gate config error (rc=2) for alpha=$alpha; aborting." >&2
      exit 2
    elif [[ "$gate_rc" != "0" ]]; then
      echo "[wise-ft] ERROR: eval-gate failed unexpectedly (rc=$gate_rc) for alpha=$alpha; aborting." >&2
      exit "$gate_rc"
    fi
    if [[ "$DRY_RUN" != "1" ]]; then
      # P2-21: fast stdlib-only JSON metric extractor (no torch import).
      local cand_score=""
      if cand_score=$("$PY" - "$cand_mc_json" "$cand_reas_json" <<'PYEOF'
import json, math, sys
def _metric(d):
    if not isinstance(d, dict):
        return None
    for key in ("mean_acc_norm", "mean_acc"):
        v = d.get(key)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
            return float(v)
    runs = d.get("runs")
    if isinstance(runs, list) and runs:
        vals = [
            float(r["mean_acc"])
            for r in runs
            if isinstance(r, dict)
            and isinstance(r.get("mean_acc"), (int, float))
            and not isinstance(r.get("mean_acc"), bool)
            and math.isfinite(float(r["mean_acc"]))
        ]
        if vals:
            return sum(vals) / len(vals)
    return None
try:
    with open(sys.argv[1], encoding="utf-8") as f:
        mc_v = _metric(json.load(f))
    with open(sys.argv[2], encoding="utf-8") as f:
        reas_v = _metric(json.load(f))
except Exception:
    raise SystemExit(1)
if mc_v is None or reas_v is None:
    raise SystemExit(1)
print(f"{0.5 * (mc_v + reas_v):.12g}")
PYEOF
      ); then
        if [[ -n "$cand_score" ]]; then
          local cmp_result
          if ! cmp_result=$("$PY" - "$cand_score" "$best_score" "$baseline_score" "$WISE_FT_EVAL_TOL" <<'PYEOF'
import math, sys
cand = float(sys.argv[1])
best = float(sys.argv[2]) if sys.argv[2] else float("-inf")
base = float(sys.argv[3]) if sys.argv[3] else float("-inf")
tol = float(sys.argv[4])
if cand < base - tol:
    print("below")
elif cand > best:
    print("1")
else:
    print("0")
PYEOF
          ); then
            echo "[wise-ft] alpha=$alpha score comparison failed; continuing sweep." >&2
            continue
          fi
          if [[ "$cmp_result" == "below" ]]; then
            echo "[wise-ft] alpha=$alpha rejected: score $cand_score below unmerged GRPO baseline $baseline_score outside tol $WISE_FT_EVAL_TOL; continuing sweep."
            continue
          fi
          if [[ "$cmp_result" == "1" ]]; then
            best_score="$cand_score"
            best_ckpt="$out_ckpt"
            best_reas_json="$cand_reas_json"
          fi
        fi
      else
        echo "[wise-ft] alpha=$alpha score extraction failed; continuing sweep." >&2
        continue
      fi
    fi
  done
  if [[ "$DRY_RUN" == "1" ]]; then
    _validate_publish_ckpt "$best_ckpt" "$best_reas_json" || true
    echo "[wise-ft] dry-run: would gate and atomically publish best passing candidate (or $final_ckpt fallback) -> $WORK_ROOT/ckpt_best.pt"
  else
    if ! _validate_publish_ckpt "$best_ckpt" "$best_reas_json"; then
      if [[ "$best_ckpt" != "$final_ckpt" ]]; then
        echo "[wise-ft] publish gate failed for $best_ckpt; falling back to $final_ckpt" >&2
        best_ckpt="$final_ckpt"
        best_reas_json="$EVAL_DIR/final_reasoning.json"
        if ! _validate_publish_ckpt "$best_ckpt" "$best_reas_json"; then
          echo "error: publish gate failed for unmerged GRPO final; refusing to publish ckpt_best.pt" >&2
          exit 1
        fi
      else
        echo "error: publish gate failed for unmerged GRPO final; refusing to publish ckpt_best.pt" >&2
        exit 1
      fi
    fi
    echo "[wise-ft] publishing $best_ckpt -> $WORK_ROOT/ckpt_best.pt"
    publish_best "$best_ckpt"
    _update_state_json best_ckpt="$best_ckpt" baseline_score="$baseline_score" best_score="$best_score"
  fi
}

# ----------------------------- main flow -----------------------------
prep_data
train_3a
if [[ "$GATE_3A" == "1" ]]; then
  hard_gate "$S3A_DIR/ckpt_final.pt" "stage3a"
fi
train_3b
hard_gate "$S3B_DIR/ckpt_final.pt" "stage3b"
optional_gkd
if [[ "$GKD_READY" == "1" ]]; then
  hard_gate "$GKD_DIR/ckpt_final.pt" "gkd"
fi
optional_rft
if [[ "$RFT_READY" == "1" ]]; then
  base3_tag="stage3b"
  base3_ckpt="$S3B_DIR/ckpt_final.pt"
  if [[ "$GKD_READY" == "1" ]]; then
    base3_tag="gkd"
    base3_ckpt="$GKD_DIR/ckpt_final.pt"
  fi
  if hard_gate "$S3C_DIR/ckpt_final.pt" "stage3c" 1; then
    if _stage3c_compare_gate "$base3_tag"; then
      echo "[stage3c] comparative gate PASS vs $base3_tag; adopting stage3c."
      _update_state_json stage3c_status=adopted stage3c_ckpt="$S3C_DIR/ckpt_final.pt" stage3c_base="$base3_tag"
    else
      RFT_READY=0
      echo "[stage3c] FALLBACK: comparative gate vs $base3_tag failed; continuing with $base3_ckpt for GRPO."
      _update_state_json stage3c_status=fallback stage3c_fallback_ckpt="$base3_ckpt" stage3c_base="$base3_tag"
    fi
  else
    RFT_READY=0
    echo "[stage3c] FALLBACK: gate failed for $S3C_DIR/ckpt_final.pt; continuing with $base3_ckpt for GRPO."
    _update_state_json stage3c_status=fallback stage3c_fallback_ckpt="$base3_ckpt" stage3c_base="$base3_tag"
  fi
fi
train_grpo
final_eval_and_wise

echo "[stage34_v3] done. artifacts under $WORK_ROOT"
