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
VARIANT="${VARIANT:-looped_engram_50m_v4}"
STAGE2_CKPT="${STAGE2_CKPT:-}"          # required unless --skip-3a
DATA_DIR="${DATA_DIR:-}"                # dir containing/ receiving stage3a.jsonl / stage3b.jsonl
WORK_ROOT="${WORK_ROOT:-runs/stage34_v3}"
PY="${PY:-python3}"
SEQ_LEN="${SEQ_LEN:-2048}"
BATCH_SIZE="${BATCH_SIZE:-4}"
GRAD_ACCUM="${GRAD_ACCUM:-32}"
DTYPE="${DTYPE:-bf16}"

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
GATE_3A="${GATE_3A:-1}"
GATE_LIMIT="${GATE_LIMIT:-200}"
EVAL_NUM_LOOPS="${EVAL_NUM_LOOPS:-4,6,8}"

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
S3C_MAX_TOKENS="${S3C_MAX_TOKENS:-20000000}"
S3C_LR="${S3C_LR:-5e-6}"
S3C_MIN_LOOPS="${S3C_MIN_LOOPS:-$S3B_MIN_LOOPS}"
S3C_MAX_LOOPS="${S3C_MAX_LOOPS:-$S3B_MAX_LOOPS}"
S3C_LOOP_SCHEDULE="${S3C_LOOP_SCHEDULE:-$S3B_LOOP_SCHEDULE}"
S3C_EMBED_LR_MULT="${S3C_EMBED_LR_MULT:-0.15}"
S3C_ENGRAM_PLE_LR_MULT="${S3C_ENGRAM_PLE_LR_MULT:-0.1}"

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
FINAL_EVAL_TASKS_MC="${FINAL_EVAL_TASKS_MC:-hellaswag,piqa,arc_easy,arc_challenge,winogrande,sciq,lambada}"
FINAL_EVAL_TASKS_REASONING="${FINAL_EVAL_TASKS_REASONING:-svamp,gsm8k,bbh_bool,bbh_nav,bbh_track3}"
FINAL_EVAL_LIMIT="${FINAL_EVAL_LIMIT:-200}"

SFT_EXTRA_ARGS="${SFT_EXTRA_ARGS:-}"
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

run() {
  echo "+ $*"
  if [[ "$DRY_RUN" == "1" ]]; then return 0; fi
  "$@"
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

if [[ "$DRY_RUN" != "1" ]]; then
  if [[ "$SKIP_3A" == "1" && ! -f "$S3A_DIR/ckpt_final.pt" ]]; then
    echo "error: --skip-3a requires existing $S3A_DIR/ckpt_final.pt" >&2
    exit 2
  fi
  if [[ "$SKIP_3B" == "1" && ! -f "$S3B_DIR/ckpt_final.pt" ]]; then
    echo "error: --skip-3b requires existing $S3B_DIR/ckpt_final.pt" >&2
    exit 2
  fi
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
  [[ "$SKIP_3A" == "1" ]] && return 0
  if [[ "$RESUME" == "1" && "$DRY_RUN" != "1" && -f "$S3A_DIR/ckpt_final.pt" ]]; then
    echo "[stage3a] --resume: found $S3A_DIR/ckpt_final.pt; skipping completed stage."
    return 0
  fi
  local ckpt_args=()
  local resume_args=()
  local sft_cache_args=()
  if grep -q -- '--eval-cache-dir' train_sft.py && [[ -n "$EVAL_CACHE_DIR" ]]; then
    if [[ "$DRY_RUN" == "1" || ( -d "$EVAL_CACHE_DIR" && -n "$(ls -A "$EVAL_CACHE_DIR" 2>/dev/null)" ) ]]; then
      sft_cache_args=(--eval-cache-dir "$EVAL_CACHE_DIR")
    fi
  fi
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
    --engram-ple-lr-mult "$S3A_ENGRAM_PLE_LR_MULT" \
    --dtype "$DTYPE" \
    --stage-tag stage3a \
    --save-every "$SFT_SAVE_EVERY" \
    --keep-last-ckpts "$SFT_KEEP_LAST_CKPTS" \
    "${sft_cache_args[@]}" \
    "${resume_args[@]}" \
    "${SFT_PAD_ARGS[@]}" \
    $SFT_EXTRA_ARGS
}

# ----------------------------- Stage 3b SFT -----------------------------
train_3b() {
  [[ "$SKIP_3B" == "1" ]] && return 0
  if [[ "$RESUME" == "1" && "$DRY_RUN" != "1" && -f "$S3B_DIR/ckpt_final.pt" ]]; then
    echo "[stage3b] --resume: found $S3B_DIR/ckpt_final.pt; skipping completed stage."
    return 0
  fi
  local ckpt_args=()
  local resume_args=()
  local sft_cache_args=()
  if grep -q -- '--eval-cache-dir' train_sft.py && [[ -n "$EVAL_CACHE_DIR" ]]; then
    if [[ "$DRY_RUN" == "1" || ( -d "$EVAL_CACHE_DIR" && -n "$(ls -A "$EVAL_CACHE_DIR" 2>/dev/null)" ) ]]; then
      sft_cache_args=(--eval-cache-dir "$EVAL_CACHE_DIR")
    fi
  fi
  if [[ "$RESUME" == "1" && "$DRY_RUN" != "1" ]] && _has_resume_ckpt "$S3B_DIR"; then
    resume_args=(--resume auto)
  else
    ckpt_args=(--ckpt "$S3A_DIR/ckpt_final.pt")
    [[ "$RESUME" == "1" ]] && resume_args=(--resume auto)
  fi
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
    --engram-ple-lr-mult "$S3B_ENGRAM_PLE_LR_MULT" \
    --dtype "$DTYPE" \
    --stage-tag stage3b \
    --save-every "$SFT_SAVE_EVERY" \
    --keep-last-ckpts "$SFT_KEEP_LAST_CKPTS" \
    "${sft_cache_args[@]}" \
    "${resume_args[@]}" \
    "${SFT_PAD_ARGS[@]}" \
    $SFT_EXTRA_ARGS
}

# ----------------------------- pre-RL hard gate -----------------------------
# P0-2/D1: fail-closed gate on mean_acc_norm (NOT raw mean_acc), with per-task
# chance-adjusted floors, per-loop floors (r4/r6/r8), closed_think floor,
# eval_chat_smoke truncation check, and a per-task/per-loop summary table.
# Stage 3a, Stage 3b, GKD (if adopted), and optional Stage 3c all pass through here.
hard_gate() {
  local ckpt="${1:-$S3B_DIR/ckpt_final.pt}"
  local stage="${2:-stage3b}"
  local prefix="gate"
  if [[ "$stage" != "stage3b" ]]; then prefix="gate_${stage}"; fi
  if [[ "$DRY_RUN" != "1" && ! -f "$ckpt" ]]; then
    echo "error: hard_gate($stage): checkpoint missing: $ckpt" >&2
    exit 2
  fi
  if [[ "$GATE_CHAT_SMOKE" == "1" ]]; then
    # --gate exits 1 on empty/slop/repetition-loop/format-leak; set -e aborts.
    run "$PY" eval_chat_smoke.py --checkpoint "$ckpt" --gate \
      --max-new-tokens "$GATE_CHAT_MAX_NEW_TOKENS" \
      --out "$EVAL_DIR/${prefix}_chat_smoke.md" \
      --out-json "$EVAL_DIR/${prefix}_chat_smoke.json"
  fi
  run "$PY" eval_mc.py --checkpoint "$ckpt" --variant "$VARIANT" \
    --bos off \
    --tasks "$GATE_MC_TASKS" --limit "$GATE_LIMIT" \
    --loop-ensemble "$EVAL_NUM_LOOPS" \
    --out-json "$EVAL_DIR/${prefix}_mc.json"
  run "$PY" eval_reasoning.py --checkpoint "$ckpt" \
    --tasks "$GATE_REASONING_TASKS" --limit "$GATE_LIMIT" \
    --num-loops "$EVAL_NUM_LOOPS" \
    --output "$EVAL_DIR/${prefix}_reasoning.json"
  # Threshold check on the eval JSONs (MC acc_norm + reasoning per-task/per-loop).
  run "$PY" - \
    "$EVAL_DIR/${prefix}_mc.json" "$EVAL_DIR/${prefix}_reasoning.json" \
    "$EVAL_DIR/${prefix}_chat_smoke.json" "$stage" \
    "$GATE_MC_MIN_ACC" "$GATE_REASONING_MIN_ACC" "$GATE_REASONING_MIN_EXTRACT" \
    "$GATE_CLOSED_THINK_MIN" "$GATE_MC_PER_TASK_MARGIN" "$GATE_REASONING_PER_TASK_MARGIN" \
    "$GATE_MC_PER_TASK_FLOORS" "$GATE_MC_LOOP_FLOORS" \
    "$GATE_REASONING_PER_TASK_FLOORS" "$GATE_REASONING_LOOP_FLOORS" \
    "$EVAL_NUM_LOOPS" "$GATE_MC_TASKS" "$GATE_REASONING_TASKS" \
    "$GATE_MC_MAX_UNSCORED_FRAC" "$GATE_MC_MAX_TRUNCATED_FRAC" \
    "$GATE_CHAT_MAX_TRUNCATED_FRAC" "$GATE_CHAT_SMOKE" <<'PYEOF'
import json, math, sys

(
    mc_path, reas_path, chat_path, stage,
    mc_min_s, reas_min_acc_s, reas_min_extract_s, closed_think_min_s,
    mc_margin_s, reas_margin_s,
    mc_task_floors_s, mc_loop_floors_s, reas_task_floors_s, reas_loop_floors_s,
    expected_loops_s, mc_tasks_s, reas_tasks_s,
    mc_max_unscored_s, mc_max_truncated_s, chat_max_trunc_s, chat_smoke_s,
) = sys.argv[1:22]

mc_min = float(mc_min_s)
reas_min_acc = float(reas_min_acc_s)
reas_min_extract = float(reas_min_extract_s)
closed_think_min = float(closed_think_min_s)
mc_margin = float(mc_margin_s)
reas_margin = float(reas_margin_s)
mc_max_unscored = float(mc_max_unscored_s)
mc_max_truncated = float(mc_max_truncated_s)
chat_max_trunc = float(chat_max_trunc_s)

MC_CHANCE = {
    "hellaswag": 0.25, "piqa": 0.5, "arc_easy": 0.25, "arc_challenge": 0.25,
    "winogrande": 0.5, "sciq": 0.25, "lambada": 0.0, "openbookqa": 0.25,
    "boolq": 0.5, "mmlu": 0.25, "arc": 0.25,
}
REASONING_CHANCE = {
    "svamp": 0.0, "gsm8k": 0.0, "math500": 0.0,
    "bbh_bool": 0.5, "bbh_nav": 0.5, "bbh_track3": 1.0 / 3.0,
}

def load(p):
    try:
        with open(p) as f:
            return json.load(f)
    except Exception as exc:
        sys.exit(f"hard-gate FAIL: cannot read eval JSON {p}: {exc}")

def _finite_float(v):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    fv = float(v)
    return fv if math.isfinite(fv) else None

def _parse_floors(spec):
    out = {}
    for part in str(spec or "").split(","):
        part = part.strip()
        if not part or "=" not in part:
            continue
        k, v = part.rsplit("=", 1)
        try:
            fv = float(v)
        except ValueError:
            sys.exit(f"hard-gate FAIL: bad floor override {part!r}")
        if not math.isfinite(fv):
            sys.exit(f"hard-gate FAIL: non-finite floor override {part!r}")
        out[k.strip()] = fv
    return out

expected_loops = []
for tok in str(expected_loops_s).split(","):
    tok = tok.strip()
    if not tok:
        continue
    try:
        expected_loops.append(int(tok))
    except ValueError:
        sys.exit(f"hard-gate FAIL: bad EVAL_NUM_LOOPS value {tok!r}")
if not expected_loops:
    sys.exit("hard-gate FAIL: EVAL_NUM_LOOPS is empty")

mc_task_floors = _parse_floors(mc_task_floors_s)
mc_loop_floors = {int(k): v for k, v in _parse_floors(mc_loop_floors_s).items()}
reas_task_floors = _parse_floors(reas_task_floors_s)
reas_loop_floors = {int(k): v for k, v in _parse_floors(reas_loop_floors_s).items()}

# ---- eval_chat_smoke gate + truncation/unscored check ----
if chat_smoke_s == "1":
    chat = load(chat_path)
    gate_info = chat.get("gate")
    if isinstance(gate_info, dict) and gate_info.get("passed") is False:
        sys.exit(f"hard-gate FAIL: chat smoke gate failed: {gate_info.get('failures')}")
    for bad_key in ("n_empty", "n_slop", "n_unscored"):
        bad_v = chat.get(bad_key)
        if isinstance(bad_v, (int, float)) and not isinstance(bad_v, bool) and bad_v > 0:
            sys.exit(f"hard-gate FAIL: chat smoke reported {bad_key}={int(bad_v)}")
    n_turns = chat.get("n_turns")
    n_trunc = chat.get("n_truncated")
    if isinstance(n_turns, (int, float)) and not isinstance(n_turns, bool):
        if float(n_turns) <= 0 and "n_turns" in chat:
            sys.exit("hard-gate FAIL: chat smoke reported 0 turns")
        if isinstance(n_trunc, (int, float)) and not isinstance(n_trunc, bool):
            frac = float(n_trunc) / float(n_turns)
            if frac > chat_max_trunc:
                sys.exit(
                    f"hard-gate FAIL: chat smoke truncated {int(n_trunc)}/{int(n_turns)} "
                    f"({frac:.3f}) > {chat_max_trunc}"
                )
    elif isinstance(n_trunc, (int, float)) and not isinstance(n_trunc, bool) and n_trunc > 0:
        sys.exit(f"hard-gate FAIL: chat smoke reported {int(n_trunc)} truncated turns")

# ---- MC gate: gate on mean_acc_norm (never raw mean_acc) ----
mc = load(mc_path)
raw_tasks = mc.get("tasks")
if not isinstance(raw_tasks, list):
    raw_tasks = mc.get("results", [])
mc_tasks = [
    t for t in raw_tasks
    if isinstance(t, dict) and t.get("kind", "mc") != "generative"
]
if not mc_tasks:
    sys.exit("hard-gate FAIL: MC eval JSON has no MC task results")

task_rows = {}
loop_task_vals = {r: [] for r in expected_loops}
mc_unscored_bad = []
for t in mc_tasks:
    name = str(t.get("task") or t.get("name") or "unknown")
    acc_norm = _finite_float(t.get("acc_norm"))
    if acc_norm is None:
        # Compute from per-loop acc_norm if task-level missing? No: fail closed.
        sys.exit(f"hard-gate FAIL: MC task {name} missing finite acc_norm (mean_acc_norm required)")
    floor = mc_task_floors.get(
        name, MC_CHANCE.get(name, 0.0) + mc_margin
    )
    if acc_norm < floor:
        sys.exit(
            f"hard-gate FAIL: MC task {name} acc_norm {acc_norm:.4f} < chance-adjusted floor {floor:.4f}"
        )
    ens = t.get("ensemble")
    per = ens.get("per_loop") if isinstance(ens, dict) else None
    loop_map = {}
    if isinstance(per, list):
        for pl in per:
            if not isinstance(pl, dict):
                continue
            nl = pl.get("num_loops")
            if isinstance(nl, bool) or not isinstance(nl, (int, float)):
                continue
            if not math.isfinite(float(nl)):
                continue
            val = _finite_float(pl.get("acc_norm"))
            if val is None:
                val = _finite_float(pl.get("acc"))
            if val is not None:
                loop_map[int(nl)] = val
    for rloop in expected_loops:
        if rloop not in loop_map:
            sys.exit(
                f"hard-gate FAIL: MC task {name} missing finite r{rloop} per-loop metric"
            )
        loop_task_vals[rloop].append(loop_map[rloop])
    task_rows[name] = {"acc_norm": acc_norm, "floor": floor, "loops": loop_map}
    n_items = _finite_float(t.get("n"))
    if n_items is not None and n_items > 0:
        fully_unscored = _finite_float(t.get("items_fully_unscored"))
        if fully_unscored is not None and fully_unscored / n_items > mc_max_unscored:
            mc_unscored_bad.append(f"{name}:items_fully_unscored={int(fully_unscored)}/{int(n_items)}")
        unscored = _finite_float(t.get("unscored_count"))
        if unscored is not None and unscored / (n_items * 2.0) > mc_max_unscored:
            mc_unscored_bad.append(f"{name}:unscored_count={int(unscored)}")
        trunc = _finite_float(t.get("truncated_count"))
        if trunc is not None and trunc / n_items > mc_max_truncated:
            mc_unscored_bad.append(f"{name}:truncated_count={int(trunc)}/{int(n_items)}")
if mc_unscored_bad:
    sys.exit("hard-gate FAIL: MC unscored/truncated fraction exceeded: " + "; ".join(mc_unscored_bad))

top_mc = _finite_float(mc.get("mean_acc_norm"))
if top_mc is None:
    top_mc = sum(r["acc_norm"] for r in task_rows.values()) / len(task_rows)
if not math.isfinite(top_mc) or top_mc < mc_min:
    sys.exit(f"hard-gate FAIL: MC mean_acc_norm {top_mc:.4f} < {mc_min}")

mc_loop_means = {}
for rloop in expected_loops:
    vals = loop_task_vals[rloop]
    if len(vals) != len(task_rows) or not vals:
        sys.exit(f"hard-gate FAIL: missing MC task values for loop r{rloop}")
    mean_loop = sum(vals) / len(vals)
    floor = mc_loop_floors.get(rloop, mc_min)
    if mean_loop < floor:
        sys.exit(
            f"hard-gate FAIL: MC loop r{rloop} mean_acc_norm {mean_loop:.4f} < {floor}"
        )
    mc_loop_means[rloop] = mean_loop

print(f"[hard-gate:{stage}] MC per-task/per-loop summary (mean_acc_norm floor={mc_min}):")
loop_hdr = " ".join(f"r{r}={mc_loop_means[r]:.4f}" for r in expected_loops)
for name in sorted(task_rows):
    row = task_rows[name]
    loop_txt = " ".join(
        f"r{r}={row['loops'][r]:.4f}" for r in expected_loops
    )
    print(f"  MC {name:14s} acc_norm={row['acc_norm']:.4f} floor={row['floor']:.4f} | {loop_txt}")
print(f"  MC {'MEAN':14s} acc_norm={top_mc:.4f} | {loop_hdr}")

# ---- Reasoning gate: per-task chance floors, per-loop floors, closed_think ----
reas = load(reas_path)
runs = reas.get("runs")
task_floor_vals = {}
loop_acc_means = {}
loop_extract_means = {}
loop_closed_means = {}
all_reas_metrics = []

def _check_reas_task(name, acc, extract, closed, loop_label):
    floor = reas_task_floors.get(name, REASONING_CHANCE.get(name, 0.0) + reas_margin)
    if acc < floor:
        sys.exit(
            f"hard-gate FAIL: reasoning task {name}{loop_label} acc {acc:.4f} < "
            f"chance-adjusted floor {floor:.4f}"
        )
    if closed < closed_think_min:
        sys.exit(
            f"hard-gate FAIL: reasoning task {name}{loop_label} closed_think_rate "
            f"{closed:.4f} < {closed_think_min}"
        )

if isinstance(runs, list) and runs:
    run_by_loop = {}
    for r in runs:
        if not isinstance(r, dict):
            continue
        nl = r.get("num_loops")
        if isinstance(nl, bool) or not isinstance(nl, (int, float)):
            continue
        run_by_loop[int(nl)] = r
    missing_loops = [r for r in expected_loops if r not in run_by_loop]
    if missing_loops:
        sys.exit(
            "hard-gate FAIL: reasoning runs missing expected loop(s): "
            + ",".join(f"r{r}" for r in missing_loops)
        )
    for rloop in expected_loops:
        tasks = run_by_loop[rloop].get("tasks")
        if not isinstance(tasks, list) or not tasks:
            sys.exit(f"hard-gate FAIL: reasoning r{rloop} task breakdown missing or empty")
        accs = []
        exts = []
        closeds = []
        for t in tasks:
            if not isinstance(t, dict):
                sys.exit(f"hard-gate FAIL: malformed reasoning task entry at r{rloop}")
            name = str(t.get("task") or t.get("name") or "unknown")
            acc = _finite_float(t.get("acc"))
            ext = _finite_float(t.get("extract_rate"))
            closed = _finite_float(t.get("closed_think_rate"))
            if acc is None or ext is None or closed is None:
                sys.exit(
                    f"hard-gate FAIL: reasoning task {name} r{rloop} has non-finite or "
                    f"missing acc/extract_rate/closed_think_rate"
                )
            _check_reas_task(name, acc, ext, closed, f" r{rloop}")
            accs.append(acc)
            exts.append(ext)
            closeds.append(closed)
            all_reas_metrics.append((name, rloop, acc, ext, closed))
            task_floor_vals.setdefault(name, []).append(acc)
        mean_acc_l = sum(accs) / len(accs)
        mean_ext_l = sum(exts) / len(exts)
        mean_closed_l = sum(closeds) / len(closeds)
        floor = reas_loop_floors.get(rloop, reas_min_acc)
        if mean_acc_l < floor:
            sys.exit(
                f"hard-gate FAIL: reasoning loop r{rloop} mean acc {mean_acc_l:.4f} < {floor}"
            )
        loop_acc_means[rloop] = mean_acc_l
        loop_extract_means[rloop] = mean_ext_l
        loop_closed_means[rloop] = mean_closed_l
    mean_acc = sum(loop_acc_means.values()) / len(loop_acc_means)
    mean_extract = sum(loop_extract_means.values()) / len(loop_extract_means)
    mean_closed = sum(loop_closed_means.values()) / len(loop_closed_means)
else:
    # Legacy/hf_model tasks[*] shape or empty runs: fail closed on thresholds
    # using top-level fields (0.0 when absent), preserving the extract message.
    tasks = reas.get("tasks") if isinstance(reas.get("tasks"), list) else []
    if tasks:
        accs, exts, closeds = [], [], []
        for t in tasks:
            if not isinstance(t, dict):
                continue
            name = str(t.get("task") or t.get("name") or "unknown")
            acc = _finite_float(t.get("acc"))
            ext = _finite_float(t.get("extract_rate"))
            closed = _finite_float(t.get("closed_think_rate"))
            if acc is None or ext is None or closed is None:
                sys.exit(
                    f"hard-gate FAIL: reasoning task {name} has non-finite or missing "
                    f"acc/extract_rate/closed_think_rate"
                )
            _check_reas_task(name, acc, ext, closed, "")
            accs.append(acc); exts.append(ext); closeds.append(closed)
            task_floor_vals.setdefault(name, []).append(acc)
            all_reas_metrics.append((name, 0, acc, ext, closed))
        mean_acc = sum(accs) / len(accs)
        mean_extract = sum(exts) / len(exts)
        mean_closed = sum(closeds) / len(closeds)
    else:
        mean_acc = _finite_float(reas.get("mean_acc"))
        if mean_acc is None:
            mean_acc = 0.0
        mean_extract = _finite_float(reas.get("mean_extract_rate"))
        if mean_extract is None:
            mean_extract = 0.0
        mean_closed = 1.0

if not math.isfinite(mean_acc) or mean_acc < reas_min_acc:
    sys.exit(f"hard-gate FAIL: reasoning acc {mean_acc:.4f} < {reas_min_acc}")
if not math.isfinite(mean_extract) or mean_extract < reas_min_extract:
    sys.exit(f"hard-gate FAIL: reasoning extract {mean_extract:.4f} < {reas_min_extract}")
if not math.isfinite(mean_closed) or mean_closed < closed_think_min:
    sys.exit(
        f"hard-gate FAIL: reasoning closed_think_rate {mean_closed:.4f} < {closed_think_min}"
    )

print(f"[hard-gate:{stage}] reasoning per-task/per-loop summary (closed_think_min={closed_think_min}):")
for name in sorted(task_floor_vals):
    vals = task_floor_vals[name]
    floor = reas_task_floors.get(name, REASONING_CHANCE.get(name, 0.0) + reas_margin)
    print(
        f"  REAS {name:14s} mean_acc={sum(vals)/len(vals):.4f} floor={floor:.4f} "
        f"loops={len(vals)}"
    )
for rloop in expected_loops:
    if rloop in loop_acc_means:
        print(
            f"  REAS loop r{rloop}: acc={loop_acc_means[rloop]:.4f} "
            f"extract={loop_extract_means[rloop]:.4f} "
            f"closed_think={loop_closed_means[rloop]:.4f}"
        )
print(
    f"hard-gate PASS: stage={stage} mc_acc_norm={top_mc:.4f} "
    f"reas_acc={mean_acc:.4f} extract={mean_extract:.4f} "
    f"closed_think={mean_closed:.4f}"
)
PYEOF
}

# ----------------------------- optional on-policy GKD -----------------------------
# Runs only when ENABLE_GKD=1 AND an online vLLM teacher URL is configured;
# rejects offline logits dirs since --on-policy-gkd requires an online teacher.
_write_gkd_source_marker() {
  local marker="$GKD_DIR/.stage3b_source.json"
  "$PY" - "$STAGE2_CKPT" "$S3B_DIR/ckpt_final.pt" "$VARIANT" "$marker" <<'PYEOF'
import json, os, sys
stage2, s3b, variant, marker = sys.argv[1:5]
def _stat(p):
    try:
        st = os.stat(p)
        return {
            "path": os.path.abspath(p),
            "realpath": os.path.realpath(p),
            "size": st.st_size,
            "mtime_ns": st.st_mtime_ns,
        }
    except OSError:
        return {"path": os.path.abspath(p)}
with open(marker, "w", encoding="utf-8") as f:
    json.dump(
        {
            "source_ckpt": _stat(s3b),
            "stage2_ckpt": _stat(stage2),
            "variant": variant,
        },
        f,
        indent=2,
    )
PYEOF
}

_validate_gkd_source_marker() {
  local marker="$GKD_DIR/.stage3b_source.json"
  [[ -f "$marker" ]] || return 1
  "$PY" - "$marker" "$S3B_DIR/ckpt_final.pt" "$VARIANT" <<'PYEOF'
import json, os, sys
marker, s3b, variant = sys.argv[1:4]
try:
    with open(marker, encoding="utf-8") as f:
        meta = json.load(f)
except Exception:
    raise SystemExit(1)
rec = meta.get("source_ckpt") or {}
if meta.get("variant") != variant:
    raise SystemExit(1)
try:
    st = os.stat(s3b)
except OSError:
    raise SystemExit(1)
if rec.get("realpath") != os.path.realpath(s3b):
    raise SystemExit(1)
if rec.get("size") != st.st_size or rec.get("mtime_ns") != st.st_mtime_ns:
    raise SystemExit(1)
PYEOF
}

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
  if [[ "$RESUME" == "1" && "$DRY_RUN" != "1" && -f "$GKD_DIR/ckpt_final.pt" ]]; then
    if _validate_gkd_source_marker; then
      echo "[gkd] --resume: found $GKD_DIR/ckpt_final.pt with verified Stage 3b source metadata; skipping completed stage."
      GKD_READY=1
      return 0
    else
      echo "[gkd] WARNING: $GKD_DIR/ckpt_final.pt has no valid Stage 3b source marker; NOT adopting stale GKD checkpoint."
      GKD_READY=0
      return 0
    fi
  fi
  local gkd_prompts="$GKD_PROMPTS"
  [[ -z "$gkd_prompts" ]] && gkd_prompts="$DATA_DIR/stage3b.jsonl"
  local kd_damp_args=()
  if grep -q -- '--embed-lr-mult' train_kd.py; then
    kd_damp_args+=(--embed-lr-mult "$GKD_EMBED_LR_MULT")
  fi
  if grep -q -- '--engram-ple-lr-mult' train_kd.py; then
    kd_damp_args+=(--engram-ple-lr-mult "$GKD_ENGRAM_PLE_LR_MULT")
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
    _write_gkd_source_marker
    GKD_READY=1
  else
    return $?
  fi
}

# ----------------------------- optional Stage 3c RFT -----------------------------
# Off by default (P1-16). Finite rollout budget, runner-level resume, and a
# post-3c hard gate before GRPO adopts the stage3c checkpoint.
optional_rft() {
  [[ "$ENABLE_RFT" == "1" ]] || return 0
  local base_ckpt="$S3B_DIR/ckpt_final.pt"
  if [[ "$GKD_READY" == "1" && ( "$DRY_RUN" == "1" || -f "$GKD_DIR/ckpt_final.pt" ) ]]; then
    base_ckpt="$GKD_DIR/ckpt_final.pt"
  fi
  local rft_jsonl="$RFT_OUT_DIR/stage3c_rft.jsonl"
  if [[ "$RESUME" == "1" && "$DRY_RUN" != "1" && -f "$S3C_DIR/ckpt_final.pt" ]]; then
    echo "[rft] --resume: found completed $S3C_DIR/ckpt_final.pt; skipping rollout generation and stage3c SFT."
    RFT_READY=1
    return 0
  fi
  local gen_needed=1
  if [[ "$RESUME" == "1" && "$DRY_RUN" != "1" && -s "$rft_jsonl" ]]; then
    echo "[rft] --resume: found existing $rft_jsonl; skipping rollout generation."
    gen_needed=0
  fi
  if [[ "$gen_needed" == "1" ]]; then
    local gen_args=(--ckpt "$base_ckpt" --variant "$VARIANT"
      --dtype "$RFT_DTYPE" --batch-size "$RFT_BATCH_SIZE"
      --num-samples "$RFT_NUM_SAMPLES" --temperature "$RFT_TEMPERATURE"
      --top-p "$RFT_TOP_P" --max-new-tokens "$RFT_MAX_NEW_TOKENS"
      --max-per-prompt "$RFT_MAX_PER_PROMPT"
      --replay-3a-frac "$RFT_REPLAY_3A_FRAC"
      --from-stage3b "$DATA_DIR" --out-dir "$RFT_OUT_DIR"
      --max-prompts "$RFT_MAX_PROMPTS" --max-kept-rows "$RFT_MAX_KEPT_ROWS"
      --think-mode "$RFT_THINK_MODE" --seed "$RFT_SEED")
    [[ -n "$RFT_NUM_LOOPS" ]] && gen_args+=(--num-loops "$RFT_NUM_LOOPS")
    [[ -n "$RFT_PROMPTS" ]] && gen_args+=(--prompts "$RFT_PROMPTS")
    run "$PY" scripts/generate_rft_rollouts.py "${gen_args[@]}"
  fi
  if [[ "$DRY_RUN" != "1" && ! -s "$rft_jsonl" ]]; then
    echo "error: $rft_jsonl is missing or empty (kept_rows == 0); refusing to run stage 3c sft on empty data" >&2
    exit 3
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
    --variant "$VARIANT" \
    "${ckpt_args[@]}" \
    --sft-data "$rft_jsonl" \
    --out-dir "$S3C_DIR" \
    --seq-len "$SEQ_LEN" \
    --batch-size "$BATCH_SIZE" \
    --grad-accum "$GRAD_ACCUM" \
    --max-tokens "$S3C_MAX_TOKENS" \
    --lr "$S3C_LR" \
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
    "${SFT_PAD_ARGS[@]}" \
    $SFT_EXTRA_ARGS
  RFT_READY=1
}

# ----------------------------- Stage 4 GRPO -----------------------------
train_grpo() {
  if [[ "$RESUME" == "1" && "$DRY_RUN" != "1" && -f "$GRPO_DIR/ckpt_final.pt" ]]; then
    echo "[grpo] --resume: found $GRPO_DIR/ckpt_final.pt; skipping completed stage."
    return 0
  fi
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
  local best_score=""
  local old_ifs="$IFS"
  IFS=',' read -ra wise_alphas <<< "$WISE_FT_ALPHAS"
  IFS="$old_ifs"
  for alpha in "${wise_alphas[@]}"; do
    local tag="a${alpha}"
    local out_ckpt="$WISE_DIR/ckpt_${tag}.pt"
    local cand_mc_json="$EVAL_DIR/wise_${tag}_mc.json"
    local cand_reas_json="$EVAL_DIR/wise_${tag}_reasoning.json"
    local merge_args=(--base-ckpt "$base_ckpt" --ft-ckpt "$final_ckpt"
      --alpha "$alpha" --out "$out_ckpt"
      --min-engram-retention "$WISE_FT_MIN_ENGRAM_RETENTION"
      --merge-method "$WISE_FT_MERGE_METHOD")
    if [[ -n "$WISE_FT_ENGRAM_ALPHA" ]]; then
      merge_args+=(--engram-alpha "$WISE_FT_ENGRAM_ALPHA")
    elif [[ -n "$WISE_FT_ENGRAM_PLE_ALPHA" ]]; then
      # Decouple PLE gate alpha while keeping Engram tables 100% from ft (avoids
      # mutual exclusion between --keep-engram-from and --engram-ple-alpha).
      merge_args+=(--engram-alpha 1.0)
    else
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
          local is_better
          if ! is_better=$("$PY" - "$cand_score" "${best_score:-}" <<'PYEOF'
import sys
cand = float(sys.argv[1])
best = float(sys.argv[2]) if sys.argv[2] else float("-inf")
print("1" if cand > best else "0")
PYEOF
          ); then
            echo "[wise-ft] alpha=$alpha score comparison failed; continuing sweep." >&2
            continue
          fi
          if [[ "$is_better" == "1" ]]; then
            best_score="$cand_score"
            best_ckpt="$out_ckpt"
          fi
        fi
      else
        echo "[wise-ft] alpha=$alpha score extraction failed; continuing sweep." >&2
        continue
      fi
    fi
  done
  if [[ "$DRY_RUN" == "1" ]]; then
    echo "[wise-ft] dry-run: would atomically publish best passing candidate (or $final_ckpt fallback) -> $WORK_ROOT/ckpt_best.pt"
  else
    echo "[wise-ft] publishing $best_ckpt -> $WORK_ROOT/ckpt_best.pt"
    publish_best "$best_ckpt"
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
  hard_gate "$S3C_DIR/ckpt_final.pt" "stage3c"
fi
train_grpo
final_eval_and_wise

echo "[stage34_v3] done. artifacts under $WORK_ROOT"
