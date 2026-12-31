#!/usr/bin/env bash
# Stage 3 two-stage SFT runner: Stage 3a (General Instruct) -> eval -> Stage 3b (Distilled Reasoning) -> eval.
# Optional Stage 3c (--enable-rft): on-policy rejection-sampling RFT from the Stage 3b
# checkpoint (rollout generation + two-stage filter + low-LR short-budget SFT).
#
# Rationale: MobileLLM-R1 showed joint general+reasoning SFT drops GSM8K 68.5 -> 53.1,
# so Stage 3 MUST be two distinct sequential runs. Stage 3b starts from the Stage 3a
# checkpoint via --ckpt with a FRESH out-dir, which resets the optimizer and LR schedule
# cleanly (train_sft.py refuses --ckpt combined with --resume for exactly this reason).
#
# Usage:
#   bash scripts/run_stage3_sft.sh \
#     --variant looped_engram_50m_v4 \
#     --stage2-ckpt /path/to/stage2_kd/ckpt_final.pt \
#     --data-dir /path/to/stage3_data \
#     --work-root runs/stage3 \
#     [--skip-3a] [--skip-3b] [--eval-between] [--enable-rft] [--enable-wise-ft] [--dry-run]
#
# Defaults (overridable via env): see "KNOBS" below.
set -euo pipefail

# ----------------------------- KNOBS (env-overridable) -----------------------------
VARIANT="${VARIANT:-looped_engram_50m_v4}"
STAGE2_CKPT="${STAGE2_CKPT:-}"          # required unless --skip-3a
DATA_DIR="${DATA_DIR:-}"                # dir containing stage3a.jsonl / stage3b.jsonl
WORK_ROOT="${WORK_ROOT:-runs/stage3}"
SEQ_LEN="${SEQ_LEN:-2048}"
BATCH_SIZE="${BATCH_SIZE:-4}"
GRAD_ACCUM="${GRAD_ACCUM:-8}"
# Stage 3a: 60M tokens, LR 1.5e-5, WSD, uniform R=4..8 (preset stage3a)
S3A_MAX_TOKENS="${S3A_MAX_TOKENS:-60000000}"
S3A_LR="${S3A_LR:-1.5e-5}"
S3A_MIN_LOOPS="${S3A_MIN_LOOPS:-4}"
S3A_MAX_LOOPS="${S3A_MAX_LOOPS:-8}"
S3A_LOOP_SCHEDULE="${S3A_LOOP_SCHEDULE:-uniform}"
# Stage 3b: 80M tokens, LR 1e-5, WSD, high_weighted R=4..8 (preset stage3b)
S3B_MAX_TOKENS="${S3B_MAX_TOKENS:-80000000}"
S3B_LR="${S3B_LR:-1e-5}"
S3B_MIN_LOOPS="${S3B_MIN_LOOPS:-4}"
S3B_MAX_LOOPS="${S3B_MAX_LOOPS:-8}"
S3B_LOOP_SCHEDULE="${S3B_LOOP_SCHEDULE:-high_weighted}"
SFT_SAVE_EVERY="${SFT_SAVE_EVERY:-25}"
SFT_KEEP_LAST_CKPTS="${SFT_KEEP_LAST_CKPTS:-8}"
EVAL_CACHE_DIR="${EVAL_CACHE_DIR:-}"
# Eval between stages (and after 3b). Set EVAL_between=0 to skip.
EVAL_BETWEEN="${EVAL_BETWEEN:-1}"
EVAL_TASKS_REASONING="${EVAL_TASKS_REASONING:-svamp,gsm8k,bbh_bool,bbh_nav,bbh_track3}"
EVAL_TASKS_MC="${EVAL_TASKS_MC:-hellaswag,piqa,arc_easy,winogrande}"
EVAL_LIMIT="${EVAL_LIMIT:-200}"
# P1-4: multi-loop eval spec so r=4->r=8 monotonicity is ALWAYS measured in
# Stage 3 evals. eval_reasoning.py accepts --num-loops as a comma-separated
# list; eval_mc.py's --num-loops is a SINGLE int, so its multi-loop form is
# --loop-ensemble (per-loop accs feed the r=8 monotonicity gate in
# merge_wise_ft.py --eval-gate).
EVAL_NUM_LOOPS="${EVAL_NUM_LOOPS:-4,6,8}"
EVAL_REASONING_LOOP_ARGS=(--num-loops "$EVAL_NUM_LOOPS")
EVAL_MC_LOOP_ARGS=(--loop-ensemble "$EVAL_NUM_LOOPS")
# Extra args passed through to train_sft.py (e.g. "--no-compile --dtype fp32" for CPU smoke)
SFT_EXTRA_ARGS="${SFT_EXTRA_ARGS:-}"
# Stage 3c on-policy RFT (OPTIONAL, off by default; enable with --enable-rft or ENABLE_RFT=1).
# Rollouts are generated from the Stage 3b checkpoint, filtered (trajectory + outcome),
# optionally mixed with Stage 3a replay, then SFT continues from the 3b ckpt with a
# FRESH out-dir (fresh optimizer), low LR, and a short token budget.
ENABLE_RFT="${ENABLE_RFT:-0}"
S3C_MAX_TOKENS="${S3C_MAX_TOKENS:-20000000}"
S3C_LR="${S3C_LR:-5e-6}"
S3C_LR_SCHEDULE="${S3C_LR_SCHEDULE:-wsd}"
S3C_MIN_LOOPS="${S3C_MIN_LOOPS:-4}"
S3C_MAX_LOOPS="${S3C_MAX_LOOPS:-8}"
S3C_LOOP_SCHEDULE="${S3C_LOOP_SCHEDULE:-high_weighted}"
S3C_GRAD_CKPT_MODE="${S3C_GRAD_CKPT_MODE:-loop}"
S3C_DEEP_SUPERVISION="${S3C_DEEP_SUPERVISION:-stochastic}"
RFT_DTYPE="${RFT_DTYPE:-bf16}"
RFT_BATCH_SIZE="${RFT_BATCH_SIZE:-8}"
RFT_NUM_SAMPLES="${RFT_NUM_SAMPLES:-8}"
RFT_TEMPERATURE="${RFT_TEMPERATURE:-0.7}"
RFT_TOP_P="${RFT_TOP_P:-0.95}"
RFT_MAX_NEW_TOKENS="${RFT_MAX_NEW_TOKENS:-512}"
RFT_MAX_PER_PROMPT="${RFT_MAX_PER_PROMPT:-2}"
RFT_MAX_PROMPTS="${RFT_MAX_PROMPTS:-2000}"
RFT_MAX_KEPT_ROWS="${RFT_MAX_KEPT_ROWS:-4000}"
RFT_REPLAY_3A_FRAC="${RFT_REPLAY_3A_FRAC:-0.15}"
RFT_NUM_LOOPS="${RFT_NUM_LOOPS:-}"        # empty = checkpoint default loop count
RFT_PROMPTS="${RFT_PROMPTS:-}"            # extra comma-separated prompt JSONL files
RFT_SYNTHETIC="${RFT_SYNTHETIC:-0}"       # offline reasoning_tasks verifiable prompts
RFT_OUT_DIR="${RFT_OUT_DIR:-}"            # default: DATA_DIR
RFT_EXTRA_ARGS="${RFT_EXTRA_ARGS:-}"      # extra args for generate_rft_rollouts.py
# Eval-gated WiSE-FT merge (OPTIONAL, off by default; enable with --enable-wise-ft or
# ENABLE_WISE_FT=1). After the final stage, builds ONE WiSE-FT candidate between the
# Stage 3a checkpoint (base) and the final stage checkpoint (3b, or 3c when RFT ran),
# guarded by the engram exclusive-fact retention gate (merge_wise_ft.py
# --min-engram-retention, default 0.80; blind averaging can destroy 33-49% of
# exclusive facts, docs/NICHE_RESEARCH_SWARM_3RUNS.md). The candidate is then evaled
# (reasoning + MC) and PROMOTED to $WORK_ROOT/ckpt_best.pt only when it matches the
# unmerged baseline within WISE_FT_EVAL_TOL on both evals; otherwise the unmerged
# checkpoint is copied there instead (automatic fallback). A merge-gate rejection
# (exit 3) also falls back. Existing flows are untouched while this is off.
ENABLE_WISE_FT="${ENABLE_WISE_FT:-0}"
WISE_FT_ALPHA="${WISE_FT_ALPHA:-0.3}"
WISE_FT_ENGRAM_ALPHA="${WISE_FT_ENGRAM_ALPHA:-}"        # empty = keep engram from ft (default below)
WISE_FT_MIN_ENGRAM_RETENTION="${WISE_FT_MIN_ENGRAM_RETENTION:-0.80}"
WISE_FT_BASE_CKPT="${WISE_FT_BASE_CKPT:-}"              # default: STAGE2_CKPT if set, else Stage 3a
WISE_FT_EVAL_TOL="${WISE_FT_EVAL_TOL:-0.015}"
WISE_FT_EVAL_LOOP_TOL="${WISE_FT_EVAL_LOOP_TOL:-}"      # empty = same as WISE_FT_EVAL_TOL
# P1-4/P1-8/P2-063: keep-engram default with explicit opt-out. UNSET
# WISE_FT_KEEP_ENGRAM_FROM defaults to "ft" when no engram alpha is configured,
# copying Engram weights verbatim from the fine-tuned checkpoint (exempting them
# from the cross-source averaging retention gate while still recording probe stats).
# An explicitly EMPTY value or "none" opts out into blended Engram averaging, where
# WISE_FT_MIN_ENGRAM_RETENTION enforces the retention gate.
if [[ -z "${WISE_FT_KEEP_ENGRAM_FROM+x}" ]]; then
  WISE_FT_KEEP_ENGRAM_FROM=""
  if [[ -z "$WISE_FT_ENGRAM_ALPHA" ]]; then
    WISE_FT_KEEP_ENGRAM_FROM="ft"
  fi
fi
if [[ "$WISE_FT_KEEP_ENGRAM_FROM" == "none" ]]; then
  WISE_FT_KEEP_ENGRAM_FROM=""
fi
# ----------------------------------------------------------------------------------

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
    --skip-3a) SKIP_3A=1; shift;;
    --skip-3b) SKIP_3B=1; shift;;
    --resume) RESUME=1; shift;;
    --no-eval-between) EVAL_BETWEEN=0; shift;;
    --enable-rft) ENABLE_RFT=1; shift;;
    --enable-wise-ft) ENABLE_WISE_FT=1; shift;;
    --dry-run) DRY_RUN=1; shift;;
    *) echo "unknown arg: $1" >&2; exit 2;;
  esac
done

PY="${PYTHON:-python3}"
SFT_A_DIR="$WORK_ROOT/stage3a"
SFT_B_DIR="$WORK_ROOT/stage3b"
EVAL_MID_DIR="$WORK_ROOT/eval_after_3a"
EVAL_FINAL_DIR="$WORK_ROOT/eval_after_3b"
[[ -z "$EVAL_CACHE_DIR" ]] && EVAL_CACHE_DIR="$DATA_DIR/eval_cache"

run() {
  echo "+ $*"
  if [[ "$DRY_RUN" == "1" ]]; then return 0; fi
  "$@"
}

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
  echo "error: --data-dir (or DATA_DIR) is required; run scripts/prepare_stage3_sft.py first" >&2
  exit 2
fi
if [[ "$SKIP_3A" == "0" && -z "$STAGE2_CKPT" ]]; then
  if ! { [[ "$RESUME" == "1" ]] && { [[ -f "$SFT_A_DIR/ckpt_final.pt" ]] || _has_resume_ckpt "$SFT_A_DIR"; }; }; then
    echo "error: --stage2-ckpt (or STAGE2_CKPT) is required for Stage 3a (pass --skip-3a to start from an existing 3a ckpt)" >&2
    exit 2
  fi
fi

mkdir -p "$WORK_ROOT"

# ----------------------------- Stage 3a: General Instruct -----------------------------
S3A_CKPT=""
if [[ "$SKIP_3A" == "0" ]]; then
  if [[ "$RESUME" == "1" && "$DRY_RUN" != "1" && -f "$SFT_A_DIR/ckpt_final.pt" ]]; then
    echo "[stage3a] --resume: found $SFT_A_DIR/ckpt_final.pt; skipping completed stage."
  else
    echo "=== stage 3a: general instruct (variant=$VARIANT) ==="
    s3a_ckpt_args=()
    s3a_resume_args=()
    s3a_cache_args=()
    if [[ "$RESUME" == "1" && "$DRY_RUN" != "1" ]] && _has_resume_ckpt "$SFT_A_DIR"; then
      s3a_resume_args=(--resume auto)
    else
      s3a_ckpt_args=(--ckpt "$STAGE2_CKPT")
      [[ "$RESUME" == "1" ]] && s3a_resume_args=(--resume auto)
    fi
    if grep -q -- '--eval-cache-dir' train_sft.py && [[ -n "$EVAL_CACHE_DIR" ]]; then
      if [[ "$DRY_RUN" == "1" || ( -d "$EVAL_CACHE_DIR" && -n "$(ls -A "$EVAL_CACHE_DIR" 2>/dev/null)" ) ]]; then
        s3a_cache_args=(--eval-cache-dir "$EVAL_CACHE_DIR")
      fi
    fi
    run "$PY" train_sft.py \
      --preset stage3a \
      --variant "$VARIANT" \
      "${s3a_ckpt_args[@]}" \
      --sft-data "$DATA_DIR/stage3a.jsonl" \
      --out-dir "$SFT_A_DIR" \
      --seq-len "$SEQ_LEN" \
      --batch-size "$BATCH_SIZE" \
      --grad-accum "$GRAD_ACCUM" \
      --max-tokens "$S3A_MAX_TOKENS" \
      --lr "$S3A_LR" \
      --min-loops "$S3A_MIN_LOOPS" \
      --max-loops "$S3A_MAX_LOOPS" \
      --loop-schedule "$S3A_LOOP_SCHEDULE" \
      --save-every "$SFT_SAVE_EVERY" \
      --keep-last-ckpts "$SFT_KEEP_LAST_CKPTS" \
      "${s3a_cache_args[@]}" \
      --stage-tag stage3a \
      "${s3a_resume_args[@]}" \
      $SFT_EXTRA_ARGS
  fi
  S3A_CKPT="$SFT_A_DIR/ckpt_final.pt"
else
  S3A_CKPT="$SFT_A_DIR/ckpt_final.pt"
  echo "=== skipping stage 3a; expecting existing ckpt at $S3A_CKPT ==="
fi

# ----------------------------- Eval after 3a (gate for 3b) -----------------------------
if [[ "$EVAL_BETWEEN" == "1" ]]; then
  echo "=== eval after stage 3a -> $EVAL_MID_DIR ==="
  mkdir -p "$EVAL_MID_DIR"
  run "$PY" eval_reasoning.py --checkpoint "$S3A_CKPT" \
    --tasks "$EVAL_TASKS_REASONING" --limit "$EVAL_LIMIT" \
    "${EVAL_REASONING_LOOP_ARGS[@]}" \
    --output "$EVAL_MID_DIR/reasoning.json"
  run "$PY" eval_mc.py --checkpoint "$S3A_CKPT" \
    --bos off \
    --tasks "$EVAL_TASKS_MC" --limit "$EVAL_LIMIT" \
    "${EVAL_MC_LOOP_ARGS[@]}" \
    --out-json "$EVAL_MID_DIR/mc.json"
fi

# ----------------------------- Stage 3b: Distilled Reasoning -----------------------------
# Starts from the 3a checkpoint with a FRESH out-dir: optimizer + LR schedule reset.
if [[ "$SKIP_3B" == "0" ]]; then
  if [[ "$RESUME" == "1" && "$DRY_RUN" != "1" && -f "$SFT_B_DIR/ckpt_final.pt" ]]; then
    echo "[stage3b] --resume: found $SFT_B_DIR/ckpt_final.pt; skipping completed stage."
  else
    echo "=== stage 3b: distilled reasoning (from $S3A_CKPT) ==="
    s3b_ckpt_args=()
    s3b_resume_args=()
    s3b_cache_args=()
    if [[ "$RESUME" == "1" && "$DRY_RUN" != "1" ]] && _has_resume_ckpt "$SFT_B_DIR"; then
      s3b_resume_args=(--resume auto)
    else
      s3b_ckpt_args=(--ckpt "$S3A_CKPT")
      [[ "$RESUME" == "1" ]] && s3b_resume_args=(--resume auto)
    fi
    if grep -q -- '--eval-cache-dir' train_sft.py && [[ -n "$EVAL_CACHE_DIR" ]]; then
      if [[ "$DRY_RUN" == "1" || ( -d "$EVAL_CACHE_DIR" && -n "$(ls -A "$EVAL_CACHE_DIR" 2>/dev/null)" ) ]]; then
        s3b_cache_args=(--eval-cache-dir "$EVAL_CACHE_DIR")
      fi
    fi
    run "$PY" train_sft.py \
      --preset stage3b \
      --variant "$VARIANT" \
      "${s3b_ckpt_args[@]}" \
      --sft-data "$DATA_DIR/stage3b.jsonl" \
      --out-dir "$SFT_B_DIR" \
      --seq-len "$SEQ_LEN" \
      --batch-size "$BATCH_SIZE" \
      --grad-accum "$GRAD_ACCUM" \
      --max-tokens "$S3B_MAX_TOKENS" \
      --lr "$S3B_LR" \
      --min-loops "$S3B_MIN_LOOPS" \
      --max-loops "$S3B_MAX_LOOPS" \
      --loop-schedule "$S3B_LOOP_SCHEDULE" \
      --save-every "$SFT_SAVE_EVERY" \
      --keep-last-ckpts "$SFT_KEEP_LAST_CKPTS" \
      "${s3b_cache_args[@]}" \
      --stage-tag stage3b \
      "${s3b_resume_args[@]}" \
      $SFT_EXTRA_ARGS
  fi
fi

# ----------------------------- Final eval after 3b -----------------------------
if [[ "$EVAL_BETWEEN" == "1" && "$SKIP_3B" == "0" ]]; then
  echo "=== eval after stage 3b -> $EVAL_FINAL_DIR ==="
  mkdir -p "$EVAL_FINAL_DIR"
  run "$PY" eval_reasoning.py --checkpoint "$SFT_B_DIR/ckpt_final.pt" \
    --tasks "$EVAL_TASKS_REASONING" --limit "$EVAL_LIMIT" \
    "${EVAL_REASONING_LOOP_ARGS[@]}" \
    --output "$EVAL_FINAL_DIR/reasoning.json"
  run "$PY" eval_mc.py --checkpoint "$SFT_B_DIR/ckpt_final.pt" \
    --bos off \
    --tasks "$EVAL_TASKS_MC" --limit "$EVAL_LIMIT" \
    "${EVAL_MC_LOOP_ARGS[@]}" \
    --out-json "$EVAL_FINAL_DIR/mc.json"
fi

# ----------------------------- Stage 3c: on-policy RFT (optional) -----------------------------
# Off by default so existing two-stage flows are unchanged. Generates on-policy
# rollouts from the Stage 3b checkpoint, applies the two-stage filter (trajectory
# hygiene + outcome verification), optionally mixes Stage 3a replay, then continues
# SFT from the 3b ckpt with a FRESH out-dir (fresh optimizer + LR schedule), low LR,
# and a short token budget.
if [[ "$ENABLE_RFT" == "1" ]]; then
  SFT_C_DIR="$WORK_ROOT/stage3c_rft"
  EVAL_3C_DIR="$WORK_ROOT/eval_after_3c"
  S3B_CKPT="$SFT_B_DIR/ckpt_final.pt"
  RFT_OUT_DIR="${RFT_OUT_DIR:-$DATA_DIR}"
  if [[ "$SKIP_3B" == "1" ]]; then
    echo "=== stage 3b skipped; expecting existing ckpt at $S3B_CKPT for stage 3c ==="
  fi

  RFT_GEN_ARGS=()
  [[ -n "$RFT_NUM_LOOPS" ]] && RFT_GEN_ARGS+=(--num-loops "$RFT_NUM_LOOPS")
  [[ -n "$RFT_PROMPTS" ]] && RFT_GEN_ARGS+=(--prompts "$RFT_PROMPTS")
  [[ -n "$RFT_SYNTHETIC" && "$RFT_SYNTHETIC" != "0" ]] && RFT_GEN_ARGS+=(--synthetic "$RFT_SYNTHETIC")
  [[ -n "$RFT_EXTRA_ARGS" ]] && RFT_GEN_ARGS+=($RFT_EXTRA_ARGS)
  RFT_GEN_ARGS+=(--max-prompts "$RFT_MAX_PROMPTS" --max-kept-rows "$RFT_MAX_KEPT_ROWS")

  if [[ "$RESUME" == "1" && "$DRY_RUN" != "1" && -f "$SFT_C_DIR/ckpt_final.pt" ]]; then
    echo "[stage3c] --resume: found $SFT_C_DIR/ckpt_final.pt; skipping completed stage."
  else
    if [[ "$RESUME" == "1" && "$DRY_RUN" != "1" && -s "$RFT_OUT_DIR/stage3c_rft.jsonl" ]]; then
      echo "[stage3c] --resume: found existing $RFT_OUT_DIR/stage3c_rft.jsonl; skipping rollout generation."
    else
      echo "=== stage 3c: on-policy rft rollout generation (from $S3B_CKPT) ==="
      mkdir -p "$RFT_OUT_DIR"
      run "$PY" scripts/generate_rft_rollouts.py \
        --ckpt "$S3B_CKPT" \
        --variant "$VARIANT" \
        --dtype "$RFT_DTYPE" \
        --batch-size "$RFT_BATCH_SIZE" \
        --num-samples "$RFT_NUM_SAMPLES" \
        --temperature "$RFT_TEMPERATURE" \
        --top-p "$RFT_TOP_P" \
        --max-new-tokens "$RFT_MAX_NEW_TOKENS" \
        --max-per-prompt "$RFT_MAX_PER_PROMPT" \
        --replay-3a-frac "$RFT_REPLAY_3A_FRAC" \
        --from-stage3b "$DATA_DIR" \
        --out-dir "$RFT_OUT_DIR" \
        "${RFT_GEN_ARGS[@]}"
    fi

    echo "=== stage 3c: rft sft (lr=$S3C_LR, max-tokens=$S3C_MAX_TOKENS, from $S3B_CKPT) ==="
    # P1 guard: never invoke train_sft.py on a missing/empty stage3c_rft.jsonl
    # (kept_rows == 0). skipped under --dry-run, where no files exist yet.
    if [[ "$DRY_RUN" != "1" && ! -s "$RFT_OUT_DIR/stage3c_rft.jsonl" ]]; then
      echo "error: $RFT_OUT_DIR/stage3c_rft.jsonl is missing or empty (kept_rows == 0); refusing to run stage 3c sft on empty data" >&2
      exit 3
    fi
    s3c_ckpt_args=()
    s3c_resume_args=()
    if [[ "$RESUME" == "1" && "$DRY_RUN" != "1" ]] && _has_resume_ckpt "$SFT_C_DIR"; then
      s3c_resume_args=(--resume auto)
    else
      s3c_ckpt_args=(--ckpt "$S3B_CKPT")
      [[ "$RESUME" == "1" ]] && s3c_resume_args=(--resume auto)
    fi
    run "$PY" train_sft.py \
      --variant "$VARIANT" \
      "${s3c_ckpt_args[@]}" \
      --sft-data "$RFT_OUT_DIR/stage3c_rft.jsonl" \
      --out-dir "$SFT_C_DIR" \
      --seq-len "$SEQ_LEN" \
      --batch-size "$BATCH_SIZE" \
      --grad-accum "$GRAD_ACCUM" \
      --max-tokens "$S3C_MAX_TOKENS" \
      --lr "$S3C_LR" \
      --lr-schedule "$S3C_LR_SCHEDULE" \
      --min-loops "$S3C_MIN_LOOPS" \
      --max-loops "$S3C_MAX_LOOPS" \
      --loop-schedule "$S3C_LOOP_SCHEDULE" \
      --save-every "$SFT_SAVE_EVERY" \
      --keep-last-ckpts "$SFT_KEEP_LAST_CKPTS" \
      --grad-checkpoint-mode "$S3C_GRAD_CKPT_MODE" \
      --deep-supervision "$S3C_DEEP_SUPERVISION" \
      --stage-tag stage3c \
      "${s3c_resume_args[@]}" \
      $SFT_EXTRA_ARGS
  fi

  if [[ "$EVAL_BETWEEN" == "1" ]]; then
    echo "=== eval after stage 3c -> $EVAL_3C_DIR ==="
    mkdir -p "$EVAL_3C_DIR"
    run "$PY" eval_reasoning.py --checkpoint "$SFT_C_DIR/ckpt_final.pt" \
      --tasks "$EVAL_TASKS_REASONING" --limit "$EVAL_LIMIT" \
      "${EVAL_REASONING_LOOP_ARGS[@]}" \
      --output "$EVAL_3C_DIR/reasoning.json"
    run "$PY" eval_mc.py --checkpoint "$SFT_C_DIR/ckpt_final.pt" \
      --bos off \
      --tasks "$EVAL_TASKS_MC" --limit "$EVAL_LIMIT" \
      "${EVAL_MC_LOOP_ARGS[@]}" \
      --out-json "$EVAL_3C_DIR/mc.json"
  fi
fi

# ----------------------------- Eval-gated WiSE-FT merge (optional) -----------------------------
# Off by default. Builds ONE WiSE-FT candidate (Stage 3a ckpt as base, final stage
# ckpt as ft), guarded by the engram exclusive-fact retention gate, then evals the
# candidate against the unmerged baseline (reasoning + MC). PROMOTE only when both
# evals match within WISE_FT_EVAL_TOL; every failure path (retention-gate rejection,
# eval command failure, eval regression, missing eval json) falls back to the
# unmerged checkpoint. Eval dirs are wiped before use so stale JSON from a prior
# run can never promote a failed candidate, eval command exit codes are checked
# explicitly, and ckpt_best.pt is published atomically (.tmp + mv).
# Result is published at $WORK_ROOT/ckpt_best.pt either way.
if [[ "$ENABLE_WISE_FT" == "1" ]]; then
  MERGE_DIR="$WORK_ROOT/wise_ft"
  FINAL_STAGE_CKPT="$SFT_B_DIR/ckpt_final.pt"
  if [[ "$ENABLE_RFT" == "1" ]]; then
    FINAL_STAGE_CKPT="$WORK_ROOT/stage3c_rft/ckpt_final.pt"
  fi
  WISE_BASE_CKPT="$S3A_CKPT"
  if [[ -n "$WISE_FT_BASE_CKPT" ]]; then
    WISE_BASE_CKPT="$WISE_FT_BASE_CKPT"
  elif [[ -n "$STAGE2_CKPT" ]]; then
    WISE_BASE_CKPT="$STAGE2_CKPT"
  fi
  CAND_EVAL_DIR="$MERGE_DIR/eval_candidate"
  BASE_EVAL_DIR="$MERGE_DIR/eval_baseline"
  MERGE_ARGS=(
    --base-ckpt "$WISE_BASE_CKPT"
    --ft-ckpt "$FINAL_STAGE_CKPT"
    --alpha "$WISE_FT_ALPHA"
    --min-engram-retention "$WISE_FT_MIN_ENGRAM_RETENTION"
    --out "$MERGE_DIR/ckpt_wise.pt"
  )
  [[ -n "$WISE_FT_ENGRAM_ALPHA" ]] && MERGE_ARGS+=(--engram-alpha "$WISE_FT_ENGRAM_ALPHA")
  [[ -n "$WISE_FT_KEEP_ENGRAM_FROM" ]] && MERGE_ARGS+=(--keep-engram-from "$WISE_FT_KEEP_ENGRAM_FROM")
  # Eval-gate args: headline tolerance plus the optional r=4->r=8 monotonicity
  # tolerance (P1-4; empty WISE_FT_EVAL_LOOP_TOL = same as WISE_FT_EVAL_TOL).
  GATE_ARGS=(--eval-tol "$WISE_FT_EVAL_TOL")
  [[ -n "$WISE_FT_EVAL_LOOP_TOL" ]] && GATE_ARGS+=(--eval-loop-tol "$WISE_FT_EVAL_LOOP_TOL")

  # Reuse the baseline evals the pipeline already produced for FINAL_STAGE_CKPT
  # (avoids running them twice when EVAL_BETWEEN=1).
  BASELINE_REUSE_DIR=""
  if [[ "$EVAL_BETWEEN" == "1" ]]; then
    if [[ "$ENABLE_RFT" == "1" && -f "$WORK_ROOT/eval_after_3c/reasoning.json" && -f "$WORK_ROOT/eval_after_3c/mc.json" ]]; then
      BASELINE_REUSE_DIR="$WORK_ROOT/eval_after_3c"
    elif [[ "$ENABLE_RFT" != "1" && -f "$EVAL_FINAL_DIR/reasoning.json" && -f "$EVAL_FINAL_DIR/mc.json" ]]; then
      BASELINE_REUSE_DIR="$EVAL_FINAL_DIR"
    fi
  fi

  # Atomic publish helper: cp to .tmp then mv (never a half-written ckpt_best.pt).
  publish_best() {
    run cp "$1" "$WORK_ROOT/ckpt_best.pt.tmp" && run mv "$WORK_ROOT/ckpt_best.pt.tmp" "$WORK_ROOT/ckpt_best.pt"
  }

  if [[ "$DRY_RUN" == "1" ]]; then
    # Print the full plan without requiring artifacts to exist on fresh dirs.
    echo "=== wise-ft plan (dry-run): base=$WISE_BASE_CKPT ft=$FINAL_STAGE_CKPT alpha=$WISE_FT_ALPHA min-engram-retention=$WISE_FT_MIN_ENGRAM_RETENTION ==="
    mkdir -p "$MERGE_DIR"
    run "$PY" scripts/merge_wise_ft.py "${MERGE_ARGS[@]}"
    run "$PY" eval_reasoning.py --checkpoint "$MERGE_DIR/ckpt_wise.pt" \
      --tasks "$EVAL_TASKS_REASONING" --limit "$EVAL_LIMIT" \
      "${EVAL_REASONING_LOOP_ARGS[@]}" \
      --output "$CAND_EVAL_DIR/reasoning.json"
    run "$PY" eval_mc.py --checkpoint "$MERGE_DIR/ckpt_wise.pt" \
      --bos off \
      --tasks "$EVAL_TASKS_MC" --limit "$EVAL_LIMIT" \
      "${EVAL_MC_LOOP_ARGS[@]}" \
      --out-json "$CAND_EVAL_DIR/mc.json"
    if [[ -n "$BASELINE_REUSE_DIR" ]]; then
      echo "+ reuse baseline evals from $BASELINE_REUSE_DIR"
    else
      run "$PY" eval_reasoning.py --checkpoint "$FINAL_STAGE_CKPT" \
        --tasks "$EVAL_TASKS_REASONING" --limit "$EVAL_LIMIT" \
        "${EVAL_REASONING_LOOP_ARGS[@]}" \
        --output "$BASE_EVAL_DIR/reasoning.json"
      run "$PY" eval_mc.py --checkpoint "$FINAL_STAGE_CKPT" \
        --bos off \
        --tasks "$EVAL_TASKS_MC" --limit "$EVAL_LIMIT" \
        "${EVAL_MC_LOOP_ARGS[@]}" \
        --out-json "$BASE_EVAL_DIR/mc.json"
    fi
    run "$PY" scripts/merge_wise_ft.py --eval-gate \
      --candidate-eval-json "$CAND_EVAL_DIR/reasoning.json" \
      --baseline-eval-json "${BASELINE_REUSE_DIR:-$BASE_EVAL_DIR}/reasoning.json" \
      "${GATE_ARGS[@]}"
    run "$PY" scripts/merge_wise_ft.py --eval-gate \
      --candidate-eval-json "$CAND_EVAL_DIR/mc.json" \
      --baseline-eval-json "${BASELINE_REUSE_DIR:-$BASE_EVAL_DIR}/mc.json" \
      "${GATE_ARGS[@]}"
    echo "[wise-ft] dry-run: would promote $MERGE_DIR/ckpt_wise.pt -> $WORK_ROOT/ckpt_best.pt only if the retention gate and both eval gates pass; otherwise fall back to $FINAL_STAGE_CKPT"
  elif [[ ! -f "$WISE_BASE_CKPT" || ! -f "$FINAL_STAGE_CKPT" ]]; then
    echo "[wise-ft] SKIP: base ($WISE_BASE_CKPT) or final stage ckpt ($FINAL_STAGE_CKPT) missing; no merge attempted"
    if [[ -f "$FINAL_STAGE_CKPT" ]]; then
      publish_best "$FINAL_STAGE_CKPT"
    fi
  else
    mkdir -p "$MERGE_DIR"
    echo "=== wise-ft candidate: base=$WISE_BASE_CKPT ft=$FINAL_STAGE_CKPT alpha=$WISE_FT_ALPHA min-engram-retention=$WISE_FT_MIN_ENGRAM_RETENTION ==="
    merge_rc=0
    if run "$PY" scripts/merge_wise_ft.py "${MERGE_ARGS[@]}"; then
      merge_rc=0
    else
      merge_rc=$?
    fi
    if [[ "$merge_rc" == "0" ]]; then
      # Wipe eval dirs so stale JSON from a prior run can never promote a failed
      # candidate; every eval command's exit code is checked explicitly.
      rm -rf "$CAND_EVAL_DIR" "$BASE_EVAL_DIR"
      mkdir -p "$CAND_EVAL_DIR" "$BASE_EVAL_DIR"
      gate_ok=1
      if ! run "$PY" eval_reasoning.py --checkpoint "$MERGE_DIR/ckpt_wise.pt" \
        --tasks "$EVAL_TASKS_REASONING" --limit "$EVAL_LIMIT" \
        "${EVAL_REASONING_LOOP_ARGS[@]}" \
        --output "$CAND_EVAL_DIR/reasoning.json"; then
        echo "[wise-ft] REJECT: candidate reasoning eval command failed"
        gate_ok=0
      fi
      if ! run "$PY" eval_mc.py --checkpoint "$MERGE_DIR/ckpt_wise.pt" \
        --bos off \
        --tasks "$EVAL_TASKS_MC" --limit "$EVAL_LIMIT" \
        "${EVAL_MC_LOOP_ARGS[@]}" \
        --out-json "$CAND_EVAL_DIR/mc.json"; then
        echo "[wise-ft] REJECT: candidate mc eval command failed"
        gate_ok=0
      fi
      if [[ -n "$BASELINE_REUSE_DIR" ]]; then
        echo "[wise-ft] reusing baseline evals from $BASELINE_REUSE_DIR"
        BASE_EVAL_DIR="$BASELINE_REUSE_DIR"
      else
        if ! run "$PY" eval_reasoning.py --checkpoint "$FINAL_STAGE_CKPT" \
          --tasks "$EVAL_TASKS_REASONING" --limit "$EVAL_LIMIT" \
          "${EVAL_REASONING_LOOP_ARGS[@]}" \
          --output "$BASE_EVAL_DIR/reasoning.json"; then
          echo "[wise-ft] REJECT: baseline reasoning eval command failed"
          gate_ok=0
        fi
        if ! run "$PY" eval_mc.py --checkpoint "$FINAL_STAGE_CKPT" \
          --bos off \
          --tasks "$EVAL_TASKS_MC" --limit "$EVAL_LIMIT" \
          "${EVAL_MC_LOOP_ARGS[@]}" \
          --out-json "$BASE_EVAL_DIR/mc.json"; then
          echo "[wise-ft] REJECT: baseline mc eval command failed"
          gate_ok=0
        fi
      fi
      if [[ "$gate_ok" == "1" ]]; then
        for eval_kind in reasoning mc; do
          if [[ -f "$CAND_EVAL_DIR/$eval_kind.json" && -f "$BASE_EVAL_DIR/$eval_kind.json" ]]; then
            gate_rc=0
            if run "$PY" scripts/merge_wise_ft.py --eval-gate \
              --candidate-eval-json "$CAND_EVAL_DIR/$eval_kind.json" \
              --baseline-eval-json "$BASE_EVAL_DIR/$eval_kind.json" \
              "${GATE_ARGS[@]}"; then
              gate_rc=0
            else
              gate_rc=$?
            fi
            if [[ "$gate_rc" == "4" || "$gate_rc" == "3" ]]; then
              gate_ok=0
            elif [[ "$gate_rc" == "2" ]]; then
              echo "[wise-ft] ERROR: eval-gate config/shape error (rc=2); aborting." >&2
              exit 2
            elif [[ "$gate_rc" != "0" ]]; then
              echo "[wise-ft] ERROR: eval-gate failed unexpectedly (rc=$gate_rc); aborting." >&2
              exit "$gate_rc"
            fi
          else
            echo "[wise-ft] REJECT: missing $eval_kind eval json; falling back to unmerged checkpoint"
            gate_ok=0
          fi
        done
      fi
      if [[ "$gate_ok" == "1" ]]; then
        echo "[wise-ft] PROMOTE: candidate passed retention + eval gates -> $WORK_ROOT/ckpt_best.pt"
        publish_best "$MERGE_DIR/ckpt_wise.pt"
      else
        echo "[wise-ft] FALLBACK: eval gate failed; keeping unmerged checkpoint -> $WORK_ROOT/ckpt_best.pt"
        publish_best "$FINAL_STAGE_CKPT"
      fi
    elif [[ "$merge_rc" == "3" ]]; then
      echo "[wise-ft] FALLBACK: merge rejected by the engram retention gate (rc=3); keeping unmerged checkpoint -> $WORK_ROOT/ckpt_best.pt"
      publish_best "$FINAL_STAGE_CKPT"
    elif [[ "$merge_rc" == "4" ]]; then
      echo "[wise-ft] FALLBACK: merge rejected by eval gate (rc=4); keeping unmerged checkpoint -> $WORK_ROOT/ckpt_best.pt"
      publish_best "$FINAL_STAGE_CKPT"
    elif [[ "$merge_rc" == "2" ]]; then
      echo "[wise-ft] ERROR: merge config/shape/validation error (rc=2); aborting." >&2
      exit 2
    else
      echo "[wise-ft] ERROR: merge failed unexpectedly (rc=$merge_rc); aborting." >&2
      exit "$merge_rc"
    fi
  fi
fi

echo "=== stage 3 pipeline done. artifacts in $WORK_ROOT ==="
