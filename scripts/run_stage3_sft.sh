#!/usr/bin/env bash
# Stage 3 two-stage SFT runner: Stage 3a (General Instruct) -> eval -> Stage 3b (Distilled Reasoning) -> eval.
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
#     [--skip-3a] [--skip-3b] [--eval-between] [--dry-run]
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
# Eval between stages (and after 3b). Set EVAL_between=0 to skip.
EVAL_BETWEEN="${EVAL_BETWEEN:-1}"
EVAL_TASKS_REASONING="${EVAL_TASKS_REASONING:-svamp,gsm8k,bbh_bool,bbh_nav,bbh_track3}"
EVAL_TASKS_MC="${EVAL_TASKS_MC:-hellaswag,piqa,arc_easy,winogrande}"
EVAL_LIMIT="${EVAL_LIMIT:-200}"
# Extra args passed through to train_sft.py (e.g. "--no-compile --dtype fp32" for CPU smoke)
SFT_EXTRA_ARGS="${SFT_EXTRA_ARGS:-}"
# ----------------------------------------------------------------------------------

SKIP_3A=0
SKIP_3B=0
DRY_RUN=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --variant) VARIANT="$2"; shift 2;;
    --stage2-ckpt) STAGE2_CKPT="$2"; shift 2;;
    --data-dir) DATA_DIR="$2"; shift 2;;
    --work-root) WORK_ROOT="$2"; shift 2;;
    --skip-3a) SKIP_3A=1; shift;;
    --skip-3b) SKIP_3B=1; shift;;
    --no-eval-between) EVAL_BETWEEN=0; shift;;
    --dry-run) DRY_RUN=1; shift;;
    *) echo "unknown arg: $1" >&2; exit 2;;
  esac
done

PY="${PYTHON:-python3}"
SFT_A_DIR="$WORK_ROOT/stage3a"
SFT_B_DIR="$WORK_ROOT/stage3b"
EVAL_MID_DIR="$WORK_ROOT/eval_after_3a"
EVAL_FINAL_DIR="$WORK_ROOT/eval_after_3b"

run() {
  echo "+ $*"
  if [[ "$DRY_RUN" == "1" ]]; then return 0; fi
  "$@"
}

if [[ -z "$DATA_DIR" ]]; then
  echo "error: --data-dir (or DATA_DIR) is required; run scripts/prepare_stage3_sft.py first" >&2
  exit 2
fi
if [[ "$SKIP_3A" == "0" && -z "$STAGE2_CKPT" ]]; then
  echo "error: --stage2-ckpt (or STAGE2_CKPT) is required for Stage 3a (pass --skip-3a to start from an existing 3a ckpt)" >&2
  exit 2
fi

mkdir -p "$WORK_ROOT"

# ----------------------------- Stage 3a: General Instruct -----------------------------
S3A_CKPT=""
if [[ "$SKIP_3A" == "0" ]]; then
  echo "=== stage 3a: general instruct (variant=$VARIANT) ==="
  run "$PY" train_sft.py \
    --preset stage3a \
    --variant "$VARIANT" \
    --ckpt "$STAGE2_CKPT" \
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
    --stage-tag stage3a \
    $SFT_EXTRA_ARGS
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
    --output "$EVAL_MID_DIR/reasoning.json" || \
    echo "[warn] eval_reasoning after 3a failed (continuing)"
  run "$PY" eval_mc.py --checkpoint "$S3A_CKPT" \
    --tasks "$EVAL_TASKS_MC" --limit "$EVAL_LIMIT" \
    --out-json "$EVAL_MID_DIR/mc.json" || \
    echo "[warn] eval_mc after 3a failed (continuing)"
fi

# ----------------------------- Stage 3b: Distilled Reasoning -----------------------------
# Starts from the 3a checkpoint with a FRESH out-dir: optimizer + LR schedule reset.
if [[ "$SKIP_3B" == "0" ]]; then
  echo "=== stage 3b: distilled reasoning (from $S3A_CKPT) ==="
  run "$PY" train_sft.py \
    --preset stage3b \
    --variant "$VARIANT" \
    --ckpt "$S3A_CKPT" \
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
    --stage-tag stage3b \
    $SFT_EXTRA_ARGS
fi

# ----------------------------- Final eval after 3b -----------------------------
if [[ "$EVAL_BETWEEN" == "1" && "$SKIP_3B" == "0" ]]; then
  echo "=== eval after stage 3b -> $EVAL_FINAL_DIR ==="
  mkdir -p "$EVAL_FINAL_DIR"
  run "$PY" eval_reasoning.py --checkpoint "$SFT_B_DIR/ckpt_final.pt" \
    --tasks "$EVAL_TASKS_REASONING" --limit "$EVAL_LIMIT" \
    --output "$EVAL_FINAL_DIR/reasoning.json" || \
    echo "[warn] eval_reasoning after 3b failed"
  run "$PY" eval_mc.py --checkpoint "$SFT_B_DIR/ckpt_final.pt" \
    --tasks "$EVAL_TASKS_MC" --limit "$EVAL_LIMIT" \
    --out-json "$EVAL_FINAL_DIR/mc.json" || \
    echo "[warn] eval_mc after 3b failed"
fi

echo "=== stage 3 pipeline done. artifacts in $WORK_ROOT ==="
