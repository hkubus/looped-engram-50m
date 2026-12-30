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
GATE_MC_TASKS="${GATE_MC_TASKS:-hellaswag,piqa,arc_easy,arc_challenge,winogrande,sciq}"
GATE_MC_MIN_ACC="${GATE_MC_MIN_ACC:-0.30}"
GATE_REASONING_TASKS="${GATE_REASONING_TASKS:-svamp,gsm8k,bbh_bool,bbh_nav,bbh_track3}"
GATE_REASONING_MIN_ACC="${GATE_REASONING_MIN_ACC:-0.10}"
GATE_REASONING_MIN_EXTRACT="${GATE_REASONING_MIN_EXTRACT:-0.60}"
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

# ---- Stage 4 GRPO (train_grpo.py) ----
GRPO_MAX_STEPS="${GRPO_MAX_STEPS:-200}"
GRPO_LR="${GRPO_LR:-5e-6}"
GRPO_WARMUP_FRAC="${GRPO_WARMUP_FRAC:-0.05}"
GRPO_MAX_NEW_TOKENS="${GRPO_MAX_NEW_TOKENS:-256}"
GRPO_MAX_THINK_TOKENS="${GRPO_MAX_THINK_TOKENS:-256}"
GRPO_KL_COEF="${GRPO_KL_COEF:-0.10}"
GRPO_THINK_MODE="${GRPO_THINK_MODE:-none}"
GRPO_PROMPTS_PER_STEP="${GRPO_PROMPTS_PER_STEP:-8}"
GRPO_GROUP_SIZE="${GRPO_GROUP_SIZE:-8}"
GRPO_PROMPT_JSONL="${GRPO_PROMPT_JSONL:-}"     # verifiable RL prompts (default: stage3b.jsonl)
GRPO_CHAT_ANCHOR_JSONL="${GRPO_CHAT_ANCHOR_JSONL:-}"  # default: stage3a.jsonl
GRPO_CHAT_ANCHOR_WEIGHT="${GRPO_CHAT_ANCHOR_WEIGHT:-0.25}"
GRPO_REF_CKPT="${GRPO_REF_CKPT:-}"             # default: Stage 3a ckpt (KL anchor)
GRPO_RATIO_MODE="${GRPO_RATIO_MODE:-cispo}"    # safe upper-only CISPO default; do NOT
                                               # pass --cispo-clip-low 0.0 (lower-floor guard)

# ---- final eval + WiSE-FT sweep ----
WISE_FT_ALPHAS="${WISE_FT_ALPHAS:-0.2,0.3,0.5}"
WISE_FT_ENGRAM_ALPHA="${WISE_FT_ENGRAM_ALPHA:-}"        # empty = keep engram from ft
WISE_FT_ENGRAM_PLE_ALPHA="${WISE_FT_ENGRAM_PLE_ALPHA:-}" # optional PLE-gate decoupling
WISE_FT_MIN_ENGRAM_RETENTION="${WISE_FT_MIN_ENGRAM_RETENTION:-0.80}"
WISE_FT_EVAL_TOL="${WISE_FT_EVAL_TOL:-0.0}"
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
    --dry-run) DRY_RUN=1; shift;;
    *) echo "unknown arg: $1" >&2; exit 2;;
  esac
done

run() {
  echo "+ $*"
  if [[ "$DRY_RUN" == "1" ]]; then return 0; fi
  "$@"
}

if [[ -z "$DATA_DIR" ]]; then
  echo "error: --data-dir (or DATA_DIR) is required" >&2
  exit 2
fi
mkdir -p "$WORK_ROOT"

S3A_DIR="$WORK_ROOT/sft_3a"
S3B_DIR="$WORK_ROOT/sft_3b"
GKD_DIR="$WORK_ROOT/gkd"
GRPO_DIR="$WORK_ROOT/grpo"
EVAL_DIR="$WORK_ROOT/eval"
WISE_DIR="$WORK_ROOT/wise_ft"
mkdir -p "$EVAL_DIR" "$WISE_DIR"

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
  if [[ -z "$STAGE2_CKPT" ]]; then
    echo "error: --stage2-ckpt (or STAGE2_CKPT) is required unless --skip-3a" >&2
    exit 2
  fi
  run "$PY" train_sft.py \
    --variant "$VARIANT" \
    --ckpt "$STAGE2_CKPT" \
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
    "${SFT_PAD_ARGS[@]}" \
    $SFT_EXTRA_ARGS
}

# ----------------------------- Stage 3b SFT -----------------------------
train_3b() {
  [[ "$SKIP_3B" == "1" ]] && return 0
  run "$PY" train_sft.py \
    --variant "$VARIANT" \
    --ckpt "$S3A_DIR/ckpt_final.pt" \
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
    "${SFT_PAD_ARGS[@]}" \
    $SFT_EXTRA_ARGS
}

# ----------------------------- pre-RL hard gate -----------------------------
# Fails the pipeline (set -e) when the Stage 3b checkpoint is degenerate:
# chat-slop/format-leak gate + MC acc + reasoning extract/acc thresholds.
hard_gate() {
  local ckpt="$S3B_DIR/ckpt_final.pt"
  if [[ "$GATE_CHAT_SMOKE" == "1" ]]; then
    # --gate exits 1 on empty/slop/repetition-loop/format-leak; set -e aborts.
    run "$PY" eval_chat_smoke.py --checkpoint "$ckpt" --gate \
      --out "$EVAL_DIR/gate_chat_smoke.md" --out-json "$EVAL_DIR/gate_chat_smoke.json"
  fi
  run "$PY" eval_mc.py --checkpoint "$ckpt" --variant "$VARIANT" \
    --tasks "$GATE_MC_TASKS" --limit "$GATE_LIMIT" \
    --loop-ensemble "$EVAL_NUM_LOOPS" \
    --out-json "$EVAL_DIR/gate_mc.json"
  run "$PY" eval_reasoning.py --checkpoint "$ckpt" \
    --tasks "$GATE_REASONING_TASKS" --limit "$GATE_LIMIT" \
    --num-loops "$EVAL_NUM_LOOPS" \
    --output "$EVAL_DIR/gate_reasoning.json"
  # Threshold check on the eval JSONs (MC acc + reasoning extract/acc).
  run "$PY" - "$EVAL_DIR/gate_mc.json" "$EVAL_DIR/gate_reasoning.json" \
    "$GATE_MC_MIN_ACC" "$GATE_REASONING_MIN_ACC" "$GATE_REASONING_MIN_EXTRACT" <<'PYEOF'
import json, sys
mc_path, reas_path, mc_min, reas_min_acc, reas_min_extract = (
    sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]))
def load(p):
    with open(p) as f:
        return json.load(f)
mc = load(mc_path)
reas = load(reas_path)
# eval_mc summary: mean acc over MC tasks under "summary"/"results"; be tolerant.
mc_acc = mc.get("mean_acc", mc.get("macro_acc"))
if mc_acc is None:
    res = mc.get("results", [])
    mc_acc = (sum(r.get("acc", 0.0) for r in res) / len(res)) if res else 0.0
if mc_acc < mc_min:
    sys.exit(f"hard-gate FAIL: MC acc {mc_acc:.4f} < {mc_min}")
# eval_reasoning summary: per-task results with acc + extract_rate.
res = reas.get("results", reas.get("task_results", []))
if isinstance(res, dict):
    res = list(res.values())
if res:
    mean_acc = sum(r.get("acc", 0.0) for r in res) / len(res)
    mean_extract = sum(r.get("extract_rate", 0.0) for r in res) / len(res)
else:
    mean_acc = reas.get("mean_acc", 0.0)
    mean_extract = reas.get("mean_extract_rate", 1.0)
if mean_acc < reas_min_acc:
    sys.exit(f"hard-gate FAIL: reasoning acc {mean_acc:.4f} < {reas_min_acc}")
if mean_extract < reas_min_extract:
    sys.exit(f"hard-gate FAIL: reasoning extract {mean_extract:.4f} < {reas_min_extract}")
print(f"hard-gate PASS: mc_acc={mc_acc:.4f} reas_acc={mean_acc:.4f} extract={mean_extract:.4f}")
PYEOF
}

# ----------------------------- optional on-policy GKD -----------------------------
# Runs only when ENABLE_GKD=1 AND a teacher (vllm url or logits dir) is configured;
# otherwise it is skipped cleanly (no partial/half-configured KD run).
optional_gkd() {
  [[ "$ENABLE_GKD" == "1" ]] || return 0
  if [[ -z "$GKD_TEACHER_VLLM_URL" && -z "$GKD_TEACHER_LOGITS_DIR" ]]; then
    echo "[gkd] ENABLE_GKD=1 but no teacher configured (GKD_TEACHER_VLLM_URL /"
    echo "[gkd] GKD_TEACHER_LOGITS_DIR); skipping on-policy GKD cleanly."
    return 0
  fi
  local kd_args=(--student-ckpt "$S3B_DIR/ckpt_final.pt" --variant "$VARIANT"
    --out-dir "$GKD_DIR" --on-policy-gkd --kl-mode "$GKD_KL_MODE"
    --gkd-max-new-tokens "$GKD_MAX_NEW_TOKENS"
    --max-tokens "$GKD_MAX_TOKENS" --lr "$GKD_LR" --dtype "$DTYPE")
  [[ -n "$GKD_TEACHER_VLLM_URL" ]] && kd_args+=(--teacher-vllm-url "$GKD_TEACHER_VLLM_URL")
  [[ -n "$GKD_TEACHER_LOGITS_DIR" ]] && kd_args+=(--teacher-logits-dir "$GKD_TEACHER_LOGITS_DIR")
  [[ -n "$GKD_PROMPTS" ]] && kd_args+=(--gkd-prompts "$GKD_PROMPTS")
  run "$PY" train_kd.py "${kd_args[@]}"
}

# ----------------------------- Stage 4 GRPO -----------------------------
train_grpo() {
  local start_ckpt="$S3B_DIR/ckpt_final.pt"
  [[ -f "$GKD_DIR/ckpt_final.pt" ]] && start_ckpt="$GKD_DIR/ckpt_final.pt"
  local ref_ckpt="$GRPO_REF_CKPT"
  [[ -z "$ref_ckpt" ]] && ref_ckpt="$S3A_DIR/ckpt_final.pt"   # KL anchor: Stage 3a
  local prompt_jsonl="$GRPO_PROMPT_JSONL"
  [[ -z "$prompt_jsonl" ]] && prompt_jsonl="$DATA_DIR/stage3b.jsonl"
  local anchor_jsonl="$GRPO_CHAT_ANCHOR_JSONL"
  [[ -z "$anchor_jsonl" ]] && anchor_jsonl="$DATA_DIR/stage3a.jsonl"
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
    --max-new-tokens "$GRPO_MAX_NEW_TOKENS" \
    --max-think-tokens "$GRPO_MAX_THINK_TOKENS" \
    --think-mode "$GRPO_THINK_MODE" \
    --kl-coef "$GRPO_KL_COEF" \
    --ref-ckpt "$ref_ckpt" \
    --chat-anchor-jsonl "$anchor_jsonl" \
    --chat-anchor-weight "$GRPO_CHAT_ANCHOR_WEIGHT" \
    --prompts-per-step "$GRPO_PROMPTS_PER_STEP" \
    --group-size "$GRPO_GROUP_SIZE" \
    --ratio-mode "$GRPO_RATIO_MODE" \
    --dtype "$DTYPE" \
    $GRPO_EXTRA_ARGS
}

# ----------------------------- final eval + WiSE-FT sweep -----------------------------
final_eval_and_wise() {
  local final_ckpt="$GRPO_DIR/ckpt_final.pt"
  # Final eval of the GRPO checkpoint (reasoning + MC).
  run "$PY" eval_reasoning.py --checkpoint "$final_ckpt" \
    --tasks "$FINAL_EVAL_TASKS_REASONING" --limit "$FINAL_EVAL_LIMIT" \
    --num-loops "$EVAL_NUM_LOOPS" \
    --output "$EVAL_DIR/final_reasoning.json"
  run "$PY" eval_mc.py --checkpoint "$final_ckpt" --variant "$VARIANT" \
    --tasks "$FINAL_EVAL_TASKS_MC" --limit "$FINAL_EVAL_LIMIT" \
    --loop-ensemble "$EVAL_NUM_LOOPS" \
    --out-json "$EVAL_DIR/final_mc.json"
  # WiSE-FT sweep between the Stage 3a checkpoint (base) and the GRPO checkpoint (ft),
  # eval-gated; the best candidate that matches the baseline within tolerance is kept.
  local base_ckpt="$S3A_DIR/ckpt_final.pt"
  local old_ifs="$IFS"
  IFS=',' read -ra wise_alphas <<< "$WISE_FT_ALPHAS"
  IFS="$old_ifs"
  for alpha in "${wise_alphas[@]}"; do
    local tag="a${alpha}"
    local out_ckpt="$WISE_DIR/ckpt_${tag}.pt"
    local merge_args=(--base-ckpt "$base_ckpt" --ft-ckpt "$final_ckpt"
      --alpha "$alpha" --out "$out_ckpt"
      --min-engram-retention "$WISE_FT_MIN_ENGRAM_RETENTION")
    if [[ -n "$WISE_FT_ENGRAM_ALPHA" ]]; then
      merge_args+=(--engram-alpha "$WISE_FT_ENGRAM_ALPHA")
    else
      merge_args+=(--keep-engram-from ft)
    fi
    [[ -n "$WISE_FT_ENGRAM_PLE_ALPHA" ]] && merge_args+=(--engram-ple-alpha "$WISE_FT_ENGRAM_PLE_ALPHA")
    run "$PY" scripts/merge_wise_ft.py "${merge_args[@]}"
    # Eval the candidate, then eval-gate against the unmerged GRPO baseline.
    run "$PY" eval_mc.py --checkpoint "$out_ckpt" --variant "$VARIANT" \
      --tasks "$FINAL_EVAL_TASKS_MC" --limit "$FINAL_EVAL_LIMIT" \
      --out-json "$EVAL_DIR/wise_${tag}_mc.json"
    run "$PY" scripts/merge_wise_ft.py --eval-gate \
      --candidate-eval-json "$EVAL_DIR/wise_${tag}_mc.json" \
      --baseline-eval-json "$EVAL_DIR/final_mc.json" \
      --eval-tol "$WISE_FT_EVAL_TOL"
  done
}

# ----------------------------- main flow -----------------------------
prep_data
train_3a
train_3b
hard_gate
optional_gkd
train_grpo
final_eval_and_wise

echo "[stage34_v3] done. artifacts under $WORK_ROOT"
