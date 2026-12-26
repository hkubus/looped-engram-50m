#!/usr/bin/env bash
# Resumable 50M v4 mini-tournament + Tier-0 eval runner.
#
# Pipeline:
#   Step 0: Tier-0 evals on an existing 50M checkpoint (LoopCD hidden_ortho vs logits vs none;
#           DRY+Min-P+XTC vs repetition_penalty=1.1).
#   Step 1: 5-step smoke test (--max-steps 5) for looped_engram_50m_v4 before full arms.
#   Step 2: 150M tok/arm tournament (seq_len=1024, seed=42):
#             - M0: looped_engram_50m_v15 + Muon + --engram-sparse-adamw
#             - M1: looped_engram_50m_v4  + Muon + --engram-lazy-lion --engram-lr-mult 1.0
#             - M4: looped_engram_50m_v4  + MuonGS + PE6 + SAMuon(gamma=2.5) + Lazy Lion + --strict-opt-resume
#             - Optional (RUN_ABLATIONS=1):
#                 M2: looped_engram_50m_v4 with --no-quad-rbf-head (use_quad_rbf_head=False)
#                 M3: looped_engram_50m_v4 with --engram-version 2 (engram_version=2)
#   Step 3: Per-arm Tier-0 eval: val_loss at R in {2,4,8} + phi + BPB + Brier + Rank_eff + 4-task MC.
#
# Usage:
#   TIER0_CKPT=runs/existing_50m/ckpt_final.pt DATA_DIR=data/shards EVAL_DIR=data/eval_bundle \
#     ./scripts/run_v4_tournament.sh
#   RUN_ABLATIONS=1 M4_MUON_LR=1.5e-3 SAMUON_GAMMA=1.5 ./scripts/run_v4_tournament.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

PYTHON="${PYTHON:-python3}"
RUN_ROOT="${RUN_ROOT:-$REPO_ROOT/runs/v4_tournament}"
DATA_DIR="${DATA_DIR:-$REPO_ROOT/data/shards}"
EVAL_DIR="${EVAL_DIR:-$REPO_ROOT/data/eval_bundle}"
TIER0_CKPT="${TIER0_CKPT:-}"

# Tournament hyperparameters (env-overridable)
SEED="${SEED:-42}"
SEQ_LEN="${SEQ_LEN:-1024}"
TOKENS_PER_ARM="${TOKENS_PER_ARM:-150000000}"
BATCH_SIZE="${BATCH_SIZE:-16}"
GRAD_ACCUM="${GRAD_ACCUM:-4}"
DTYPE="${DTYPE:-bf16}"
CE_BACKEND="${CE_BACKEND:-triton}"
COMPILE_MODE="${COMPILE_MODE:-default}"
NO_COMPILE="${NO_COMPILE:-0}"
SYNTHETIC="${SYNTHETIC:-0}"

# Optimizer knobs (easy override for M4 if first 50 steps spike)
LR="${LR:-6e-4}"
MUON_LR="${MUON_LR:-2e-3}"
M4_MUON_LR="${M4_MUON_LR:-$MUON_LR}"
SAMUON_GAMMA="${SAMUON_GAMMA:-2.5}"
LION_ENGRAM_LR_MULT="${LION_ENGRAM_LR_MULT:-1.0}"

# LoopCD Tier-0 eval knobs
LOOPCD_EARLY_LOOP="${LOOPCD_EARLY_LOOP:-2}"
LOOPCD_ALPHA="${LOOPCD_ALPHA:-0.5}"
LOOPCD_BETA="${LOOPCD_BETA:-0.1}"

# Stage toggles
SKIP_TIER0="${SKIP_TIER0:-0}"
SKIP_SMOKE="${SKIP_SMOKE:-0}"
SKIP_TRAIN="${SKIP_TRAIN:-0}"
SKIP_EVAL="${SKIP_EVAL:-0}"
RUN_ABLATIONS="${RUN_ABLATIONS:-0}"
RUN_REASONING_EVAL="${RUN_REASONING_EVAL:-0}"

# Eval knobs
MC_TASKS="${MC_TASKS:-hellaswag,piqa,arc_easy,winogrande}"
MC_LIMIT="${MC_LIMIT:-0}"
VAL_BATCHES="${VAL_BATCHES:-16}"
VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-8}"
EVAL_LOOPS="${EVAL_LOOPS:-2,4,8}"
REASONING_LIMIT="${REASONING_LIMIT:-100}"

usage() {
  cat <<EOF
Usage: ./scripts/run_v4_tournament.sh [options]
  --run-root DIR         Output root (default: $RUN_ROOT)
  --data-dir DIR         Local uint32 .bin shard dir/manifest (default: $DATA_DIR)
  --eval-dir DIR         Local MC JSONL eval bundle dir (default: $EVAL_DIR)
  --tier0-ckpt PATH      Existing 50M checkpoint for Step 0 Tier-0 evals
  --tokens N             Tokens per tournament arm (default: $TOKENS_PER_ARM)
  --seq-len N            Sequence length (default: $SEQ_LEN)
  --seed N               Random seed (default: $SEED)
  --muon-lr F            Base Muon LR (default: $MUON_LR)
  --m4-muon-lr F         M4 MuonGS/SAMuon LR override (default: $M4_MUON_LR)
  --samuon-gamma F       M4 SAMuon bulk spectral boost gamma (default: $SAMUON_GAMMA)
  --run-ablations        Also run M2 (use_quad_rbf_head=False) and M3 (engram_version=2)
  --run-reasoning-eval   Also run eval_reasoning.py in Step 0 Tier-0 evals
  --synthetic            Use synthetic data (smoke/debug only)
  --skip-tier0           Skip Step 0 Tier-0 evals
  --skip-smoke           Skip Step 1 5-step v4 smoke test
  --skip-train           Skip Step 2 tournament training
  --skip-eval            Skip Step 3 per-arm evals
  -h, --help             Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --run-root) RUN_ROOT="$2"; shift 2 ;;
    --data-dir) DATA_DIR="$2"; shift 2 ;;
    --eval-dir) EVAL_DIR="$2"; shift 2 ;;
    --tier0-ckpt) TIER0_CKPT="$2"; shift 2 ;;
    --tokens) TOKENS_PER_ARM="$2"; shift 2 ;;
    --seq-len) SEQ_LEN="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --muon-lr) MUON_LR="$2"; shift 2 ;;
    --m4-muon-lr) M4_MUON_LR="$2"; shift 2 ;;
    --samuon-gamma) SAMUON_GAMMA="$2"; shift 2 ;;
    --run-ablations) RUN_ABLATIONS=1; shift ;;
    --run-reasoning-eval) RUN_REASONING_EVAL=1; shift ;;
    --synthetic) SYNTHETIC=1; shift ;;
    --skip-tier0) SKIP_TIER0=1; shift ;;
    --skip-smoke) SKIP_SMOKE=1; shift ;;
    --skip-train) SKIP_TRAIN=1; shift ;;
    --skip-eval) SKIP_EVAL=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "[error] unknown arg: $1" >&2; usage; exit 2 ;;
  esac
done

mkdir -p "$RUN_ROOT"

log() {
  echo "[v4-tournament] $(date '+%Y-%m-%d %H:%M:%S') $*"
}

build_data_args() {
  DATA_ARGS=()
  if [[ "$SYNTHETIC" == "1" ]]; then
    DATA_ARGS+=(--synthetic)
  elif [[ -n "$DATA_DIR" && ( -d "$DATA_DIR" || -f "$DATA_DIR" ) ]]; then
    DATA_ARGS+=(--data-path "$DATA_DIR")
  fi
}

build_eval_bundle_args() {
  BUNDLE_ARGS=()
  if [[ -n "$EVAL_DIR" && -d "$EVAL_DIR" ]]; then
    BUNDLE_ARGS+=(--bundle-dir "$EVAL_DIR")
  fi
  if [[ "$MC_LIMIT" != "0" ]]; then
    BUNDLE_ARGS+=(--limit "$MC_LIMIT")
  fi
}

build_val_data_args() {
  VAL_DATA_ARGS=()
  if [[ "$SYNTHETIC" != "1" && -n "$DATA_DIR" && ( -d "$DATA_DIR" || -f "$DATA_DIR" ) ]]; then
    VAL_DATA_ARGS+=(--val-data "$DATA_DIR" --val-batches "$VAL_BATCHES" --val-seq-len "$SEQ_LEN" --val-batch-size "$VAL_BATCH_SIZE")
  fi
}

build_common_train_args() {
  COMMON_TRAIN_ARGS=(
    --seed "$SEED"
    --seq-len "$SEQ_LEN"
    --batch-size "$BATCH_SIZE"
    --grad-accum "$GRAD_ACCUM"
    --dtype "$DTYPE"
    --ce-backend "$CE_BACKEND"
    --compile-mode "$COMPILE_MODE"
    --lr "$LR"
    --lr-schedule wsd
    --wsd-decay-shape linear
    --min-lr-ratio 0.0
    --eval-every 200
    --save-every 500
    --log-every 10
  )
  if [[ "$NO_COMPILE" == "1" ]]; then
    COMMON_TRAIN_ARGS+=(--no-compile)
  fi
}

build_data_args
build_eval_bundle_args
build_val_data_args
build_common_train_args

# ---------------------------------------------------------------------------
# Step 0: Tier-0 evals on an existing 50M checkpoint
# ---------------------------------------------------------------------------
if [[ "$SKIP_TIER0" == "0" ]]; then
  if [[ -z "$TIER0_CKPT" || ! -f "$TIER0_CKPT" ]]; then
    log "Step 0 skipped: set TIER0_CKPT=/path/to/existing_50m.pt (or --tier0-ckpt) to run Tier-0 baseline evals."
  else
    TIER0_DIR="$RUN_ROOT/step0_tier0"
    mkdir -p "$TIER0_DIR"
    log "Step 0: Tier-0 evals on $TIER0_CKPT -> $TIER0_DIR"

    for mode in none logits hidden_ortho; do
      out_json="$TIER0_DIR/mc_loopcd_${mode}.json"
      if [[ -f "$out_json" ]]; then
        log "  [resume] skipping existing $out_json"
        continue
      fi
      extra_cd=()
      if [[ "$mode" != "none" ]]; then
        extra_cd+=(--loopcd-early-loop "$LOOPCD_EARLY_LOOP" --loopcd-alpha "$LOOPCD_ALPHA")
        if [[ "$mode" == "logits" ]]; then
          extra_cd+=(--loopcd-beta "$LOOPCD_BETA")
        fi
      fi
      log "  [eval_mc] loopcd_mode=$mode"
      "$PYTHON" eval_mc.py \
        --checkpoint "$TIER0_CKPT" \
        --tasks "$MC_TASKS" \
        --dtype "$DTYPE" \
        --loopcd-mode "$mode" \
        "${extra_cd[@]}" \
        --tier0-metrics \
        --loop-scaling-loops "$EVAL_LOOPS" \
        "${BUNDLE_ARGS[@]}" \
        "${VAL_DATA_ARGS[@]}" \
        --out-json "$out_json"
    done

    # Chat smoke: DRY+Min-P+XTC vs repetition_penalty=1.1
    smoke_rep="$TIER0_DIR/chat_smoke_rep11.json"
    if [[ ! -f "$smoke_rep" ]]; then
      log "  [eval_chat_smoke] baseline repetition_penalty=1.1"
      "$PYTHON" eval_chat_smoke.py \
        --checkpoint "$TIER0_CKPT" \
        --dtype "$DTYPE" \
        --temperature 0.7 \
        --repetition-penalty 1.1 \
        --dry-multiplier 0.0 \
        --min-p 0.0 \
        --xtc-probability 0.0 \
        --out "$TIER0_DIR/chat_smoke_rep11.md" \
        --out-json "$smoke_rep"
    else
      log "  [resume] skipping existing $smoke_rep"
    fi

    smoke_tier0="$TIER0_DIR/chat_smoke_dry_minp_xtc.json"
    if [[ ! -f "$smoke_tier0" ]]; then
      log "  [eval_chat_smoke] Tier-0 DRY + Min-P + XTC + hidden_ortho + ThinkLoopBreaker"
      "$PYTHON" eval_chat_smoke.py \
        --checkpoint "$TIER0_CKPT" \
        --dtype "$DTYPE" \
        --temperature 0.7 \
        --repetition-penalty 1.0 \
        --dry-multiplier 0.8 \
        --min-p 0.05 \
        --xtc-probability 0.5 \
        --loopcd-mode hidden_ortho \
        --loopcd-early-loop "$LOOPCD_EARLY_LOOP" \
        --loopcd-alpha "$LOOPCD_ALPHA" \
        --think-loop-breaker \
        --out "$TIER0_DIR/chat_smoke_dry_minp_xtc.md" \
        --out-json "$smoke_tier0"
    else
      log "  [resume] skipping existing $smoke_tier0"
    fi

    if [[ "$RUN_REASONING_EVAL" == "1" ]]; then
      for mode in none logits hidden_ortho; do
        r_json="$TIER0_DIR/reasoning_loopcd_${mode}.json"
        if [[ -f "$r_json" ]]; then
          log "  [resume] skipping existing $r_json"
          continue
        fi
        extra_cd=()
        if [[ "$mode" != "none" ]]; then
          extra_cd+=(--loopcd-early-loop "$LOOPCD_EARLY_LOOP" --loopcd-alpha "$LOOPCD_ALPHA")
          if [[ "$mode" == "logits" ]]; then
            extra_cd+=(--loopcd-beta "$LOOPCD_BETA")
          fi
        fi
        log "  [eval_reasoning] loopcd_mode=$mode"
        "$PYTHON" eval_reasoning.py \
          --checkpoint "$TIER0_CKPT" \
          --dtype "$DTYPE" \
          --limit "$REASONING_LIMIT" \
          --loopcd-mode "$mode" \
          "${extra_cd[@]}" \
          --think-loop-breaker \
          --output "$r_json"
      done
    fi
  fi
fi

# ---------------------------------------------------------------------------
# Step 1: 5-step smoke test for looped_engram_50m_v4
# ---------------------------------------------------------------------------
if [[ "$SKIP_SMOKE" == "0" ]]; then
  SMOKE_DIR="$RUN_ROOT/step1_smoke_v4"
  SMOKE_DONE="$SMOKE_DIR/ckpt_final.pt"
  if [[ -f "$SMOKE_DONE" ]]; then
    log "Step 1 [resume]: smoke test already passed ($SMOKE_DONE)"
  else
    log "Step 1: 5-step smoke test for looped_engram_50m_v4 -> $SMOKE_DIR"
    "$PYTHON" train.py \
      --variant looped_engram_50m_v4 \
      --out-dir "$SMOKE_DIR" \
      --max-steps 5 \
      --optimizer muon \
      --muon-lr "$M4_MUON_LR" \
      --muon-gs \
      --muon-pe6 \
      --samuon-gamma "$SAMUON_GAMMA" \
      --engram-lazy-lion \
      --engram-lr-mult "$LION_ENGRAM_LR_MULT" \
      --strict-opt-resume \
      --no-compile \
      --seed "$SEED" \
      --seq-len "$SEQ_LEN" \
      --batch-size 2 \
      --grad-accum 1 \
      --val-batches 2 \
      --log-every 1 \
      --eval-every 5 \
      --save-every 5 \
      --dtype "$DTYPE" \
      --ce-backend "$CE_BACKEND" \
      "${DATA_ARGS[@]}"
    log "Step 1: 5-step v4 smoke test PASSED."
  fi
fi

# ---------------------------------------------------------------------------
# Step 2: Full 150M tok/arm mini-tournament
# ---------------------------------------------------------------------------
ARMS=(M0 M1 M4)
if [[ "$RUN_ABLATIONS" == "1" ]]; then
  ARMS+=(M2 M3)
fi

run_arm() {
  local arm="$1"
  local arm_dir="$RUN_ROOT/$arm"
  local ckpt_final="$arm_dir/ckpt_final.pt"

  if [[ -f "$ckpt_final" ]]; then
    log "Step 2 [resume]: $arm already completed ($ckpt_final)"
    return 0
  fi

  local arm_args=()
  case "$arm" in
    M0)
      arm_args=(
        --variant looped_engram_50m_v15
        --optimizer muon
        --muon-lr "$MUON_LR"
        --engram-sparse-adamw
      )
      ;;
    M1)
      # Lower engram LR mult (1.0) for Lazy Lion sign updates.
      arm_args=(
        --variant looped_engram_50m_v4
        --optimizer muon
        --muon-lr "$MUON_LR"
        --engram-lazy-lion
        --engram-lr-mult "$LION_ENGRAM_LR_MULT"
      )
      ;;
    M4)
      # Override M4_MUON_LR / SAMUON_GAMMA via env if first 50 steps spike.
      arm_args=(
        --variant looped_engram_50m_v4
        --optimizer muon
        --muon-lr "$M4_MUON_LR"
        --muon-gs
        --muon-pe6
        --samuon-gamma "$SAMUON_GAMMA"
        --engram-lazy-lion
        --engram-lr-mult "$LION_ENGRAM_LR_MULT"
        --strict-opt-resume
      )
      ;;
    M2)
      # Ablation: v4 without Quad-RBF output head (use_quad_rbf_head=False).
      arm_args=(
        --variant looped_engram_50m_v4
        --no-quad-rbf-head
        --optimizer muon
        --muon-lr "$MUON_LR"
        --engram-lazy-lion
        --engram-lr-mult "$LION_ENGRAM_LR_MULT"
      )
      ;;
    M3)
      # Ablation: v4 with Engram v2 instead of Engram v4 (engram_version=2).
      arm_args=(
        --variant looped_engram_50m_v4
        --engram-version 2
        --optimizer muon
        --muon-lr "$MUON_LR"
        --engram-lazy-lion
        --engram-lr-mult "$LION_ENGRAM_LR_MULT"
      )
      ;;
    *)
      echo "[error] unknown arm: $arm" >&2
      exit 2
      ;;
  esac

  log "Step 2: training $arm (${TOKENS_PER_ARM} tok, seq_len=${SEQ_LEN}, seed=${SEED}) -> $arm_dir"
  "$PYTHON" train.py \
    --out-dir "$arm_dir" \
    --max-tokens "$TOKENS_PER_ARM" \
    --resume auto \
    "${COMMON_TRAIN_ARGS[@]}" \
    "${arm_args[@]}" \
    "${DATA_ARGS[@]}"
}

if [[ "$SKIP_TRAIN" == "0" ]]; then
  for arm in "${ARMS[@]}"; do
    run_arm "$arm"
  done
fi

# ---------------------------------------------------------------------------
# Step 3: Per-arm Tier-0 eval (val_loss at R in {2,4,8} + phi + BPB + Brier + Rank_eff + 4-task MC)
# ---------------------------------------------------------------------------
if [[ "$SKIP_EVAL" == "0" ]]; then
  for arm in "${ARMS[@]}"; do
    arm_dir="$RUN_ROOT/$arm"
    ckpt_final="$arm_dir/ckpt_final.pt"
    eval_json="$arm_dir/eval_tier0.json"

    if [[ ! -f "$ckpt_final" ]]; then
      log "Step 3: skipping $arm (missing $ckpt_final)"
      continue
    fi
    if [[ -f "$eval_json" ]]; then
      log "Step 3 [resume]: skipping existing $eval_json"
      continue
    fi

    log "Step 3: evaluating $arm -> $eval_json"
    "$PYTHON" eval_mc.py \
      --checkpoint "$ckpt_final" \
      --tasks "$MC_TASKS" \
      --dtype "$DTYPE" \
      --tier0-metrics \
      --loop-scaling-loops "$EVAL_LOOPS" \
      "${BUNDLE_ARGS[@]}" \
      "${VAL_DATA_ARGS[@]}" \
      --out-json "$eval_json"
  done

  # Print concise comparison table across evaluated arms
  "$PYTHON" - "$RUN_ROOT" "${ARMS[@]}" <<'PY'
import json
import sys
from pathlib import Path

run_root = Path(sys.argv[1])
arms = sys.argv[2:]
rows = []
for arm in arms:
    p = run_root / arm / "eval_tier0.json"
    if not p.is_file():
        continue
    d = json.loads(p.read_text(encoding="utf-8"))
    ls = d.get("loop_scaling") or {}
    vl = ls.get("val_loss_by_loop") or {}
    rows.append((
        arm,
        d.get("variant", "?"),
        vl.get("2"),
        vl.get("4"),
        vl.get("8"),
        ls.get("phi"),
        d.get("val_bpb", d.get("bpb")),
        d.get("mean_brier"),
        d.get("effective_rank"),
        d.get("mean_acc"),
        d.get("mean_acc_norm"),
    ))

if rows:
    print("\n=== v4 Mini-Tournament Summary ===")
    print(f"{'Arm':4s} | {'Variant':22s} | {'L(R=2)':7s} | {'L(R=4)':7s} | {'L(R=8)':7s} | {'phi':6s} | {'BPB':6s} | {'Brier':6s} | {'Rank':6s} | {'MC_acc':7s} | {'MC_norm':7s}")
    print("-" * 115)
    fmt = lambda v, w=7, p=4: f"{v:{w}.{p}f}" if isinstance(v, (int, float)) else f"{'-':>{w}s}"
    for r in rows:
        print(
            f"{r[0]:4s} | {r[1]:22s} | {fmt(r[2])} | {fmt(r[3])} | {fmt(r[4])} | "
            f"{fmt(r[5], 6, 3)} | {fmt(r[6], 6, 3)} | {fmt(r[7], 6, 4)} | {fmt(r[8], 6, 4)} | "
            f"{fmt(r[9]*100 if isinstance(r[9], (int, float)) else None, 6, 2)}% | "
            f"{fmt(r[10]*100 if isinstance(r[10], (int, float)) else None, 6, 2)}%"
        )
PY
fi

log "Done. Outputs under $RUN_ROOT"
