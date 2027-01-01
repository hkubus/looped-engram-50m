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
S3C_EPOCHS="${S3C_EPOCHS:-2.0}"
S3C_MAX_TOKENS="${S3C_MAX_TOKENS:-}"
S3C_MAX_STEPS="${S3C_MAX_STEPS:-}"
S3C_LR="${S3C_LR:-2e-6}"
S3C_LR_SCHEDULE="${S3C_LR_SCHEDULE:-wsd}"
S3C_MIN_LOOPS="${S3C_MIN_LOOPS:-4}"
S3C_MAX_LOOPS="${S3C_MAX_LOOPS:-8}"
S3C_LOOP_SCHEDULE="${S3C_LOOP_SCHEDULE:-high_weighted}"
S3C_GRAD_CKPT_MODE="${S3C_GRAD_CKPT_MODE:-loop}"
S3C_DEEP_SUPERVISION="${S3C_DEEP_SUPERVISION:-stochastic}"
ALLOW_DECONTAM_OFF="${ALLOW_DECONTAM_OFF:-0}"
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
RFT_THINK_MODE="${RFT_THINK_MODE:-none}"
RFT_SEED="${RFT_SEED:-42}"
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

_dir_has_ckpt_artifacts() {
  local dir="$1"
  [[ -f "$dir/ckpt_final.pt" ]] || _has_resume_ckpt "$dir"
}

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

preflight() {
  if [[ -z "$DATA_DIR" ]]; then
    _preflight_fail "--data-dir (or DATA_DIR) is required; run scripts/prepare_stage3_sft.py first"
  fi
  local old_ifs="$IFS"
  local tok
  IFS=','
  for tok in $EVAL_NUM_LOOPS; do
    IFS="$old_ifs"
    [[ "$tok" =~ ^[0-9]+$ ]] || _preflight_fail "EVAL_NUM_LOOPS has non-integer entry: ${tok!r}"
    IFS=','
  done
  IFS="$old_ifs"

  local req_scripts=()
  [[ "$SKIP_3A" == "0" || "$SKIP_3B" == "0" || "$ENABLE_RFT" == "1" ]] && req_scripts+=(train_sft.py)
  [[ "$EVAL_BETWEEN" == "1" ]] && req_scripts+=(eval_mc.py eval_reasoning.py)
  [[ "$ENABLE_WISE_FT" == "1" ]] && req_scripts+=(scripts/merge_wise_ft.py)
  [[ "$ENABLE_RFT" == "1" ]] && req_scripts+=(scripts/generate_rft_rollouts.py)
  local rs
  for rs in "${req_scripts[@]}"; do
    [[ -f "$rs" ]] || _preflight_fail "required script missing: $rs"
  done

  if [[ "$SKIP_3A" == "0" ]]; then
    _require_nonempty_file "stage3a.jsonl" "$DATA_DIR/stage3a.jsonl"
    if [[ -z "$STAGE2_CKPT" ]]; then
      if ! { [[ "$RESUME" == "1" ]] && { [[ -f "$SFT_A_DIR/ckpt_final.pt" ]] || _has_resume_ckpt "$SFT_A_DIR"; }; }; then
        _preflight_fail "--stage2-ckpt (or STAGE2_CKPT) is required for Stage 3a (pass --skip-3a to start from an existing 3a ckpt)"
      fi
    else
      _require_file "STAGE2_CKPT" "$STAGE2_CKPT"
    fi
  else
    _require_file "--skip-3a checkpoint" "$SFT_A_DIR/ckpt_final.pt"
  fi
  if [[ "$SKIP_3B" == "0" ]]; then
    _require_nonempty_file "stage3b.jsonl" "$DATA_DIR/stage3b.jsonl"
  else
    _require_file "--skip-3b checkpoint" "$SFT_B_DIR/ckpt_final.pt"
  fi
  if [[ "$ENABLE_RFT" == "1" ]]; then
    if [[ "$ALLOW_DECONTAM_OFF" != "1" ]]; then
      if [[ -z "$EVAL_CACHE_DIR" || ! -d "$EVAL_CACHE_DIR" || -z "$(ls -A "$EVAL_CACHE_DIR" 2>/dev/null)" ]]; then
        _preflight_fail "EVAL_CACHE_DIR missing or empty for RFT decontamination (set ALLOW_DECONTAM_OFF=1 to waive): ${EVAL_CACHE_DIR:-<empty>}"
      fi
    fi
    if [[ -n "$RFT_PROMPTS" ]]; then
      local raw
      IFS=','
      for raw in $RFT_PROMPTS; do
        IFS="$old_ifs"
        [[ -z "$raw" ]] && continue
        _require_nonempty_file "RFT_PROMPTS entry" "$raw"
        IFS=','
      done
      IFS="$old_ifs"
    fi
    [[ -s "$DATA_DIR/stage3b.jsonl" ]] || _preflight_fail "stage3b.jsonl missing or empty for RFT generation"
  fi
}

preflight

mkdir -p "$WORK_ROOT"

# ----------------------------- Stage 3a: General Instruct -----------------------------
S3A_CKPT=""
s3a_prov_args=(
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
  cfg:save_every="$SFT_SAVE_EVERY"
  cfg:keep_last_ckpts="$SFT_KEEP_LAST_CKPTS"
  cfg:sft_extra_args="$SFT_EXTRA_ARGS"
)
[[ -n "$STAGE2_CKPT" ]] && s3a_prov_args+=(file:stage2_ckpt="$STAGE2_CKPT")
if [[ "$SKIP_3A" == "0" ]]; then
  s3a_skip_completed=0
  if [[ "$DRY_RUN" != "1" ]]; then
    if [[ -f "$SFT_A_DIR/ckpt_final.pt" || -n "$(_has_resume_ckpt "$SFT_A_DIR" && echo 1 || true)" ]]; then
      _require_provenance_match "stage3a" "$SFT_A_DIR/.stage_provenance.json" "${s3a_prov_args[@]}" || exit 2
      if [[ "$RESUME" == "1" && -f "$SFT_A_DIR/ckpt_final.pt" ]]; then
        echo "[stage3a] --resume: found $SFT_A_DIR/ckpt_final.pt with verified provenance; skipping completed stage."
        s3a_skip_completed=1
      elif [[ "$RESUME" != "1" ]]; then
        echo "error: [stage3a] existing checkpoint(s) in $SFT_A_DIR; use --resume or a fresh --work-root" >&2
        exit 2
      fi
    fi
  fi
  if [[ "$s3a_skip_completed" == "0" ]]; then
    echo "=== stage 3a: general instruct (variant=$VARIANT) ==="
    s3a_ckpt_args=()
    s3a_resume_args=()
    if [[ "$RESUME" == "1" && "$DRY_RUN" != "1" ]] && _has_resume_ckpt "$SFT_A_DIR"; then
      s3a_resume_args=(--resume auto)
    else
      s3a_ckpt_args=(--ckpt "$STAGE2_CKPT")
      [[ "$RESUME" == "1" ]] && s3a_resume_args=(--resume auto)
    fi
    if [[ "$DRY_RUN" != "1" ]]; then
      mkdir -p "$SFT_A_DIR"
      if [[ ! -f "$SFT_A_DIR/.stage_provenance.json" ]] || ! _dir_has_ckpt_artifacts "$SFT_A_DIR"; then
        _write_provenance_marker "$SFT_A_DIR/.stage_provenance.json" "${s3a_prov_args[@]}"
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
      --stage-tag stage3a \
      "${s3a_resume_args[@]}" \
      $SFT_EXTRA_ARGS
  fi
  S3A_CKPT="$SFT_A_DIR/ckpt_final.pt"
else
  S3A_CKPT="$SFT_A_DIR/ckpt_final.pt"
  if [[ -f "$SFT_A_DIR/.stage_provenance.json" ]]; then
    _require_provenance_match "stage3a" "$SFT_A_DIR/.stage_provenance.json" "${s3a_prov_args[@]}" || exit 2
  fi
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
s3b_prov_args=(
  file:stage3a_ckpt="$S3A_CKPT"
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
  cfg:save_every="$SFT_SAVE_EVERY"
  cfg:keep_last_ckpts="$SFT_KEEP_LAST_CKPTS"
  cfg:sft_extra_args="$SFT_EXTRA_ARGS"
)
if [[ "$SKIP_3B" == "0" ]]; then
  s3b_skip_completed=0
  if [[ "$DRY_RUN" != "1" ]]; then
    if [[ -f "$SFT_B_DIR/ckpt_final.pt" || -n "$(_has_resume_ckpt "$SFT_B_DIR" && echo 1 || true)" ]]; then
      _require_provenance_match "stage3b" "$SFT_B_DIR/.stage_provenance.json" "${s3b_prov_args[@]}" || exit 2
      if [[ "$RESUME" == "1" && -f "$SFT_B_DIR/ckpt_final.pt" ]]; then
        echo "[stage3b] --resume: found $SFT_B_DIR/ckpt_final.pt with verified provenance; skipping completed stage."
        s3b_skip_completed=1
      elif [[ "$RESUME" != "1" ]]; then
        echo "error: [stage3b] existing checkpoint(s) in $SFT_B_DIR; use --resume or a fresh --work-root" >&2
        exit 2
      fi
    fi
  fi
  if [[ "$s3b_skip_completed" == "0" ]]; then
    echo "=== stage 3b: distilled reasoning (from $S3A_CKPT) ==="
    s3b_ckpt_args=()
    s3b_resume_args=()
    if [[ "$RESUME" == "1" && "$DRY_RUN" != "1" ]] && _has_resume_ckpt "$SFT_B_DIR"; then
      s3b_resume_args=(--resume auto)
    else
      s3b_ckpt_args=(--ckpt "$S3A_CKPT")
      [[ "$RESUME" == "1" ]] && s3b_resume_args=(--resume auto)
    fi
    if [[ "$DRY_RUN" != "1" ]]; then
      mkdir -p "$SFT_B_DIR"
      if [[ ! -f "$SFT_B_DIR/.stage_provenance.json" ]] || ! _dir_has_ckpt_artifacts "$SFT_B_DIR"; then
        _write_provenance_marker "$SFT_B_DIR/.stage_provenance.json" "${s3b_prov_args[@]}"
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
      --stage-tag stage3b \
      "${s3b_resume_args[@]}" \
      $SFT_EXTRA_ARGS
  fi
else
  if [[ -f "$SFT_B_DIR/.stage_provenance.json" ]]; then
    _require_provenance_match "stage3b" "$SFT_B_DIR/.stage_provenance.json" "${s3b_prov_args[@]}" || exit 2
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
# Off by default. Generation provenance is content/config checked and resume-safe;
# the SFT budget is derived from stage3c_rft_manifest.json (1-2 epochs) with the
# stage3b preset semantics.
_validate_rft_manifest() {
  local manifest="$1"
  local base_ckpt="$2"
  if [[ ! -f "$manifest" ]]; then
    echo "error: [rft] manifest missing: $manifest" >&2
    return 2
  fi
  "$PY" - "$manifest" "$base_ckpt" "$VARIANT" "$RFT_NUM_SAMPLES" \
    "$RFT_TEMPERATURE" "$RFT_TOP_P" "$RFT_MAX_NEW_TOKENS" "$RFT_MAX_PER_PROMPT" \
    "$RFT_THINK_MODE" "${RFT_SEED:-42}" "$RFT_REPLAY_3A_FRAC" "$RFT_NUM_LOOPS" <<'PYEOF'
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

if [[ "$ENABLE_RFT" == "1" ]]; then
  SFT_C_DIR="$WORK_ROOT/stage3c_rft"
  EVAL_3C_DIR="$WORK_ROOT/eval_after_3c"
  S3B_CKPT="$SFT_B_DIR/ckpt_final.pt"
  RFT_OUT_DIR="${RFT_OUT_DIR:-$DATA_DIR}"
  RFT_JSONL="$RFT_OUT_DIR/stage3c_rft.jsonl"
  RFT_MANIFEST="$RFT_OUT_DIR/stage3c_rft_manifest.json"
  RFT_GEN_MARKER="$RFT_OUT_DIR/.rft_provenance.json"
  if [[ "$SKIP_3B" == "1" ]]; then
    echo "=== stage 3b skipped; expecting existing ckpt at $S3B_CKPT for stage 3c ==="
  fi
  gen_prov_args=(
    file:base_ckpt="$S3B_CKPT"
    cfg:stage=rft_generation
    cfg:variant="$VARIANT"
    cfg:dtype="$RFT_DTYPE"
    cfg:batch_size="$RFT_BATCH_SIZE"
    cfg:num_samples="$RFT_NUM_SAMPLES"
    cfg:temperature="$RFT_TEMPERATURE"
    cfg:top_p="$RFT_TOP_P"
    cfg:max_new_tokens="$RFT_MAX_NEW_TOKENS"
    cfg:max_per_prompt="$RFT_MAX_PER_PROMPT"
    cfg:replay_3a_frac="$RFT_REPLAY_3A_FRAC"
    cfg:think_mode="$RFT_THINK_MODE"
    cfg:seed="${RFT_SEED:-42}"
    cfg:max_prompts="$RFT_MAX_PROMPTS"
    cfg:max_kept_rows="$RFT_MAX_KEPT_ROWS"
    cfg:num_loops="$RFT_NUM_LOOPS"
    cfg:prompts="$RFT_PROMPTS"
    cfg:synthetic="$RFT_SYNTHETIC"
    cfg:extra_args="$RFT_EXTRA_ARGS"
  )
  [[ -f "$DATA_DIR/stage3b.jsonl" ]] && gen_prov_args+=(file:stage3b_data="$DATA_DIR/stage3b.jsonl")
  [[ -f "$DATA_DIR/stage3a.jsonl" ]] && gen_prov_args+=(file:stage3a_data="$DATA_DIR/stage3a.jsonl")

  RFT_GEN_ARGS=()
  [[ -n "$RFT_NUM_LOOPS" ]] && RFT_GEN_ARGS+=(--num-loops "$RFT_NUM_LOOPS")
  [[ -n "$RFT_PROMPTS" ]] && RFT_GEN_ARGS+=(--prompts "$RFT_PROMPTS")
  [[ -n "$RFT_SYNTHETIC" && "$RFT_SYNTHETIC" != "0" ]] && RFT_GEN_ARGS+=(--synthetic "$RFT_SYNTHETIC")
  [[ -n "$RFT_EXTRA_ARGS" ]] && RFT_GEN_ARGS+=($RFT_EXTRA_ARGS)
  RFT_GEN_ARGS+=(--max-prompts "$RFT_MAX_PROMPTS" --max-kept-rows "$RFT_MAX_KEPT_ROWS")

  s3c_skip_all=0
  if [[ "$RESUME" == "1" && "$DRY_RUN" != "1" && -f "$SFT_C_DIR/ckpt_final.pt" ]]; then
    s3c_skip_all=1
  fi
  gen_needed=1
  if [[ "$s3c_skip_all" == "1" ]]; then
    gen_needed=0
  elif [[ "$RESUME" == "1" && "$DRY_RUN" != "1" && -s "$RFT_JSONL" ]]; then
    if ! _validate_rft_manifest "$RFT_MANIFEST" "$S3B_CKPT"; then
      echo "error: [rft] --resume found existing $RFT_JSONL but manifest validation failed" >&2
      exit 2
    fi
    if [[ -f "$RFT_GEN_MARKER" ]]; then
      _require_provenance_match "rft-generation" "$RFT_GEN_MARKER" "${gen_prov_args[@]}" || exit 2
    else
      echo "[rft] warning: existing rollout artifacts have no sidecar provenance marker; manifest validated." >&2
    fi
    echo "[stage3c] --resume: validated manifest and provenance; skipping rollout generation."
    gen_needed=0
  fi
  if [[ "$gen_needed" == "1" ]]; then
    if [[ "$DRY_RUN" != "1" && "$RESUME" != "1" ]]; then
      if [[ -f "$RFT_OUT_DIR/stage3c_rft_checkpoint.json" || -s "$RFT_OUT_DIR/stage3c_rft.rows.jsonl" || -s "$RFT_JSONL" ]]; then
        echo "error: [rft] existing rollout artifacts in $RFT_OUT_DIR; use --resume or a fresh RFT_OUT_DIR" >&2
        exit 2
      fi
    fi
    if [[ "$DRY_RUN" != "1" && "$RESUME" == "1" ]]; then
      if [[ -f "$RFT_OUT_DIR/stage3c_rft_checkpoint.json" || -s "$RFT_OUT_DIR/stage3c_rft.rows.jsonl" ]]; then
        _require_provenance_match "rft-generation" "$RFT_GEN_MARKER" "${gen_prov_args[@]}" || exit 2
      fi
    fi
    if [[ "$DRY_RUN" != "1" ]]; then
      mkdir -p "$RFT_OUT_DIR"
      if [[ ! -f "$RFT_GEN_MARKER" ]] || { [[ ! -f "$RFT_OUT_DIR/stage3c_rft_checkpoint.json" ]] && [[ ! -s "$RFT_OUT_DIR/stage3c_rft.rows.jsonl" ]] && [[ ! -s "$RFT_JSONL" ]]; }; then
        _write_provenance_marker "$RFT_GEN_MARKER" "${gen_prov_args[@]}"
      fi
    fi
    echo "=== stage 3c: on-policy rft rollout generation (from $S3B_CKPT) ==="
    rft_cache_args=()
    [[ -n "$EVAL_CACHE_DIR" ]] && rft_cache_args+=(--eval-cache-dir "$EVAL_CACHE_DIR")
    rft_resume_args=()
    [[ "$RESUME" == "1" ]] && rft_resume_args+=(--resume)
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
      --think-mode "$RFT_THINK_MODE" \
      --seed "$RFT_SEED" \
      --from-stage3b "$DATA_DIR" \
      --out-dir "$RFT_OUT_DIR" \
      "${rft_cache_args[@]}" \
      "${rft_resume_args[@]}" \
      "${RFT_GEN_ARGS[@]}"
  fi

  if [[ "$DRY_RUN" != "1" ]]; then
    if ! _validate_rft_manifest "$RFT_MANIFEST" "$S3B_CKPT"; then
      echo "error: [rft] $RFT_MANIFEST missing or inconsistent with current RFT config" >&2
      exit 2
    fi
  fi
  if [[ "$DRY_RUN" != "1" && ! -s "$RFT_JSONL" ]]; then
    echo "error: $RFT_JSONL is missing or empty (kept_rows == 0); refusing to run stage 3c sft on empty data" >&2
    exit 3
  fi
  _derive_s3c_budget "$RFT_MANIFEST" || exit 2
  s3c_prov_args=(
    file:base_ckpt="$S3B_CKPT"
    file:rft_jsonl="$RFT_JSONL"
    file:rft_manifest="$RFT_MANIFEST"
    cfg:stage=stage3c
    cfg:variant="$VARIANT"
    cfg:preset=stage3b
    cfg:max_tokens="$S3C_DERIVED_TOKENS"
    cfg:max_steps="$S3C_DERIVED_STEPS"
    cfg:lr="$S3C_LR"
    cfg:lr_schedule="$S3C_LR_SCHEDULE"
    cfg:grad_checkpoint_mode="$S3C_GRAD_CKPT_MODE"
    cfg:deep_supervision="$S3C_DEEP_SUPERVISION"
    cfg:min_loops="$S3C_MIN_LOOPS"
    cfg:max_loops="$S3C_MAX_LOOPS"
    cfg:loop_schedule="$S3C_LOOP_SCHEDULE"
    cfg:seq_len="$SEQ_LEN"
    cfg:batch_size="$BATCH_SIZE"
    cfg:grad_accum="$GRAD_ACCUM"
    cfg:save_every="$SFT_SAVE_EVERY"
    cfg:keep_last_ckpts="$SFT_KEEP_LAST_CKPTS"
    cfg:sft_extra_args="$SFT_EXTRA_ARGS"
  )
  if [[ "$s3c_skip_all" == "1" ]]; then
    _require_provenance_match "stage3c" "$SFT_C_DIR/.stage_provenance.json" "${s3c_prov_args[@]}" || exit 2
    echo "[stage3c] --resume: validated manifest and provenance; found $SFT_C_DIR/ckpt_final.pt; skipping completed stage."
  else
    if [[ "$DRY_RUN" != "1" ]]; then
      if [[ -f "$SFT_C_DIR/ckpt_final.pt" || -n "$(_has_resume_ckpt "$SFT_C_DIR" && echo 1 || true)" ]]; then
        _require_provenance_match "stage3c" "$SFT_C_DIR/.stage_provenance.json" "${s3c_prov_args[@]}" || exit 2
        if [[ "$RESUME" != "1" ]]; then
          echo "error: [stage3c] existing checkpoint(s) in $SFT_C_DIR; use --resume or a fresh --work-root" >&2
          exit 2
        fi
      fi
      mkdir -p "$SFT_C_DIR"
      if [[ ! -f "$SFT_C_DIR/.stage_provenance.json" ]] || ! _dir_has_ckpt_artifacts "$SFT_C_DIR"; then
        _write_provenance_marker "$SFT_C_DIR/.stage_provenance.json" "${s3c_prov_args[@]}"
      fi
    fi
    echo "=== stage 3c: rft sft (lr=$S3C_LR, max-tokens=$S3C_DERIVED_TOKENS, max-steps=$S3C_DERIVED_STEPS, from $S3B_CKPT) ==="
    s3c_ckpt_args=()
    s3c_resume_args=()
    if [[ "$RESUME" == "1" && "$DRY_RUN" != "1" ]] && _has_resume_ckpt "$SFT_C_DIR"; then
      s3c_resume_args=(--resume auto)
    else
      s3c_ckpt_args=(--ckpt "$S3B_CKPT")
      [[ "$RESUME" == "1" ]] && s3c_resume_args=(--resume auto)
    fi
    run "$PY" train_sft.py \
      --preset stage3b \
      --variant "$VARIANT" \
      "${s3c_ckpt_args[@]}" \
      --sft-data "$RFT_JSONL" \
      --out-dir "$SFT_C_DIR" \
      --seq-len "$SEQ_LEN" \
      --batch-size "$BATCH_SIZE" \
      --grad-accum "$GRAD_ACCUM" \
      --max-tokens "$S3C_DERIVED_TOKENS" \
      --max-steps "$S3C_DERIVED_STEPS" \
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
WISE_PROMOTED=0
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
        WISE_PROMOTED=1
      else
        echo "[wise-ft] FALLBACK: eval gate failed; keeping unmerged checkpoint -> $WORK_ROOT/ckpt_best.pt"
        publish_best "$FINAL_STAGE_CKPT"
        WISE_PROMOTED=0
      fi
    elif [[ "$merge_rc" == "3" ]]; then
      echo "[wise-ft] FALLBACK: merge rejected by the engram retention gate (rc=3); keeping unmerged checkpoint -> $WORK_ROOT/ckpt_best.pt"
      publish_best "$FINAL_STAGE_CKPT"
      WISE_PROMOTED=0
    elif [[ "$merge_rc" == "4" ]]; then
      echo "[wise-ft] FALLBACK: merge rejected by eval gate (rc=4); keeping unmerged checkpoint -> $WORK_ROOT/ckpt_best.pt"
      publish_best "$FINAL_STAGE_CKPT"
      WISE_PROMOTED=0
    elif [[ "$merge_rc" == "2" ]]; then
      echo "[wise-ft] ERROR: merge config/shape/validation error (rc=2); aborting." >&2
      exit 2
    else
      echo "[wise-ft] ERROR: merge failed unexpectedly (rc=$merge_rc); aborting." >&2
      exit "$merge_rc"
    fi
  fi
fi

# Current-run Stage 3 manifest consumed by scripts/run_v4_post_stage1_5090.sh.
if [[ "$DRY_RUN" != "1" ]]; then
  STAGE3B_FINAL_CKPT="$SFT_B_DIR/ckpt_final.pt"
  STAGE3C_FINAL_CKPT="$WORK_ROOT/stage3c_rft/ckpt_final.pt"
  STAGE3_FINAL_CKPT_MANIFEST="$STAGE3B_FINAL_CKPT"
  if [[ "$ENABLE_RFT" == "1" && -f "$STAGE3C_FINAL_CKPT" ]]; then
    STAGE3_FINAL_CKPT_MANIFEST="$STAGE3C_FINAL_CKPT"
  fi
  if [[ "$ENABLE_WISE_FT" == "1" && -f "$WORK_ROOT/ckpt_best.pt" ]]; then
    STAGE3_FINAL_CKPT_MANIFEST="$WORK_ROOT/ckpt_best.pt"
  fi
  "$PY" - "$WORK_ROOT/stage3_manifest.json" \
    "$WORK_ROOT" "$VARIANT" "$DATA_DIR" "$ENABLE_RFT" "$ENABLE_WISE_FT" \
    "$WISE_PROMOTED" "$STAGE3_FINAL_CKPT_MANIFEST" "$STAGE3B_FINAL_CKPT" \
    "$STAGE3C_FINAL_CKPT" "$WORK_ROOT/ckpt_best.pt" <<'PYEOF'
import json
import os
import sys
import time

(
    manifest_path, work_root, variant, data_dir, enable_rft, enable_wise,
    wise_promoted, final_ckpt, stage3b_ckpt, stage3c_ckpt, wise_ckpt_best,
) = sys.argv[1:12]
def _b(v):
    return str(v).strip().lower() in ("1", "true", "yes", "on")
out = {
    "version": 1,
    "updated_at": time.time(),
    "work_root": os.path.abspath(work_root),
    "work_root_realpath": os.path.realpath(work_root),
    "variant": str(variant),
    "data_dir": os.path.abspath(data_dir),
    "enable_rft": _b(enable_rft),
    "enable_wise_ft": _b(enable_wise),
    "wise_ft_promoted": _b(wise_promoted),
    "final_ckpt": os.path.abspath(final_ckpt),
    "stage3b_ckpt": os.path.abspath(stage3b_ckpt),
    "stage3c_ckpt": os.path.abspath(stage3c_ckpt),
    "wise_ckpt_best": os.path.abspath(wise_ckpt_best),
}
os.makedirs(os.path.dirname(manifest_path) or ".", exist_ok=True)
tmp = manifest_path + ".tmp"
with open(tmp, "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2, sort_keys=True)
os.replace(tmp, manifest_path)
PYEOF
fi

echo "=== stage 3 pipeline done. artifacts in $WORK_ROOT ==="
