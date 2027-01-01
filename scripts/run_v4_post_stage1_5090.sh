#!/usr/bin/env bash
# run_v4_post_stage1_5090.sh -- Post-Stage-1 pipeline runner for looped_engram_50m_v4
# on Vast.ai RTX 5090 (instance 68413112).
#
# Pipeline:
#   0. Preflight: STAGE1_DONE marker + ckpt_final.pt + CT131 backup verification
#   1. Stage 2 KD: 2.5B tokens Qwen4 NVFP4 offline logit KD in 2 disk-safe waves
#      (wave 1 -> checkpoint -> verify -> delete wave 1 shards -> wave 2 -> checkpoint)
#   2. Stage 3 SFT: two-stage (3a general instruct -> 3b distilled reasoning)
#   3. Stage 4 GRPO: DAPO/Dr.GRPO RL fine-tuning
#   4. Evals: eval_mc.py + eval_reasoning.py at R=4 and R=8 after each stage
#
# Usage:
#   bash scripts/run_v4_post_stage1_5090.sh [--dry-run] [--skip-stage2] [--skip-stage3] \
#       [--skip-stage4] [--skip-evals] [--stage2-only] [--probe]
#
# Environment variables (all optional, sensible defaults provided):
#   VAST_HOST          -- ssh target (default: root@ssh5.vast.ai:36464)
#   WORK_ROOT          -- base dir for runs (default: /workspace/le50m/runs/v4_post)
#   STAGE1_DIR         -- Stage 1 output dir (default: /workspace/le50m/runs/v4_stage1)
#   STAGE1_DONE_MARKER -- marker file (default: $STAGE1_DIR/STAGE1_DONE)
#   CT131_BACKUP_DIR   -- CT131 backup path for verification reminder
#   LOGITS_BASE_URL    -- base URL for logit shards (default: https://cp.hkub.us/le50m/logits_qwen4_nvfp4_s1)
#   LOGITS_DIR         -- local dir for logit shards (default: /workspace/le50m/data/logits_qwen4_nvfp4_s1)
#   HF_REPO            -- HuggingFace repo fallback (default: hkubus/kairo-dataset)
#   DISK_SAFETY_GB     -- min free GB before downloading a wave (default: 15)
#   WAVE_BYTE_BUDGET   -- max compressed bytes per wave (default: 40000000000 = 40 GB)
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

# ----------------------------- configuration -----------------------------
PYTHON="${PYTHON:-python3}"
VARIANT="${VARIANT:-looped_engram_50m_v4}"
WORK_ROOT="${WORK_ROOT:-/workspace/le50m/runs/v4_post}"
STAGE1_DIR="${STAGE1_DIR:-/workspace/le50m/runs/v4_stage1}"
STAGE1_DONE_MARKER="${STAGE1_DONE_MARKER:-$STAGE1_DIR/STAGE1_DONE}"
STAGE1_CKPT="${STAGE1_CKPT:-$STAGE1_DIR/phase1/ckpt_final.pt}"
CT131_BACKUP_DIR="${CT131_BACKUP_DIR:-/data/le50m/kairo50m_v4_stage1}"
STAGE1_SHARDS_DIR="${STAGE1_SHARDS_DIR:-/workspace/le50m/data/shards}"

LOGITS_BASE_URL="${LOGITS_BASE_URL:-https://cp.hkub.us/le50m/logits_qwen4_nvfp4_s1}"
LOGITS_DIR="${LOGITS_DIR:-/workspace/le50m/data/logits_qwen4_nvfp4_s1}"
HF_REPO="${HF_REPO:-hkubus/kairo-dataset}"
MANIFEST_URL="${MANIFEST_URL:-$LOGITS_BASE_URL/manifest.json}"

DISK_SAFETY_GB="${DISK_SAFETY_GB:-15}"
WAVE_BYTE_BUDGET="${WAVE_BYTE_BUDGET:-40000000000}"
NUM_WAVES="${NUM_WAVES:-2}"

# Stage 2 KD hyperparameters
KD_MAX_TOKENS="${KD_MAX_TOKENS:-2498764800}"
KD_SEQ_LEN="${KD_SEQ_LEN:-2048}"
KD_BATCH_SIZE="${KD_BATCH_SIZE:-4}"
KD_GRAD_ACCUM="${KD_GRAD_ACCUM:-8}"
KD_LR="${KD_LR:-1e-4}"
KD_MUON_LR="${KD_MUON_LR:-3e-4}"
# Stage 1 ended at muon=2e-4 / adamw=6e-5 / engram=6e-5; restarting Stage 2 KD at
# muon=1e-3 / adamw=3e-4 / engram=9e-4 (engram-lr-mult 3.0) shocked the converged
# weights. Restart near the Stage 1 terminal LRs instead (engram mult 1.0), and keep
# Stage 1's z-loss (1e-4) wired through the KD loss so logits stay in a bf16-safe range.
KD_ENGRAM_LR_MULT="${KD_ENGRAM_LR_MULT:-1.0}"
KD_Z_LOSS_WEIGHT="${KD_Z_LOSS_WEIGHT:-1e-4}"
KD_MIN_LOOPS="${KD_MIN_LOOPS:-4}"
KD_MAX_LOOPS="${KD_MAX_LOOPS:-8}"
KD_TEMPERATURE="${KD_TEMPERATURE:-1.0}"
KD_ALPHA="${KD_ALPHA:-0.7}"
KD_LR_SCHEDULE="${KD_LR_SCHEDULE:-wsd}"
KD_WARMUP_FRAC="${KD_WARMUP_FRAC:-0.03}"
KD_DECAY_FRAC="${KD_DECAY_FRAC:-0.20}"
KD_SAVE_EVERY="${KD_SAVE_EVERY:-500}"
KD_EVAL_EVERY="${KD_EVAL_EVERY:-0}"

# Stage 3 SFT
S3_DATA_DIR="${S3_DATA_DIR:-/workspace/le50m/data/stage3}"
S3A_MAX_TOKENS="${S3A_MAX_TOKENS:-22000000}"
S3B_MAX_TOKENS="${S3B_MAX_TOKENS:-20000000}"
S3A_LR="${S3A_LR:-5e-6}"
S3B_LR="${S3B_LR:-3e-6}"
S3A_LOOP_SCHEDULE="${S3A_LOOP_SCHEDULE:-uniform}"
S3B_LOOP_SCHEDULE="${S3B_LOOP_SCHEDULE:-uniform}"
S3_BATCH_SIZE="${S3_BATCH_SIZE:-4}"
S3_GRAD_ACCUM="${S3_GRAD_ACCUM:-32}"
S3_SEQ_LEN="${S3_SEQ_LEN:-2048}"
S3_EMBED_LR_MULT="${S3_EMBED_LR_MULT:-0.15}"
S3_ENGRAM_LR_MULT="${S3_ENGRAM_LR_MULT:-0.0}"
S3_ENGRAM_PLE_LR_MULT="${S3_ENGRAM_PLE_LR_MULT:-0.1}"
ENABLE_RFT="${ENABLE_RFT:-0}"
ENABLE_WISE_FT="${ENABLE_WISE_FT:-1}"
RESUME="${RESUME:-0}"
export S3A_MAX_TOKENS S3B_MAX_TOKENS S3A_LR S3B_LR
export S3A_LOOP_SCHEDULE S3B_LOOP_SCHEDULE
export BATCH_SIZE="$S3_BATCH_SIZE" GRAD_ACCUM="$S3_GRAD_ACCUM" SEQ_LEN="$S3_SEQ_LEN"
export S3A_EMBED_LR_MULT="$S3_EMBED_LR_MULT"
export S3A_ENGRAM_LR_MULT="$S3_ENGRAM_LR_MULT"
export S3A_ENGRAM_PLE_LR_MULT="$S3_ENGRAM_PLE_LR_MULT"
export S3B_EMBED_LR_MULT="$S3_EMBED_LR_MULT"
export S3B_ENGRAM_LR_MULT="$S3_ENGRAM_LR_MULT"
export S3B_ENGRAM_PLE_LR_MULT="$S3_ENGRAM_PLE_LR_MULT"
export ENABLE_RFT ENABLE_WISE_FT

# Stage 4 GRPO
GRPO_MAX_STEPS="${GRPO_MAX_STEPS:-200}"
GRPO_MAX_THINK_TOKENS="${GRPO_MAX_THINK_TOKENS:-256}"
GRPO_MAX_NEW_TOKENS="${GRPO_MAX_NEW_TOKENS:-256}"
GRPO_MAX_SEQ_LEN="${GRPO_MAX_SEQ_LEN:-2048}"
GRPO_LR="${GRPO_LR:-5e-6}"
GRPO_WARMUP_FRAC="${GRPO_WARMUP_FRAC:-0.05}"
GRPO_PROMPTS_PER_STEP="${GRPO_PROMPTS_PER_STEP:-8}"
GRPO_GROUP_SIZE="${GRPO_GROUP_SIZE:-8}"
GRPO_THINK_MODE="${GRPO_THINK_MODE:-none}"
GRPO_RATIO_MODE="${GRPO_RATIO_MODE:-cispo}"
GRPO_PROMPT_JSONL="${GRPO_PROMPT_JSONL:-}"
GRPO_CHAT_ANCHOR_JSONL="${GRPO_CHAT_ANCHOR_JSONL:-}"
GRPO_CHAT_ANCHOR_WEIGHT="${GRPO_CHAT_ANCHOR_WEIGHT:-0.25}"
GRPO_MIN_LOOPS="${GRPO_MIN_LOOPS:-4}"
GRPO_MAX_LOOPS="${GRPO_MAX_LOOPS:-8}"
GRPO_REF_CKPT="${GRPO_REF_CKPT:-}"
GRPO_SAVE_EVERY="${GRPO_SAVE_EVERY:-25}"
GRPO_KEEP_LAST_CKPTS="${GRPO_KEEP_LAST_CKPTS:-8}"
GRPO_EVAL_CACHE_DIR="${GRPO_EVAL_CACHE_DIR:-}"
GRPO_EMBED_LR_MULT="${GRPO_EMBED_LR_MULT:-0.15}"
GRPO_ENGRAM_PLE_LR_MULT="${GRPO_ENGRAM_PLE_LR_MULT:-0.1}"
# P1-12: real KL anchor against the Stage 3 checkpoint so RL cannot drift on MC evals.
GRPO_KL_COEF="${GRPO_KL_COEF:-0.01}"
# P1-1: optional explicit override for the Stage 3 final artifact handed to Stage 4.
STAGE3_FINAL_CKPT="${STAGE3_FINAL_CKPT:-}"

# Evals
EVAL_TASKS_MC="${EVAL_TASKS_MC:-hellaswag,piqa,arc_easy,arc_challenge,winogrande}"
EVAL_TASKS_REASONING="${EVAL_TASKS_REASONING:-svamp,gsm8k,bbh_bool,bbh_nav,bbh_track3}"
EVAL_LIMIT="${EVAL_LIMIT:-200}"
# P1-4: evaluate r=4, r=6 AND r=8 so r=4->r=8 monotonicity inversions are visible to gates.
EVAL_LOOPS="${EVAL_LOOPS:-4 6 8}"

# ----------------------------- arg parsing -----------------------------
DRY_RUN=0
SKIP_STAGE2=0
SKIP_STAGE3=0
SKIP_STAGE4=0
SKIP_EVALS=0
STAGE2_ONLY=0
PROBE=0
PROBE_STEPS="${PROBE_STEPS:-30}"
STAGES="${STAGES:-kd,sft,grpo}"  # comma-separated: kd, sft, grpo
SKIP_3A=0
SKIP_3B=0
BACKUP_TO_CT131="${BACKUP_TO_CT131:-1}"  # auto-backup each stage (prints pull cmd when no upload URL)
BACKUP_UPLOAD_URL="${BACKUP_UPLOAD_URL:-}"  # optional HTTP PUT endpoint for backup
CT131_HOST="${CT131_HOST:-ct131}"
CT131_BACKUP_TARGET="${CT131_BACKUP_TARGET:-/data/le50m/kairo50m_v4_stage2_kd}"
DELETE_STAGE1_SHARDS=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift;;
    --skip-stage2) SKIP_STAGE2=1; shift;;
    --skip-stage3) SKIP_STAGE3=1; shift;;
    --skip-stage4) SKIP_STAGE4=1; shift;;
    --skip-evals) SKIP_EVALS=1; shift;;
    --stage2-only) STAGE2_ONLY=1; SKIP_STAGE3=1; SKIP_STAGE4=1; shift;;
    --stages) STAGES="$2"; shift 2;;
    --resume) RESUME=1; shift;;
    --skip-3a) SKIP_3A=1; shift;;
    --skip-3b) SKIP_3B=1; shift;;
    --backup-to-ct131) BACKUP_TO_CT131=1; shift;;
    --delete-stage1-shards) DELETE_STAGE1_SHARDS=1; shift;;
    --probe) PROBE=1; shift;;
    --probe-steps) PROBE_STEPS="$2"; shift 2;;
    *) echo "unknown arg: $1" >&2; exit 2;;
  esac
done

# Parse STAGES into SKIP flags
# STAGES can be: "kd", "kd,sft,grpo", "sft,grpo", "kd,sft", etc.
if [[ ",${STAGES}," != *",kd,"* ]]; then SKIP_STAGE2=1; fi
if [[ ",${STAGES}," != *",sft,"* ]]; then SKIP_STAGE3=1; fi
if [[ ",${STAGES}," != *",grpo,"* ]]; then SKIP_STAGE4=1; fi

# ----------------------------- helpers -----------------------------
run() {
  echo "+ $*"
  if [[ "$DRY_RUN" == "1" ]]; then return 0; fi
  "$@"
}

log() { echo "[v4-post] $*"; }
warn() { echo "[v4-post] WARNING: $*" >&2; }
die() { echo "[v4-post] ERROR: $*" >&2; exit 1; }

check_disk_free_gb() {
  local path="$1"
  local free_gb
  free_gb=$(df -BG "$path" | tail -1 | awk '{print $4}' | tr -d 'G')
  echo "$free_gb"
}

verify_shard_sha256() {
  local file="$1" expected="$2"
  local actual
  actual=$(sha256sum "$file" | awk '{print $1}')
  if [[ "$actual" != "$expected" ]]; then
    warn "sha256 mismatch for $file: expected $expected, got $actual"
    return 1
  fi
  return 0
}

download_shard() {
  local filename="$1" dest_dir="$2"
  local url="$LOGITS_BASE_URL/$filename"
  local dest="$dest_dir/$filename"
  local tmp="$dest.tmp"
  if [[ -f "$dest" ]]; then
    log "shard $filename already exists, skipping download"
    return 0
  fi
  log "downloading $filename from $url"
  if command -v aria2c &>/dev/null; then
    aria2c -x 8 -s 8 -c --connect-timeout=30 --timeout=600 --max-tries=4 --retry-wait=5 \
      --dir="$dest_dir" --out="${filename}.tmp" "$url" || {
      rm -f "$tmp" "${tmp}.aria2"
      die "aria2c download failed for $filename ($url)"
    }
  else
    curl -fsSL --connect-timeout 30 --max-time 600 --retry 3 --retry-delay 5 \
      -C - -o "$tmp" "$url" || {
      rm -f "$tmp"
      die "curl download failed for $filename ($url)"
    }
  fi
  mv -f "$tmp" "$dest"
}

# ----------------------------- preflight -----------------------------
preflight() {
  log "=== preflight checks ==="

  # Stage 1 checks only needed if running KD (stage 2)
  if [[ "$SKIP_STAGE2" == "0" ]]; then
    if [[ ! -f "$STAGE1_DONE_MARKER" ]]; then
      die "STAGE1_DONE marker not found at $STAGE1_DONE_MARKER -- Stage 1 must complete first"
    fi
    log "STAGE1_DONE marker found: $STAGE1_DONE_MARKER"

    if [[ ! -f "$STAGE1_CKPT" ]]; then
      die "Stage 1 ckpt_final.pt not found at $STAGE1_CKPT"
    fi
    log "Stage 1 checkpoint found: $STAGE1_CKPT ($(du -h "$STAGE1_CKPT" | awk '{print $1}'))"

    # Stage 1 shard deletion: only if explicitly requested via --delete-stage1-shards
    if [[ -d "$STAGE1_SHARDS_DIR" ]] && [[ -n "$(ls -A "$STAGE1_SHARDS_DIR" 2>/dev/null)" ]]; then
      if [[ "$DELETE_STAGE1_SHARDS" == "1" ]]; then
        warn "Stage 1 .bin shards present in $STAGE1_SHARDS_DIR and --delete-stage1-shards was passed."
        warn "Verify CT131 backup at $CT131_BACKUP_DIR before proceeding:"
        warn "  ssh ct131 'ls -la $CT131_BACKUP_DIR/'"
        if [[ -t 0 ]] && [[ "$DRY_RUN" == "0" ]]; then
          read -r -p "Press Enter to delete Stage 1 shards (Ctrl-C to abort) ... "
          # P1 fix: actually delete the shards after confirmation
          log "deleting Stage 1 .bin shards from $STAGE1_SHARDS_DIR"
          rm -f "$STAGE1_SHARDS_DIR"/*.bin
          log "deleted $(ls "$STAGE1_SHARDS_DIR"/*.bin 2>/dev/null | wc -l) remaining .bin files (0 expected)"
        elif [[ "$DRY_RUN" == "0" ]]; then
          # Non-interactive but not dry-run: delete without prompt (flag was explicit)
          log "non-interactive: deleting Stage 1 .bin shards from $STAGE1_SHARDS_DIR (--delete-stage1-shards was explicit)"
          rm -f "$STAGE1_SHARDS_DIR"/*.bin
        else
          log "[dry-run] would delete Stage 1 .bin shards from $STAGE1_SHARDS_DIR"
        fi
      else
        log "Stage 1 .bin shards present in $STAGE1_SHARDS_DIR (pass --delete-stage1-shards to remove after backup verification)"
      fi
    fi
  else
    log "skipping stage 1 checks (KD not in stages: $STAGES)"
  fi

  # Stage 2 checkpoint check needed if running SFT or GRPO without KD
  if [[ "$SKIP_STAGE2" == "1" ]] && [[ "$SKIP_STAGE3" == "0" ]]; then
    local stage2_ckpt="$WORK_ROOT/stage2_kd/ckpt_final.pt"
    if [[ ! -f "$stage2_ckpt" ]]; then
      die "Stage 2 KD checkpoint not found at $stage2_ckpt -- needed for SFT. Run with --stages kd first or download from CT131."
    fi
    log "Stage 2 KD checkpoint found: $stage2_ckpt"
  fi

  # Stage 3 data inputs are required whenever SFT is scheduled (validated in
  # --dry-run too, fail closed before any training or download).
  if [[ "$SKIP_STAGE3" == "0" ]]; then
    if [[ ! -d "$S3_DATA_DIR" ]]; then
      die "Stage 3 data dir not found: $S3_DATA_DIR (run scripts/prepare_stage3_sft.py first)"
    fi
    local s3f
    for s3f in stage3a.jsonl stage3b.jsonl; do
      if [[ ! -s "$S3_DATA_DIR/$s3f" ]]; then
        die "Stage 3 data file missing or empty: $S3_DATA_DIR/$s3f"
      fi
    done
  fi

  # Stage 3 checkpoint check needed if running GRPO without SFT
  if [[ "$SKIP_STAGE3" == "1" ]] && [[ "$SKIP_STAGE4" == "0" ]]; then
    if [[ -f "$WORK_ROOT/STAGE3_DONE" ]]; then
      log "STAGE3_DONE marker found: $WORK_ROOT/STAGE3_DONE"
    else
      warn "STAGE3_DONE marker not found at $WORK_ROOT/STAGE3_DONE (continuing with existing Stage 3 checkpoint)"
    fi
    local stage3_ckpt
    stage3_ckpt="$(resolve_stage3_final_ckpt)" || true
    if [[ ! -f "$stage3_ckpt" ]]; then
      die "Stage 3 final checkpoint not found at $stage3_ckpt -- needed for GRPO. Run with --stages sft first or download from CT131."
    fi
    log "Stage 3 final checkpoint found: $stage3_ckpt"
  fi

  # Ensure WORK_ROOT exists before checking disk space
  mkdir -p "$WORK_ROOT"

  local free_gb
  free_gb=$(check_disk_free_gb "$WORK_ROOT")
  log "disk free at $WORK_ROOT: ${free_gb} GB"
  if [[ "$free_gb" -lt "$DISK_SAFETY_GB" ]] && [[ "$SKIP_STAGE2" == "0" ]] && [[ "$DRY_RUN" != "1" ]]; then
    die "disk free (${free_gb} GB) below safety threshold (${DISK_SAFETY_GB} GB)"
  fi
}

# ----------------------------- manifest + wave split -----------------------------
fetch_manifest() {
  local manifest_path="$LOGITS_DIR/manifest.json"
  mkdir -p "$LOGITS_DIR"
  if [[ ! -f "$manifest_path" ]]; then
    log "fetching manifest from $MANIFEST_URL" >&2
    if [[ "$DRY_RUN" == "1" ]]; then
      log "[dry-run] would fetch: curl -o $manifest_path $MANIFEST_URL" >&2
      # In dry-run with no local manifest, print a placeholder path to stdout
      echo "$manifest_path"
      return 0
    fi
    curl -fsSL -o "$manifest_path" "$MANIFEST_URL" || \
      die "failed to fetch manifest from $MANIFEST_URL"
  fi
  echo "$manifest_path"
}

split_waves() {
  local manifest_path="$1"
  local waves_dir="$WORK_ROOT/waves"
  mkdir -p "$waves_dir"
  log "splitting manifest into $NUM_WAVES waves (budget: $((WAVE_BYTE_BUDGET / 1000000000)) GB/wave)"

  # In dry-run mode with no local manifest, skip the actual split
  if [[ "$DRY_RUN" == "1" ]] && [[ ! -f "$manifest_path" ]]; then
    log "[dry-run] manifest not found at $manifest_path, skipping wave split"
    log "[dry-run] would fetch manifest from $MANIFEST_URL and split into $NUM_WAVES waves"
    return 0
  fi

  # Always run the splitter (it's read-only on the manifest, just writes wave files)
  # In dry-run mode we write to a temp dir to avoid polluting WORK_ROOT
  local actual_waves_dir="$waves_dir"
  if [[ "$DRY_RUN" == "1" ]]; then
    actual_waves_dir="$(mktemp -d)/waves"
    mkdir -p "$actual_waves_dir"
    log "[dry-run] wave files will be written to $actual_waves_dir (not $waves_dir)"
  fi
  "$PYTHON" "$SCRIPT_DIR/split_logit_manifest.py" \
    --manifest "$manifest_path" \
    --out-dir "$actual_waves_dir" \
    --num-waves "$NUM_WAVES" \
    --wave-byte-budget "$WAVE_BYTE_BUDGET"
  if [[ "$DRY_RUN" == "1" ]]; then
    # Copy wave files to WORK_ROOT so the rest of the script can read them
    cp "$actual_waves_dir"/wave_*.txt "$waves_dir/" 2>/dev/null || true
    cp "$actual_waves_dir"/wave_meta.json "$waves_dir/" 2>/dev/null || true
  fi
}

# ----------------------------- stage 2: KD in 2 waves -----------------------------
run_stage2_kd() {
  log "=== stage 2: Qwen4 NVFP4 offline logit KD (2.5B tokens, 2 waves) ==="

  local kd_dir="$WORK_ROOT/stage2_kd"
  mkdir -p "$kd_dir"

  local manifest_path
  manifest_path=$(fetch_manifest)
  split_waves "$manifest_path"

  local waves_dir="$WORK_ROOT/waves"
  local total_waves=$NUM_WAVES

  # Pre-compute all wave step counts to fix 1-step wraparound (P1#8).
  # w0_steps + w1_steps may differ from full_total_steps by 1 due to
  # integer division. We use the actual sum for the final wave's --max-steps.
  local tokens_per_step=$((KD_BATCH_SIZE * KD_GRAD_ACCUM * KD_SEQ_LEN))
  local full_total_steps=$((KD_MAX_TOKENS / tokens_per_step))
  local -a wave_steps_arr=()
  local sum_wave_steps=0
  for ((w = 0; w < total_waves; w++)); do
    local wf="$waves_dir/wave_${w}.txt"
    local wtokens=0
    if [[ -f "$waves_dir/wave_meta.json" ]] && [[ -f "$wf" ]]; then
      wtokens=$("$PYTHON" -c "import json; meta=json.load(open('$waves_dir/wave_meta.json')); print(meta['waves'][$w]['total_tokens'])" 2>/dev/null || echo 0)
    fi
    if [[ "$wtokens" == "0" ]] && [[ -f "$wf" ]]; then
      local sc=$(wc -l < "$wf")
      wtokens=$((sc * 99950592))
    fi
    local wsteps=$((wtokens / tokens_per_step))
    wave_steps_arr+=("$wsteps")
    sum_wave_steps=$((sum_wave_steps + wsteps))
  done
  # Use the actual sum of wave steps as the effective total for the last wave.
  # Keep full_total_steps for --lr-total-steps (LR schedule horizon).
  local effective_total_steps=$sum_wave_steps
  if [[ "$effective_total_steps" == "0" ]]; then
    effective_total_steps=$full_total_steps
  fi
  log "wave steps: ${wave_steps_arr[*]} (sum=$sum_wave_steps, full_total=$full_total_steps, effective_total=$effective_total_steps)"

  for ((w = 0; w < total_waves; w++)); do
    local wave_file="$waves_dir/wave_${w}.txt"
    if [[ ! -f "$wave_file" ]]; then
      if [[ "$DRY_RUN" == "1" ]]; then
        log "[dry-run] wave $w file would be: $wave_file"
        continue
      fi
      die "wave file not found: $wave_file (run split_waves first)"
    fi

    log "--- wave $w/$((total_waves - 1)) ---"

    # Compute step count for this wave early so empty/0-step or already-completed
    # waves skip downloading shards and never pass --max-steps 0 to train_kd.py.
    local wave_steps=${wave_steps_arr[$w]}
    local wave_tokens=$((wave_steps * tokens_per_step))
    if [[ "$PROBE" == "0" ]] && [[ "$wave_steps" -le 0 ]]; then
      warn "wave $w has 0 steps (tokens=$wave_tokens); skipping to avoid --max-steps 0 fallback"
      continue
    fi

    local wave_done_marker="$kd_dir/WAVE_${w}_DONE"
    if [[ "$PROBE" == "0" ]] && [[ "$DRY_RUN" == "0" ]]; then
      if [[ -f "$wave_done_marker" ]] || { [[ "$w" -eq 0 ]] && [[ -f "$kd_dir/ckpt_wave0_final.pt" ]] && [[ -f "$kd_dir/ckpt_latest.pt" ]]; }; then
        log "wave $w already completed (marker or ckpt_wave0_final.pt present); skipping download and training"
        continue
      fi
    fi

    # Check disk before downloading: need free_gb >= wave_gb + DISK_SAFETY_GB
    local free_gb
    free_gb=$(check_disk_free_gb "$LOGITS_DIR")
    # Compute wave size in GB from wave_meta.json
    local wave_gb=0
    if [[ -f "$waves_dir/wave_meta.json" ]]; then
      wave_gb=$("$PYTHON" -c "import json; meta=json.load(open('$waves_dir/wave_meta.json')); print(int(meta['waves'][$w]['total_compressed_bytes'] / 1e9) + 1)")
    else
      # Fallback: estimate from shard count (~3 GB each)
      local shard_count=$(wc -l < "$wave_file")
      wave_gb=$((shard_count * 3))
    fi
    local required_gb=$((wave_gb + DISK_SAFETY_GB))
    log "disk free before wave $w download: ${free_gb} GB (need ${required_gb} GB = ${wave_gb} GB wave + ${DISK_SAFETY_GB} GB safety)"
    if [[ "$free_gb" -lt "$required_gb" ]] && [[ "$DRY_RUN" == "0" ]]; then
      die "disk free (${free_gb} GB) below required (${required_gb} GB = ${wave_gb} GB wave + ${DISK_SAFETY_GB} GB safety) before wave $w"
    fi

    # Download wave shards into a wave-specific subdirectory
    local wave_dir="$LOGITS_DIR/wave_$w"
    mkdir -p "$wave_dir"

    while IFS= read -r shard_name; do
      [[ -z "$shard_name" ]] && continue
      if [[ "$DRY_RUN" == "1" ]]; then
        log "[dry-run] would download: $shard_name -> $wave_dir/"
      else
        download_shard "$shard_name" "$wave_dir"
      fi
    done < "$wave_file"

    # Verify sha256 against manifest
    if [[ "$DRY_RUN" == "0" ]]; then
      log "verifying sha256 for wave $w shards..."
      "$PYTHON" - "$manifest_path" "$wave_dir" "$wave_file" <<'PYEOF'
import json, sys, hashlib
from pathlib import Path
manifest_path, wave_dir, wave_file = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
data = json.loads(Path(manifest_path).read_text())
shard_map = {s["filename"]: s for s in data["shards"]}
names = [l.strip() for l in wave_file.read_text().splitlines() if l.strip()]
failures = []
for name in names:
    f = wave_dir / name
    if not f.is_file():
        failures.append(f"{name}: MISSING")
        continue
    expected = shard_map.get(name, {}).get("sha256", "")
    if not expected:
        continue
    h = hashlib.sha256()
    with open(f, "rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 24), b""):
            h.update(chunk)
    actual = h.hexdigest()
    if actual != expected:
        failures.append(f"{name}: sha256 {actual} != {expected}")
        try:
            f.unlink()
            print(f"  REMOVED corrupt shard {name} so retries re-download cleanly", file=sys.stderr)
        except OSError:
            pass
    else:
        print(f"  OK {name}")
if failures:
    print("FAILURES:", *failures, sep="\n  ", file=sys.stderr)
    sys.exit(1)
print(f"all {len(names)} wave shards verified")
PYEOF
    fi

    log "wave $w: $wave_tokens tokens = $wave_steps steps (effective total: $effective_total_steps steps)"

    # Build the KD command for this wave
    # Key insight: --max-steps controls how many steps THIS wave runs.
    # --lr-total-steps controls the LR schedule horizon (full run).
    # This way the WSD schedule spans the full 2.5B tokens across both waves.
    local kd_args=(
      --teacher-logits-dir "$wave_dir"
      --out-dir "$kd_dir"
      --variant "$VARIANT"
      --optimizer muon
      --lr "$KD_LR"
      --muon-lr "$KD_MUON_LR"
      --muon-wd 0.03
      --engram-lr-mult "$KD_ENGRAM_LR_MULT"
      --z-loss-weight "$KD_Z_LOSS_WEIGHT"
      --lr-schedule "$KD_LR_SCHEDULE"
      --warmup-frac "$KD_WARMUP_FRAC"
      --decay-frac "$KD_DECAY_FRAC"
      --min-lr-ratio 0.05
      --top-k 8
      --temperature "$KD_TEMPERATURE"
      --alpha "$KD_ALPHA"
      --final-exit-only
      --no-fp8-ce
      --min-loops "$KD_MIN_LOOPS"
      --max-loops "$KD_MAX_LOOPS"
      --seq-len "$KD_SEQ_LEN"
      --batch-size "$KD_BATCH_SIZE"
      --grad-accum "$KD_GRAD_ACCUM"
      --dtype bf16
      --ce-backend triton
      --ce-chunk-size 1024
      --compile-mode default
      --eval-every "$KD_EVAL_EVERY"
      --save-every "$KD_SAVE_EVERY"
      --keep-last-ckpts 3
      --resume auto
      --engram-lazy-lion
    )

    if [[ "$w" -eq 0 ]]; then
      # Wave 0: guard against stale ckpt_latest.pt from a different Stage 1 source
      # checkpoint when --resume auto is active.
      local s1_src_marker="$kd_dir/.stage1_ckpt_source"
      local resolved_s1_ckpt="$STAGE1_CKPT"
      if [[ -e "$STAGE1_CKPT" ]]; then
        resolved_s1_ckpt="$(readlink -f "$STAGE1_CKPT" 2>/dev/null || echo "$STAGE1_CKPT")"
      fi
      if [[ "$DRY_RUN" == "0" ]]; then
        if [[ -f "$kd_dir/ckpt_latest.pt" ]]; then
          if [[ -f "$s1_src_marker" ]]; then
            local prev_s1_ckpt
            prev_s1_ckpt="$(cat "$s1_src_marker")"
            if [[ "$prev_s1_ckpt" != "$resolved_s1_ckpt" ]]; then
              die "wave 0 found existing $kd_dir/ckpt_latest.pt trained from $prev_s1_ckpt, not $resolved_s1_ckpt; clean $kd_dir before switching Stage 1 checkpoints"
            fi
          else
            die "wave 0 found untracked stale $kd_dir/ckpt_latest.pt without $s1_src_marker; clean $kd_dir or mark completed wave 0 before resuming"
          fi
        else
          printf '%s\n' "$resolved_s1_ckpt" > "$s1_src_marker"
        fi
      fi
      # Start fresh (or resume verified wave-0 crash) from Stage 1 ckpt, run
      # wave_steps steps, while LR schedule spans full_total_steps.
      kd_args+=(--student-ckpt "$STAGE1_CKPT")
      if [[ "$PROBE" == "1" ]]; then
        log "probe mode: running $PROBE_STEPS steps only for wave 0"
        kd_args+=(--max-steps "$PROBE_STEPS" --lr-total-steps "$full_total_steps")
      else
        kd_args+=(--max-steps "$wave_steps" --lr-total-steps "$full_total_steps")
      fi
    else
      # Wave 1+: MUST resume from wave 0 checkpoint. Fail fast if missing.
      if [[ "$DRY_RUN" == "0" ]] && [[ ! -f "$kd_dir/ckpt_latest.pt" ]]; then
        die "wave $w requires $kd_dir/ckpt_latest.pt from wave 0 but it does not exist"
      fi
      # Do NOT pass --student-ckpt: we must resume from the KD checkpoint,
      # not silently restart from Stage 1 if resume fails.
      # Use effective_total_steps (sum of all wave steps) for --max-steps
      # to avoid 1-step wraparound. Keep full_total_steps for --lr-total-steps.
      kd_args+=(--max-steps "$effective_total_steps" --lr-total-steps "$full_total_steps")
      log "wave $w resumes from $kd_dir/ckpt_latest.pt (step/LR/optimizer preserved)"
    fi

    run "$PYTHON" train_kd.py "${kd_args[@]}"

    # P0 fix: probe mode returns immediately after wave 0.
    # Do NOT delete wave 0 shards, do NOT download/run wave 1, do NOT write STAGE2_DONE.
    if [[ "$PROBE" == "1" ]] && [[ "$w" == "0" ]]; then
      log "probe complete: $PROBE_STEPS steps ran on wave 0. wave 0 shards preserved, wave 1 not started, STAGE2_DONE not written."
      log "inspect metrics at $kd_dir/metrics_kd.jsonl then re-run without --probe for the full run."
      return 0
    fi

    # After each wave, verify checkpoint exists
    if [[ "$DRY_RUN" == "0" ]]; then
      if [[ ! -f "$kd_dir/ckpt_latest.pt" ]]; then
        die "wave $w completed but $kd_dir/ckpt_latest.pt not found"
      fi
      log "wave $w checkpoint verified: $kd_dir/ckpt_latest.pt"

      if [[ "$w" -eq 0 ]] && [[ -f "$kd_dir/ckpt_final.pt" ]]; then
        mv "$kd_dir/ckpt_final.pt" "$kd_dir/ckpt_wave0_final.pt"
        log "renamed wave 0 ckpt_final.pt -> ckpt_wave0_final.pt"
      fi

      touch "$wave_done_marker"
      log "wave $w completion marker written: $wave_done_marker"

      # Delete wave shards after checkpoint verification (except last wave)
      if [[ "$w" -lt $((total_waves - 1)) ]]; then
        log "deleting wave $w shards from $wave_dir (checkpoint verified)"
        while IFS= read -r shard_name; do
          [[ -z "$shard_name" ]] && continue
          rm -f "$wave_dir/$shard_name"
          log "  deleted $shard_name"
        done < "$wave_file"
        # Also remove the wave directory if empty
        rmdir "$wave_dir" 2>/dev/null || true
      fi
    else
      log "[dry-run] would verify checkpoint and delete wave $w shards"
    fi
  done

  # Final checkpoint
  if [[ "$DRY_RUN" == "0" ]]; then
    if [[ -f "$kd_dir/ckpt_final.pt" ]]; then
      log "stage 2 complete: $kd_dir/ckpt_final.pt"
      touch "$WORK_ROOT/STAGE2_DONE"
      log "marker written: $WORK_ROOT/STAGE2_DONE"
    else
      # ckpt_final.pt is saved by train_kd.py at end of training
      # If we ran in waves, the last wave's training saves it
      if [[ -f "$kd_dir/ckpt_latest.pt" ]]; then
        cp "$kd_dir/ckpt_latest.pt" "$kd_dir/ckpt_final.pt"
        log "stage 2 complete (copied ckpt_latest -> ckpt_final): $kd_dir/ckpt_final.pt"
        touch "$WORK_ROOT/STAGE2_DONE"
      else
        die "stage 2 completed but no checkpoint found in $kd_dir"
      fi
    fi
  else
    log "[dry-run] would write $WORK_ROOT/STAGE2_DONE"
  fi
}

# ----------------------------- stage 3: two-stage SFT -----------------------------
run_stage3_sft() {
  log "=== stage 3: two-stage SFT (3a general -> 3b reasoning) ==="

  local stage2_ckpt="$WORK_ROOT/stage2_kd/ckpt_final.pt"
  if [[ ! -f "$stage2_ckpt" ]] && [[ "$DRY_RUN" == "0" ]]; then
    die "stage 2 checkpoint not found: $stage2_ckpt"
  fi

  if [[ ! -d "$S3_DATA_DIR" ]] && [[ "$DRY_RUN" == "0" ]]; then
    die "stage 3 data dir not found: $S3_DATA_DIR (run scripts/prepare_stage3_sft.py first)"
  fi

  local s3_args=(
    --variant "$VARIANT"
    --stage2-ckpt "$stage2_ckpt"
    --data-dir "$S3_DATA_DIR"
    --work-root "$WORK_ROOT/stage3"
  )
  [[ "$RESUME" == "1" ]] && s3_args+=(--resume)
  [[ "$SKIP_3A" == "1" ]] && s3_args+=(--skip-3a)
  [[ "$SKIP_3B" == "1" ]] && s3_args+=(--skip-3b)
  [[ "$ENABLE_RFT" == "1" ]] && s3_args+=(--enable-rft)
  [[ "$ENABLE_WISE_FT" == "1" ]] && s3_args+=(--enable-wise-ft)
  run bash "$SCRIPT_DIR/run_stage3_sft.sh" "${s3_args[@]}"

  if [[ "$DRY_RUN" == "0" ]]; then
    touch "$WORK_ROOT/STAGE3_DONE"
    log "marker written: $WORK_ROOT/STAGE3_DONE"
  else
    log "[dry-run] would write $WORK_ROOT/STAGE3_DONE"
  fi
}

# ----------------------------- stage 3 final artifact resolution -----------------------------
# Resolve the Stage 3 final artifact for the CURRENT run only: the manifest written
# by scripts/run_stage3_sft.sh at $WORK_ROOT/stage3/stage3_manifest.json (must match
# this WORK_ROOT and the current ENABLE_RFT / ENABLE_WISE_FT flags), else the
# deterministic path implied by those same flags. Stale artifacts under legacy
# layouts or other runs are never adopted. STAGE3_FINAL_CKPT env overrides all.
resolve_stage3_final_ckpt() {
  if [[ -n "$STAGE3_FINAL_CKPT" ]]; then
    echo "$STAGE3_FINAL_CKPT"
    return 0
  fi
  local stage3_dir="$WORK_ROOT/stage3"
  local manifest="$stage3_dir/stage3_manifest.json"
  local stage3b_path="$stage3_dir/stage3b/ckpt_final.pt"
  local stage3c_path="$stage3_dir/stage3c_rft/ckpt_final.pt"
  local wise_best="$stage3_dir/ckpt_best.pt"
  if [[ -f "$manifest" ]]; then
    local resolved=""
    if resolved="$("$PYTHON" - "$manifest" "$WORK_ROOT" "$ENABLE_RFT" "$ENABLE_WISE_FT" <<'PYEOF'
import json
import os
import sys

manifest_path, work_root, enable_rft, enable_wise = sys.argv[1:5]
def _b(v):
    return str(v).strip().lower() in ("1", "true", "yes", "on")
try:
    with open(manifest_path, encoding="utf-8") as f:
        meta = json.load(f)
except Exception:
    raise SystemExit(1)
if not isinstance(meta, dict):
    raise SystemExit(1)
wr_real = os.path.realpath(work_root)
meta_wr = meta.get("work_root_realpath") or meta.get("work_root")
if not isinstance(meta_wr, str) or os.path.realpath(meta_wr) != wr_real:
    raise SystemExit(1)
if "enable_rft" in meta and bool(meta.get("enable_rft")) != _b(enable_rft):
    raise SystemExit(1)
if "enable_wise_ft" in meta and bool(meta.get("enable_wise_ft")) != _b(enable_wise):
    raise SystemExit(1)
final_ckpt = meta.get("final_ckpt")
if not isinstance(final_ckpt, str) or not final_ckpt:
    raise SystemExit(1)
final_real = os.path.realpath(final_ckpt)
if not os.path.isfile(final_real):
    raise SystemExit(1)
if not final_real.startswith(wr_real + os.sep):
    raise SystemExit(1)
stage3b_real = os.path.realpath(os.path.join(work_root, "stage3", "stage3b", "ckpt_final.pt"))
stage3c_real = os.path.realpath(os.path.join(work_root, "stage3", "stage3c_rft", "ckpt_final.pt"))
wise_real = os.path.realpath(os.path.join(work_root, "stage3", "ckpt_best.pt"))
allowed = {stage3b_real}
if _b(enable_rft):
    allowed.add(stage3c_real)
if _b(enable_wise):
    allowed.add(wise_real)
if final_real not in allowed:
    raise SystemExit(1)
print(final_ckpt)
PYEOF
    )" && [[ -n "$resolved" ]]; then
      echo "$resolved"
      return 0
    fi
    # A current-run manifest exists but is stale/tampered: fail closed instead of
    # falling back to arbitrary pre-existing artifacts.
    echo "$stage3b_path"
    return 1
  fi
  if [[ "$ENABLE_RFT" == "1" ]]; then
    if [[ -f "$stage3c_path" ]]; then
      echo "$stage3c_path"
      return 0
    fi
    echo "$stage3b_path"
    return 1
  fi
  if [[ "$ENABLE_WISE_FT" == "1" && -f "$wise_best" ]]; then
    echo "$wise_best"
    return 0
  fi
  if [[ -f "$stage3b_path" ]]; then
    echo "$stage3b_path"
    return 0
  fi
  echo "$stage3b_path"
  return 1
}

# ----------------------------- stage 4: GRPO -----------------------------
run_stage4_grpo() {
  log "=== stage 4: GRPO RL (DAPO/Dr.GRPO) ==="

  local sft_ckpt
  sft_ckpt="$(resolve_stage3_final_ckpt)" || true
  log "stage 3 final artifact -> $sft_ckpt (precedence: 3c rft > wise-ft ckpt_best > 3b final)"
  if [[ ! -f "$sft_ckpt" ]] && [[ "$DRY_RUN" == "0" ]]; then
    die "stage 3 final checkpoint not found: $sft_ckpt"
  fi

  local grpo_dir="$WORK_ROOT/stage4_grpo"
  mkdir -p "$grpo_dir"

  # P1-3/P1-4: always pass --ckpt "$sft_ckpt", even on crash-resume. train_grpo.py
  # permits re-passing the IDENTICAL --ckpt (recorded as source_ckpt_path in every
  # checkpoint) while raising ValueError on a DIFFERENT one, so a newer Stage 3
  # artifact appearing mid-run fails loudly instead of being silently adopted.
  # The resume-detection match uses a regex on the basename so only numeric step
  # checkpoints count (ckpt_step_5.pt); backups/suffixed files like ckpt_step_bak.pt
  # or ckpt_step_100bak.pt must NOT trigger crash-resume (a bash glob
  # ckpt_step_[0-9]*.pt would still match ckpt_step_100bak.pt).
  local have_resume=0
  local f base
  if [[ -f "$grpo_dir/ckpt_latest.pt" ]]; then
    have_resume=1
  else
    for f in "$grpo_dir"/ckpt_step_*.pt; do
      [[ -f "$f" ]] || continue
      base="$(basename "$f")"
      if [[ "$base" =~ ^ckpt_step_[0-9]+\.pt$ ]]; then
        have_resume=1
        break
      fi
    done
  fi

  local grpo_cmd=(
    "$PYTHON" train_grpo.py
    --variant "$VARIANT"
    --out-dir "$grpo_dir"
    --max-steps "$GRPO_MAX_STEPS"
    --lr "$GRPO_LR"
    --lr-schedule cosine
    --warmup-frac "$GRPO_WARMUP_FRAC"
    --max-seq-len "$GRPO_MAX_SEQ_LEN"
    --max-new-tokens "$GRPO_MAX_NEW_TOKENS"
    --max-think-tokens "$GRPO_MAX_THINK_TOKENS"
    --min-loops "$GRPO_MIN_LOOPS"
    --max-loops "$GRPO_MAX_LOOPS"
    --think-mode "$GRPO_THINK_MODE"
    --prompt-jsonl "${GRPO_PROMPT_JSONL:-$S3_DATA_DIR/stage3b.jsonl}"
    --chat-anchor-jsonl "${GRPO_CHAT_ANCHOR_JSONL:-$S3_DATA_DIR/stage3a.jsonl}"
    --chat-anchor-weight "$GRPO_CHAT_ANCHOR_WEIGHT"
    --prompts-per-step "$GRPO_PROMPTS_PER_STEP"
    --group-size "$GRPO_GROUP_SIZE"
    --ratio-mode "$GRPO_RATIO_MODE"
    --ref-ckpt "${GRPO_REF_CKPT:-$WORK_ROOT/stage2_kd/ckpt_final.pt}"
    --dtype bf16
    --no-fp8-ce
    --kl-coef "$GRPO_KL_COEF"
    --save-every "$GRPO_SAVE_EVERY"
    --keep-last-ckpts "$GRPO_KEEP_LAST_CKPTS"
    --resume auto
    --ckpt "$sft_ckpt"
  )
  local grpo_eval_cache_dir="${GRPO_EVAL_CACHE_DIR:-$S3_DATA_DIR/eval_cache}"
  if [[ -n "$grpo_eval_cache_dir" ]]; then
    if [[ "$DRY_RUN" == "1" || ( -d "$grpo_eval_cache_dir" && -n "$(ls -A "$grpo_eval_cache_dir" 2>/dev/null)" ) ]]; then
      grpo_cmd+=(--eval-cache-dir "$grpo_eval_cache_dir")
    else
      warn "$grpo_eval_cache_dir missing or empty; not passing --eval-cache-dir (decontam disabled)"
    fi
  fi
  if grep -q -- '--embed-lr-mult' train_grpo.py; then
    grpo_cmd+=(--embed-lr-mult "$GRPO_EMBED_LR_MULT")
  fi
  if grep -q -- '--engram-ple-lr-mult' train_grpo.py; then
    grpo_cmd+=(--engram-ple-lr-mult "$GRPO_ENGRAM_PLE_LR_MULT")
  fi
  if [[ "$have_resume" == "1" ]]; then
    log "stage 4: existing checkpoint in $grpo_dir -> crash-resume with identical --ckpt $sft_ckpt (stale-resume guard validates it against ckpt metadata, kl_coef=$GRPO_KL_COEF)"
  fi
  run "${grpo_cmd[@]}"

  if [[ "$DRY_RUN" == "0" ]]; then
    touch "$WORK_ROOT/STAGE4_DONE"
    log "marker written: $WORK_ROOT/STAGE4_DONE"
  else
    log "[dry-run] would write $WORK_ROOT/STAGE4_DONE"
  fi
}

# ----------------------------- evals -----------------------------
run_evals() {
  local stage_tag="$1"
  local ckpt="$2"
  local eval_dir="$WORK_ROOT/evals/$stage_tag"
  if [[ "$DRY_RUN" != "1" ]]; then
    rm -rf "$eval_dir"
  fi
  mkdir -p "$eval_dir"

  # Run multi-loop MC and reasoning evals in a single process each (avoiding
  # redundant model loads across loop counts).
  local loops_csv
  loops_csv="$(echo "$EVAL_LOOPS" | tr ' ' ',' | sed 's/,,*/,/g; s/^,//; s/,$//')"

  log "=== evals after $stage_tag (ckpt: $ckpt, loops: $loops_csv) ==="

  log "eval_mc with --loop-ensemble $loops_csv"
  run "$PYTHON" eval_mc.py \
    --checkpoint "$ckpt" \
    --bos off \
    --tasks "$EVAL_TASKS_MC" \
    --loop-ensemble "$loops_csv" \
    --limit "$EVAL_LIMIT" \
    --dtype bf16 \
    --out-json "$eval_dir/mc_ensemble.json"

  log "eval_reasoning with --num-loops $loops_csv"
  run "$PYTHON" eval_reasoning.py \
    --checkpoint "$ckpt" \
    --tasks "$EVAL_TASKS_REASONING" \
    --num-loops "$loops_csv" \
    --limit "$EVAL_LIMIT" \
    --dtype bf16 \
    --output "$eval_dir/reasoning_loops.json"
}

# ----------------------------- backup to ct131 -----------------------------
# NOTE: Vast.ai instances cannot SSH to CT131 (LAN unreachable). This function
# prints a pull command for CT124/CT131 to run FROM their side, or optionally
# uploads via HTTP PUT if BACKUP_UPLOAD_URL is set.
backup_to_ct131() {
  local src_dir="$1"
  local stage_name="$2"
  local target_dir="$CT131_BACKUP_TARGET/$stage_name"

  log "=== backup $stage_name -> ct131:$target_dir ==="

  if [[ -n "$BACKUP_UPLOAD_URL" ]]; then
    # Recursive HTTP PUT upload path (covers nested stage3/stage3a, stage3b, etc.)
    log "uploading recursively via HTTP PUT to $BACKUP_UPLOAD_URL/$stage_name/"
    if [[ "$DRY_RUN" == "1" ]]; then
      log "[dry-run] would recursively upload ckpt_*.pt under $src_dir via curl -fsS -T to $BACKUP_UPLOAD_URL/$stage_name/"
      return 0
    fi
    local uploaded_count=0
    local failed_count=0
    local f rel_path
    while IFS= read -r -d '' f; do
      rel_path="${f#"$src_dir"/}"
      log "  uploading $rel_path ..."
      if curl -fsS -T "$f" \
        --connect-timeout 30 --max-time 600 --retry 3 --retry-delay 5 \
        -o /dev/null \
        "$BACKUP_UPLOAD_URL/$stage_name/$rel_path"; then
        uploaded_count=$((uploaded_count + 1))
      else
        warn "failed to upload $rel_path"
        failed_count=$((failed_count + 1))
      fi
    done < <(find "$src_dir" -type f -name 'ckpt_*.pt' -print0 | sort -z)
    if [[ "$uploaded_count" -eq 0 ]]; then
      die "http backup found or uploaded 0 checkpoint files under $src_dir"
    fi
    if [[ "$failed_count" -gt 0 ]]; then
      die "http backup had $failed_count failed upload(s) under $src_dir ($uploaded_count succeeded)"
    fi
    log "http upload complete ($uploaded_count checkpoint file(s))"
    return 0
  fi

  # Default: print pull command for CT124/CT131 to run from their side
  cat <<EOF

>>> BACKUP REQUIRED: run this FROM ct124 or ct131 (vast.ai cannot push to ct131):

  ssh ct131 'mkdir -p $target_dir'
  rsync -avz --progress root@ssh5.vast.ai:/workspace/le50m/runs/v4_post/$stage_name/ ct131:$target_dir/

  (replace root@ssh5.vast.ai with the actual vast.ai SSH endpoint, port 36464)

>>> Or from ct124:
  rsync -avz --progress -e 'ssh -p 36464' root@ssh5.vast.ai:/workspace/le50m/runs/v4_post/$stage_name/ $target_dir/

EOF
  if [[ "$DRY_RUN" == "0" ]]; then
    warn "backup not automated: vast.ai cannot reach ct131. run the pull command above before destroying the instance."
  fi
}

# ----------------------------- main -----------------------------
main() {
  log "looped_engram_50m_v4 post-stage-1 pipeline"
  log "variant=$VARIANT work_root=$WORK_ROOT dry_run=$DRY_RUN stages=$STAGES"

  preflight

  if [[ "$SKIP_STAGE2" == "0" ]]; then
    run_stage2_kd
    # P0 fix: probe mode must stop the entire pipeline after stage 2 wave 0.
    # run_stage2_kd already returns early, but main() would still run evals,
    # stage 3, and stage 4 without this check.
    if [[ "$PROBE" == "1" ]]; then
      log "probe mode: stopping pipeline after stage 2 wave 0"
      return 0
    fi
    if [[ "$SKIP_EVALS" == "0" ]] && [[ "$DRY_RUN" == "0" ]]; then
      run_evals "after_stage2" "$WORK_ROOT/stage2_kd/ckpt_final.pt"
    fi
    if [[ "$BACKUP_TO_CT131" == "1" ]]; then
      backup_to_ct131 "$WORK_ROOT/stage2_kd" "stage2_kd"
    fi
  fi

  if [[ "$STAGE2_ONLY" == "1" ]]; then
    log "stage2-only mode: stopping here"
    return 0
  fi

  if [[ "$SKIP_STAGE3" == "0" ]]; then
    run_stage3_sft
    if [[ "$SKIP_EVALS" == "0" ]] && [[ "$DRY_RUN" == "0" ]]; then
      local s3_final
      s3_final="$(resolve_stage3_final_ckpt)" || true
      log "post-stage-3 evals resolve final artifact -> $s3_final"
      # Never reuse potentially stale eval JSONs from a prior stage/run: stage3
      # writes eval_after_3a/3b/3c (or v3 eval/final_*), and run_evals wipes its
      # own output dir before writing fresh results.
      run_evals "after_stage3" "$s3_final"
    fi
    if [[ "$BACKUP_TO_CT131" == "1" ]]; then
      backup_to_ct131 "$WORK_ROOT/stage3" "stage3_sft"
    fi
  fi

  if [[ "$SKIP_STAGE4" == "0" ]]; then
    run_stage4_grpo
    if [[ "$SKIP_EVALS" == "0" ]] && [[ "$DRY_RUN" == "0" ]]; then
      run_evals "after_stage4" "$WORK_ROOT/stage4_grpo/ckpt_final.pt"
    fi
    if [[ "$BACKUP_TO_CT131" == "1" ]]; then
      backup_to_ct131 "$WORK_ROOT/stage4_grpo" "stage4_grpo"
    fi
  fi

  log "=== pipeline complete ==="
  log "markers: $(ls "$WORK_ROOT"/STAGE*_DONE 2>/dev/null | tr '\n' ' ')"
}

main "$@"
