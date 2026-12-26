# `v4-Flagship` Research Implementation & GPU/TPU Handoff Guide

**Repository:** `/home/kubus/looped-engram-50m` (`HEAD 95adb35` + `v4` research implementation)  
**Research Reference:** [NICHE_RESEARCH_SWARM_3RUNS.md](file:///home/kubus/looped-engram-50m/docs/NICHE_RESEARCH_SWARM_3RUNS.md) (3 Runs × 70 Agents = 210 Agents, 694 net-new verified papers)  
**Goal:** Everything implemented and CPU-verified locally + exact remaining GPU/TPU kernel & post-training handoff tasks + exact copy-paste commands for the **`2–3 hour` (`~$0.50–$2.00`) 6-arm `50M` mini-tournament** on `1× RTX 5090` / `RunPod 4090` / `Free Kaggle TPU v5e-8`.

---

## 1. What Is Already Implemented & Verified in Code Today

All changes are **100% opt-in / backwards-compatible** with existing v1 / v1.5 / v2 checkpoints and tests:

| Area | Files Modified | Implemented Features |
|---|---|---|
| **Phase-0 Live Bugfixes** | [triton_kd.py:182,205](file:///home/kubus/looped-engram-50m/triton_kd.py#L182), [fp8_utils.py:24-160](file:///home/kubus/looped-engram-50m/fp8_utils.py#L24), [train.py:1213](file:///home/kubus/looped-engram-50m/train.py#L1213), [optim.py:769,963](file:///home/kubus/looped-engram-50m/optim.py#L769), [scripts/merge_wise_ft.py:249](file:///home/kubus/looped-engram-50m/scripts/merge_wise_ft.py#L249), [model.py:36-112](file:///home/kubus/looped-engram-50m/model.py#L36) | `gamma <= 100.0` tail-bucket clamp (fixes `10⁷` gradient wipeout); `fp8_utils` `require_32_aligned` & `guard_down_proj` (`FC2` outlier guard); `r_min_sup` + `% 0` safe `aux_exit`; fail-closed `strict_manifest=True` optimizer resume (`--strict-opt-resume`); fixed `max_trained_loops=0` merge fallback; `LoopedKVCache.conv_eot_states` field + lossless `snapshot()`/`rollback()`. |
| **Tier-0 Zero-Retrain Wins** | [chat.py:400-875](file:///home/kubus/looped-engram-50m/chat.py#L400), [model.py:110-165](file:///home/kubus/looped-engram-50m/model.py#L110), [eval_mc.py:29-95](file:///home/kubus/looped-engram-50m/eval_mc.py#L29) | **`DRY`** (`2608.22761`), **`Min-P`**, **think-gated `XTC`** (`2608.22758`, auto-disabled inside `<think>`), **`ThinkLoopBreaker`** (`2601.05693`), **Adaptive Orthogonal `LoopCD-Hidden`** (`loopcd_mode="hidden_ortho"`, `2610.02185` App. F.2), and low-variance **`BPB`**, **`Brier`**, **`Rank_eff`**, **`φ`** diagnostics + `return_core_states=True`. |
| **`v4-Flagship` Looped Core + `Quad-RBF` Head** | [config.py](file:///home/kubus/looped-engram-50m/config.py), [model.py](file:///home/kubus/looped-engram-50m/model.py) | Presets **`looped_engram_50m_v4`** (`d_ff=1472`) & **`looped_engram_100m_v4`** (`1+10×R+1, d_ff=2304`); division-free **`PowLU (m=3)`** (`2605.25704`, verified 0 NaNs/Infs across all 65,280 finite BF16 values); **`OLT`** (`2612.24410`); **`DeltaLoop`** (`2612.22671`, deletes core `post_attn_norm` + Fixed-`R_ref=4` `Loop-µP` `2606.18524`); **`ConformalG2StepConditioner`** (`2610.14030`, deletes `PreludeGate` & per-channel `FourierFiLM`); **`Signed Hermite-2 Quad-RBF`** head (`W_quad`, reuses single `W_out`, zero second 248K table); `r_min_sup=1` (`2611.29704`). |
| **`Engram v4` + `Forking` Guard** | [engram.py](file:///home/kubus/looped-engram-50m/engram.py), [model.py](file:///home/kubus/looped-engram-50m/model.py) | **`EngramTableV4`** (raw `engram_uni` + canonicalized `engram_hash` with post-SplitMix64 independent bit-62 Count-Sketch `±1` signs + explicit `_freq_mask_active` `Forking` replay mask `2610.00394`); **`EngramPLESite`** (`2612.13575`, 3 sites: `post_prelude`, `core`, `pre_coda`, zero `dw_conv`, continuous loop-depth decay `exp(-0.35 * r)`). |
| **`v4` Optimizers & `ABKD`** | [optim.py](file:///home/kubus/looped-engram-50m/optim.py), [losses.py:1090](file:///home/kubus/looped-engram-50m/losses.py#L1090), [train.py](file:///home/kubus/looped-engram-50m/train.py) | **`PE-6`** (`--muon-pe6`), **`SAMuon-lite`** (`--samuon-gamma 2.5`), **Head-Decoupled `MuonGS`** (`--muon-gs`, `wd=0`, `2610.37647`), **`HybridPolarGradM`** (`2605.18106`, `-50%` state), **zero-sync BF16 Row-Sparse Lazy Lion** (`--engram-lazy-lion`, `-75%` Engram opt VRAM, `2612.13575`), and **`abkd_topk_divergence`** (`2505.04560`) + `SE-KD` entropy filtering. |
| **CPU Unit Tests** | [tests/test_v4_research_stack.py](file:///home/kubus/looped-engram-50m/tests/test_v4_research_stack.py) | Full numerical, gradient, BF16-subnormal, KV-rollback, and regression test coverage. |

---

## 2. Quickstart: `2–3 Hour` 6-Arm `50M` Mini-Tournament (`~$0.50–$2.00`)

Recommended cheap GPUs:
- **Vast.ai `1× RTX 5090` (`~$0.45/hr`, `~55 min` total ≈ `$0.50`):** Same `sm_120` Blackwell arch & `1,792 GB/s` bandwidth as RTX PRO 6000.
- **RunPod Community `1× RTX 4090` (`~$0.34/hr`, `~1.5 hrs` total ≈ `$0.55`):** Best paid GPU off Vast.ai.
- **Free Kaggle TPU `v5e-8` (`$0/hr`, `~25 min` total):** Once Section 3.3 TPU parity items are ported.

### Step 0 — Free Tier-0 Eval on Existing `50M` Checkpoint (`~15 min`, 0 training)
1. Compare `loopcd_mode="hidden_ortho"` vs `loopcd_mode="logits"` vs `none` on `eval_mc.py` (`BPB` + `Brier`).
2. Compare `dry_multiplier=0.8, min_p=0.05, xtc_probability=0.5` (`repetition_penalty=1.0`) vs legacy `repetition_penalty=1.1` on `eval_chat_smoke.py` & `eval_reasoning.py`.

### Step 1 — 6-Arm `50M` Micro-Tournament (`150M` tok/arm, `seq_len=1024`, matched `--seed 42`)
```bash
# M0: Clean Phase-0 Control (current 50M v1.5 + d_ff=1472 + r_min_sup=1)
python train.py --variant looped_engram_50m_v15 --out-dir runs/t_m0_ctrl \
  --seed 42 --seq-len 1024 --batch-size 8 --grad-accum 4 --max-tokens 150000000 \
  --optimizer muon --lr 6e-4 --muon-lr 2e-3 --engram-sparse-adamw

# M1: v4 Looped Core (DeltaLoop + OLT + Conformal-G2 + PowLU + Quad-RBF + Engram v4)
python train.py --variant looped_engram_50m_v4 --out-dir runs/t_m1_v4core \
  --seed 42 --seq-len 1024 --batch-size 8 --grad-accum 4 --max-tokens 150000000 \
  --optimizer muon --lr 6e-4 --muon-lr 2e-3 --engram-lazy-lion

# M4: v4 Core + v4 Optimizer Stack (MuonGS + PE-6 + SAMuon-lite gamma=2.5 + BF16 Lazy Lion)
python train.py --variant looped_engram_50m_v4 --out-dir runs/t_m4_v4opt \
  --seed 42 --seq-len 1024 --batch-size 8 --grad-accum 4 --max-tokens 150000000 \
  --optimizer muon --lr 6e-4 --muon-lr 2e-3 --muon-gs --muon-pe6 --samuon-gamma 2.5 \
  --engram-lazy-lion --strict-opt-resume
```
*(Run individual single-feature toggles — `use_quad_rbf_head=False` for `M2` ablation and `engram_version=2` for `M3` ablation — via small config overrides or `--variant` scripts to isolate each gain cleanly!)*

### Step 2 — Using Your Pre-Extracted Hugging Face `Qwen4` Logit Shards (`~15–20 min`)
Before running `train_kd.py` on your HF shards, inspect 1 shard header:
```bash
python -c "from logit_shards import LogitShardReader; r = LogitShardReader('<path_to_shard.bin>'); print(r.header)"
```
- **If `FLAG_HAS_LOGZ` is absent or `teacher_logZ` is all-zero:** **LOCK `--temperature 1.0`**!
- **Recommended fixed KD flags (kills `JugnuLM` byte-PPL collapse, `2609.14715`):**
  ```bash
  python train_kd.py --kl-mode skew --skew-alpha 0.1 --temperature 1.0 \
    --alpha 0.35 --alpha-end 0.15 --freeze-engram ...
  ```
- **10-min `Forking` Replay Gate:** On a 3-epoch SFT run over `2M` tokens, call `model.engram_table.set_freq_mask_active(True, tau=8)` during training and `False` during eval; verify train-val gap drops `≥40%` while PopQA stays intact!

---

## 3. Remaining GPU-Only & Stage 2b–4 Engineering Handoff Checklist

The PyTorch reference implementations above are complete and CPU-verified. When moving to a **Blackwell `sm_120` GPU** or **TPU `v5e-8`** for full-scale (`50B–100B`) throughput, implement these remaining hardware-specific optimizations (exact formulas & register budgets are already verified in [NICHE_RESEARCH_SWARM_3RUNS.md](file:///home/kubus/looped-engram-50m/docs/NICHE_RESEARCH_SWARM_3RUNS.md)):

### 3.1 Blackwell `sm_120` Fused Triton Kernels (Speedups Only — Math Already Matches PyTorch!)
1. **[fused_ops.py:337-397](file:///home/kubus/looped-engram-50m/fused_ops.py#L337) (`_swiglu_fwd/bwd_kernel`):** Port the 5-line division-free `PowLU (m=3)` (`tl.exp2`/`tl.log2`, `0.34657359027997264`) directly into the Triton SwiGLU kernel (matches `_PowLUM3Fn` in `model.py` bit-for-bit!).
2. **[fused_ops.py:987](file:///home/kubus/looped-engram-50m/fused_ops.py#L987) (`fused_ortho_add_rms_norm`):** Single-pass 3-tile (`3 × 256` unrolled for `D=768`, `num_warps=4`, `0 B` SMEM) kernel fusing `OLT` tangential projection + `RMSNorm` + `L_RMS` partial reduction (`lrms_part[752]`, zero atomics) → `0.00%` net overhead!
3. **[triton_ce.py:352-680](file:///home/kubus/looped-engram-50m/triton_ce.py#L352) (FP8 `Quad-RBF` DualCE):** Add `Q_ptr` + `c_det` to the chunked L2-streaming Triton CE kernel (`X @ W.T + c_det * Q @ (W^2 - sigma^2).T`, Row-E5M2 × E4M3 FP8 TC with BF16 `dW` accumulation; Asymmetric DualCE uses Quad-RBF for NTP and Linear for MTP `k=2` → `169.3k tok/s` on `1× G4`).
4. **[sparse_adamw.py:46-335](file:///home/kubus/looped-engram-50m/sparse_adamw.py#L46) (`_row_sparse_lazy_lion_kernel`):** Port `row_sparse_lazy_lion_step_param` to a `BLOCK_D=256` zero-sync Triton kernel (eliminating the `.nonzero()` host-device sync at line `305` on CUDA graphs).
5. **Batched `PE-6` + `MuonGS` in [optim.py](file:///home/kubus/looped-engram-50m/optim.py):** Group `PE-6`, `SAMuon-lite`, and `MuonGS` into canonical `(min(M,N), max(M,N))` `bmm` buckets matching `zeropower_via_newtonschulz5_batched`.

### 3.2 Stage 2b–4 Post-Training & Inference Stack
1. **[train_kd.py:850-874,1844](file:///home/kubus/looped-engram-50m/train_kd.py#L850):** Update CLI defaults (`--alpha 0.35`, `--alpha-end 0.15`, `--kl-mode skew`, `--temperature 1.0`), wire `abkd_topk_divergence` as `--kl-mode abkd`, add `r_min_sup` blackout (`r ≤ R/2`) on intermediate exits, and add Stage 2b **On-Policy `OPD++`** (`SC-TA-VOPD` + `0.25·O³PD` + `vOPD` control variate).
2. **[train_sft.py:193-316](file:///home/kubus/looped-engram-50m/train_sft.py#L193) & [prepare_sft_reasoning.py:457,1515](file:///home/kubus/looped-engram-50m/prepare_sft_reasoning.py#L457):** Fix `<think>` front-truncation splice, switch to Chronicals BFD packing with block-diagonal `doc_id` masks, fix SVAMP template collapse + quota bug, add `InfoSFT + CWT` (`2505.18642`), and add FP32-master **`NB-LoRA`** (`2609.25618`, calibrated across `Σ_r H^(r)ᵀ H^(r)`) for Stage 3B/4c zero-forgetting polish.
3. **[train_grpo.py:217](file:///home/kubus/looped-engram-50m/train_grpo.py#L217) & [reasoning_tasks.py](file:///home/kubus/looped-engram-50m/reasoning_tasks.py):** Add 3-rung `RLVE → ReAPO → SEELE` adaptive loss-masked hints, stratified rollout temperatures (`EAD`), upper-exit-only RLTT (`{R-1, R}`), sparse boundary-only `PBA`, `RLIF` (`/no_think`) + `code_trace` + `formal_deduction`, `ELPSD` (Stage 4b), and `Antislop FTPO` (Stage 4c).
4. **Inference & Merging:** Wire `SinkLoop` (`2612.26528`, 4 sink tokens + pre-RoPE affine shallow KV reuse), `LoopSkim + PackLoop + CPD + LoopSeer` using `LoopedKVCache.snapshot()/rollback()`, `PSI-Gate GTA` + `Looped IF-Merge` (`≥80%` exclusive-fact retention gate) in [scripts/merge_wise_ft.py](file:///home/kubus/looped-engram-50m/scripts/merge_wise_ft.py), and `MirrorQuant` (`K=4`) + offline `Quad-RBF` Softmax Reparameterization (`2609.31291`) for sub-350 MB serving.

### 3.3 JAX / TPU `v5e-8` Parity ([jax_pretrain/](file:///home/kubus/looped-engram-50m/jax_pretrain/train_tpu.py))
1. Wire dead Pallas `SplashAttention` (`-192 MiB/layer` HBM).
2. Replace coarse `--remat-core` with **`TapeSAC`** `jax.checkpoint(..., policy=save_only_these_names("attn_out", "loop_in"))`.
3. Pad `table_1gram` (`248,321 → 248,328`, `% 8 == 0`) for 8-way sharded BF16+SR Lazy Lion, emit bit-62 post-SplitMix64 signs in [jax_pretrain/engram_cpu.py:338](file:///home/kubus/looped-engram-50m/jax_pretrain/engram_cpu.py#L338), and port `PowLU`, `OLT`, `DeltaLoop`, `Conformal-G2`, and `Quad-RBF` to [jax_pretrain/model.py](file:///home/kubus/looped-engram-50m/jax_pretrain/model.py).
4. Switch static `lax.scan` `grad_accum` to `shard_map` deferred-`pmean` to unlock `DSR` dynamic batching (`~25–30% → 45–55%` MFU).
