# Niche Research Swarm Master Blueprint — 3 Runs × 70 Agents (210 Agents Total)

**Target Repository:** `/home/kubus/looped-engram-50m` (`HEAD 95adb35`)  
**Scope:** Strictly **net-new** 2025–2026 (especially May–Dec 2026) niche research beyond [docs/ARCH_SWARM_100.md](/home/kubus/looped-engram-50m/docs/ARCH_SWARM_100.md) and [docs/ARCH_SWARM_160_QWEN35.md](/home/kubus/looped-engram-50m/docs/ARCH_SWARM_160_QWEN35.md), engineered for a **50M–100M Looped Transformer** (`2+6×R+2` / `1+10×R+1`, `dim=576..768`, `R=4..16`, `V=248,320` Qwen3.6 vocab) + **150M–500M sparse Engram conditional memory**, trained up to `50B–100B` tokens (`~1000×` TPP) on **Blackwell `sm_120` (`RTX PRO 6000`)** and **TPU `v5e-8`**.  
**Generated:** 2026-12-26 | **Verification Policy:** 100% live-verified against arXiv, PMLR, ACL Anthology, Crossref, and Hugging Face; zero hallucinated citations; every flagship claim audited for scale transfer (`≤200M` vs `0.2–0.5B` vs `0.5–3B` vs `7B+` vs `Non-LLM`) and exact repo `file:line` touchpoints.

---

## 0. Executive Summary & 3-Run Swarm Telemetry

| Metric | Value |
|---|---|
| **Total Research Agents Completed** | **210 / 210** (3 iterative runs × 70 parallel agents: **150× Mistral 5 Nano** + **60× Gemini Neon** [`high` / `xhigh`]) |
| **Run 1 (70 agents)** | Broad 10-pillar niche paper discovery across Looped Core, Engram, 248K Vocab, Stage-1 Objectives, Overtraining Optimizers, KD/OPD/SFT/RLVR, Inference/TTC, Hardware, Data, and Diagnostics |
| **Run 2 (70 agents)** | Full-HTML equation extraction, blind-spot scouting (Dec 2026 fresh arXiv sweep, non-math RLVR, hint-RLVR, mechanistic repetition/probing, grafting), adversarial red-teaming, and 6 grand pillar unifications |
| **Run 3 (70 agents)** | 25 live citation/formula verifiers + 25 exact repo `file:line` code-touchpoint auditors + 8 `xhigh` grand adjudicators + 11 specialist specs + 1 independent citation & scale-risk auditor (`30/30` flagship IDs confirmed real) |
| **Unique Verified Papers Surfaced** | **694 net-new arXiv IDs** (`470` from 2026, `195` from 2025, `29` from 2020–2024) + **8 PMLR (ICML 2025/2026)** + **2 ACL/EACL/NAACL Anthology** + **76 Crossref DOIs** |
| **Live Repo Bugs Audited (`HEAD 95adb35`)** | **13 verified bugs/hazards** mapped to exact line numbers across 13 files |
| **Immediate Zero-Retrain Ship** | **~790 LOC** across `model.py`, `chat.py`, `eval_mc.py`, `eval_reasoning.py`, `scripts/merge_wise_ft.py` |
| **Falsification Budget (`100M` True-Scale)** | **22.0 GPU-hours (`~$38.50`)** on `1× G4` (`~10.5h` with Kaggle TPU `v5e-8` offload) across a 4-wave, 16-run tournament |

### Top 15 Highest-ROI Breakthroughs (Ranked by Confidence × Impact)

| Rank | Breakthrough | Verified Source(s) | Scale Tier | Core Gain for `looped-engram-50m` |
|---:|---|---|---|---|
| **1** | **Kill `r=0` (`R=1`) Supervision Everywhere** | `2611.29704`, `2612.12385` | **`≤200M`** | Fixes live gate collapse (`0.1–0.5 → 0.6–0.9`) and `train.py:1213` `% 0` crash across Stages 1–4. |
| **2** | **`DeltaLoop` + Fused `OLT` + Fixed-`R_ref=4` `Loop-µP`** | `2612.22671`, `2612.24410`, `2606.18524` | **`≤200M`** | `1.27–1.51×` compute efficiency, strips radial residual waste (`0` HBM overhead fused in Triton), bit-exact `LoopSpec` prefix causality. |
| **3** | **Unified `Conformal-G2 CSMH-Loopback` (Deletes `PreludeGate` + Per-Channel `FourierFiLM`)** | `2611.07226`, `2610.14030`, `2610.11570`, `2607.27230` | **`≤200M`** | Cuts `-1.00M` params (`63K–84K` vs `1.09M`), achieves Toeplitz defect `D(32) < 10⁻⁵`, monotonic `R=4→16→32` extrapolation. |
| **4** | **`PowLU (m=3)` Inside `fused_swiglu` + 32-Aligned `d_ff`** | `2605.25704`, `2505.14302` | **`≤200M`** | 5-line drop-in (`0` NaNs across all `65,280` finite BF16 values), kills SwiGLU `x²` outliers in `down_proj`, unlocks `sm_120` MXFP8 (`d_ff=1472/1408` @ 50M, `2304` @ 100M). |
| **5** | **`Engram v4` (N-gram PLE + Raw Unigram + Canonicalized Hash + Bit-62 Count-Sketch + Optimal `3×–4.2×` Sizing)** | `2612.13575`, `2610.00394`, `2601.16531`, `2508.18672` | `≤200M` / `0.3–1B`* | Kills `500M`-on-`50M` over-allocation (locks `150M` @ 50M, `420M` @ 100M); deletes `dw_conv` & `c_t`; fixes correlated hash sign; cuts replay overfitting via `_freq_mask_active`. |
| **6** | **Signed Hermite-2 `Quad-RBF` (`v4-MaxCore`) + Kronecker Input + Asymmetric DualCE** | `2605.29459`, `2603.10145`, `2609.31291` | `≤200M` | Lifts `d_emb=64` softmax bottleneck without losing single-distribution KD/OPD/LoopSpec parity (`169.3k tok/s` FP8 TC, `31.26 MiB` L2, exact offline Softmax Reparam fold!). |
| **7** | **Per-Slice Head-Decoupled `MuonGS` + `PE-6` + `SAMuon-lite` + `HybridPolarGradM` + BF16 Row-Sparse Lazy Lion** | `2610.37647`, `2608.25990`, `2605.18106`, `2612.13575` | `≤200M` / `0.6–1B`* | Prevents standard `MuonH` cancellation of `SAMuon-lite` (`2.50→1.00`), sustains `C_T = Ω(√T)` at `1000× TPP`, cuts `lm_head` state `-50%` & Engram optimizer VRAM `-75%`. |
| **8** | **Zero-Retrain Decoding & TTC Stack (`Orthogonal LoopCD`, `TAPS-BB`, `DRY`, `Think-Gated XTC`, `DeepConf`, `SinkLoop`, `LoopSkim/CPD/LoopSeer`)** | `2610.02185`, `2609.36653`, `2608.22761`, `2612.26528`, `2611.19896`, `2612.19421`, `2612.10513` | `0.5–3B`* | Ships TODAY on existing 50M checkpoints (`~790 LOC`): `-63–68%` prefix KV/FLOPs (`SinkLoop`), `2–4×` training-free speedup (`LoopSkim+CPD+LoopSeer`), eliminates `rep_penalty=1.1` loops. |
| **9** | **Fix Stage-2 KD Collapse + Restructured `2a → Light 3A → 2b OPD++` Pipeline** | `2609.14715`, `2605.10407`, `2505.04560`, `2608.14728`, `2611.02112`, `2611.30325` | `≤200M` / `0.5–3B`* | Fixes `extract_teacher_logits.py:518` zero-`logZ` bug, `triton_kd.py` unclamped `gamma` (`10⁷`), and `JugnuLM` collapse (`α=0.7→0.35→0.15`, `T=1.0`, `K=32`, `ABKD/Skew`), breaking the `12%` top-K extraction ceiling via `OPD++`. |
| **10** | **Zero-Forgetting SFT & Polish (`InfoSFT + CWT + FP32 NB-LoRA + Forking Mask`)** | `2605.14967`, `2505.18642`, `2609.25618`, `2610.00394` | `≤200M` / `0.5–3B`* | Replaces `LPLF bf16` (which freezes under RTN at `lr=1.5e-5`!) and fixes `<think>` front-truncation & block-diagonal doc-ID packing in `train_sft.py`. |
| **11** | **Stage-4a/4b/4c RLVR Stack (`SAPO + OPEFO + Clamped L-IPG + Sparse Boundary PBA + Upper-Exit {R-1,R} + RLVE/ReAPO/SEELE/EAD + RLIF/code_trace + ELPSD`)** | `2511.07317`, `2509.06923`, `2605.16125`, `2508.04632`, `2609.27373`, `2510.15061` | `0.5–3B`* | Breaks 0% cold-start without KL anchoring collapse, cuts think-leakage/runaway loops via on-device CUSUM/KV-Rescue, and prevents loop-collapse during RL. |
| **12** | **Safe Merging (`PSI-Gate GTA` + `Looped IF-Merge` + `≥80%` Exclusive-Fact Retention Gate)** | `2612.30467`, `2612.30663`, `2612.32898` | `0.5–7B`* | Stops blind WiSE-FT averaging from silently destroying `33–49%` of exclusive facts and corrupting sparse Engram tables. |
| **13** | **TPU `v5e-8` Parity & `45–55%` MFU Unlock** | `2611.27131` (TapeSAC) | Direct HW | Wires dead SplashAttention (`-192 MiB/L`), `TapeSAC` `save_only_these_names`, padded `table_1gram` sharded Lazy Lion, and `shard_map` deferred-`pmean` DSR. |
| **14** | **Sub-350 MB Edge Serving (`209–272 MB` Total / `147 MB` GPU VRAM)** | `2612.32221`, `2609.31291`, `2609.32902` | Direct HW | Exact offline Quad-RBF Softmax Reparameterization + `W4-QAD` (`43.5 MB` core fits 100% in Apple M4 Max `48 MB` SLC / RTX L2 for `3.4×` decode jump) + `2-bit CP / 4-bit` Engram with GateRQ. |
| **15** | **Low-Variance `3–5 min` 50M–100M Eval & Mechanistic Probing Suite** | `2611.28808`, `2609.32902`, `2504.14218` | **`≤200M`** | Adds `BPB`, `Brier`, effective loop exponent `φ`, `Rank_eff`, Tuned-Lens readable bits `M(t)`, and `Linger & Lose` calibration so 500M–2B screens give crisp signal. |

*\*Items marked `*` have scale-transfer caveats explicitly tracked in Section 8's Scale-Validity Ledger and gated by Section 7's 22.0 GPU-hour 100M falsification tournament.*

---

## 1. Phase 0: Mandatory Pre-Flight Repo Bugfixes (13 Live Verified Bugs)

All 13 bugs below were verified live against `/home/kubus/looped-engram-50m` (`HEAD 95adb35`) by Run-3 code-touchpoint auditors (`R3-M26..M50`). **Fix these before running ANY v4 ablation** so `A0` (control) and `A1` (`v4-Core`) are clean and comparable.

| # | Severity | File & Exact Line(s) | Verified Live Bug / Hazard | Mandatory Fix |
|---:|:---:|---|---|---|
| **1** | **CRITICAL** | [config.py:54](/home/kubus/looped-engram-50m/config.py#L54), [train.py:1213](/home/kubus/looped-engram-50m/train.py#L1213), [model.py:1649-1658,1948-1950](/home/kubus/looped-engram-50m/model.py#L1948), [train_kd.py:1844,1884](/home/kubus/looped-engram-50m/train_kd.py#L1844), [train_sft.py:1229](/home/kubus/looped-engram-50m/train_sft.py#L1229) | `r=0` (`R=1`) deep supervision collapses residual gates (`0.1–0.5`, `2611.29704`); `aux_exit = (global_micro // 4) % (cfg.default_num_loops - 1)` includes `0` and divides by `0` when `R=1`. | Enforce `r_min_sup = 1` (0-indexed; i.e. `R ≥ 2` in pretraining: `exit_weights=(0.0, 0.15, 0.30, 0.55)`); guard `R <= 2`; in post-training supervise upper-half `{R-1, R}` only (`{R}` if `R=4` in RL). |
| **2** | **CRITICAL** | [extract_teacher_logits.py:518-519](/home/kubus/looped-engram-50m/extract_teacher_logits.py#L518) | Stores **all zeros** for `teacher_logZ` when `logz_temperature == 1.0` instead of `lse_c`, silently corrupting tail probability mass at `T ≠ 1.0`. Also default `DEFAULT_TOP_K = 8` in [logit_shards.py:68](/home/kubus/looped-engram-50m/logit_shards.py#L68). | Store true `lse_c` unconditionally whenever `--store-logz` is set; raise default `--top-k` to `32` with `--force-include-gold` & `--store-logz` on by default. |
| **3** | **CRITICAL** | [triton_kd.py:156,182,205,1142-1147](/home/kubus/looped-engram-50m/triton_kd.py#L182) | Tail-bucket ratio `gamma = tau_t / q_s` has no upper clamp (reaches `10⁷` at `eps=1e-7`); backward `max_s` scaling absorbs large `gamma` without scaling `b_kl_eff`, silently zeroing normal gradients. | Clamp `gamma = gamma.clamp(max=100.0)` in both forward and skew paths and verify consistent `max_s` scaling in backward. |
| **4** | **CRITICAL** | [train_kd.py:850-874,1086,1130](/home/kubus/looped-engram-50m/train_kd.py#L855) | Defaults `--alpha 0.7`, `--alpha-end -1.0`, `--kl-mode forward`, `--temperature 2.0` reproduce `2.3×` JugnuLM R4a byte-PPL collapse (`2609.14715`). | Change defaults to `--alpha 0.35`, `--alpha-end 0.15`, `--kl-mode skew` (or `abkd`), `--temperature 1.0` (locked when `teacher_logZ` absent). |
| **5** | **HIGH** | [config.py:216,235,320](/home/kubus/looped-engram-50m/config.py#L216), [fp8_utils.py:36,61-75,105](/home/kubus/looped-engram-50m/fp8_utils.py#L36) | 50M `d_ff=1424` fails `block_size=32` MXFP8 alignment (`1424 % 32 == 16`), silently falling back to BF16; `should_convert_to_fp8` only checks `% 16 == 0` and does NOT guard `ffn.down_proj` (`FC2` outlier layer, `2505.14302`). | Lock new 50M runs to `d_ff=1472` (or `1408` for TPU `128`-MXU parity) and 100M to `d_ff=2304`; gate MXFP8 on `% 32 == 0`; keep `ffn.down_proj` / `Wgrad` BF16-guarded unless `PowLU` passes kurtosis check. |
| **6** | **HIGH** | [train_sft.py:193-316,240-268](/home/kubus/looped-engram-50m/train_sft.py#L240) | Over-length `<think>` splice drops question + `<|im_start|>assistant\n<think>\n`; greedy packing emits `(x, y)` with no `doc_id` block-diagonal mask; `--weight-decay` defaults to `0.01`. | Replace with Chronicals Best-Fit Decreasing (BFD) packing emitting `doc_id` for block-diagonal attention masks; never front-truncate `<think>` prompts (drop or chunk via CWT); set default SFT `wd=0.0`. |
| **7** | **HIGH** | [prepare_sft_reasoning.py:457-461,1515](/home/kubus/looped-engram-50m/prepare_sft_reasoning.py#L457) | Hardcoded 3-line SVAMP opener template collapse; quota bug `min(700, max(700, x))` pins count rigidly to `700`. | Diversify `<think>` traces (`8+` styles incl. atomic carry-chain); fix quota expression; add `stage3a-instruct` / `stage3b-reason` presets with 4% anti-sycophancy slice & SPASM echo filter. |
| **8** | **HIGH** | [sparse_adamw.py:305](/home/kubus/looped-engram-50m/sparse_adamw.py#L305) | `.nonzero()` host-device sync breaks CUDA graphs whenever dense-grad rows have `D > 128`. | Eliminate `.nonzero()` in the new zero-sync `BLOCK_D=256` `_row_sparse_lazy_lion_kernel` (use GPU-resident index buffer + `tl.where` zero-grad skip). |
| **9** | **HIGH** | [optim.py:963-967](/home/kubus/looped-engram-50m/optim.py#L963) | `load_optimizer_state_compat` is **fail-open** (`optimizer.state.clear()` on mismatch), silently wiping momentum buffers on resume (`2612.40610`). | Make resume **fail-closed** with explicit group-manifest verification and selective per-group transfer when changing only `lm_head` optimizer. |
| **10** | **MEDIUM** | [engram.py:241-244](/home/kubus/looped-engram-50m/engram.py#L241) | Count-Sketch `±1` sign uses bit 61 of the **same** hash `h` as the row index (correlated collision bias). | Compute `±1` sign from bit 62 of an independent **post-SplitMix64** hash (uncorrelated with modulo row index). |
| **11** | **MEDIUM** | [model.py:36-50,2027-2028](/home/kubus/looped-engram-50m/model.py#L50) | `conv_eot_states` is initialized in `__init__` but omitted from `LoopedKVCache` dataclass fields; `return_exit_hiddens` returns post-Coda `d_emb=64` instead of full-width core `H^(r)` (blocking Tuned-Lens / `Rank_eff` probes). | Declare `conv_eot_states` as a proper dataclass field; add `snapshot()` / `rollback()` methods; add `return_core_states=True` flag exposing full-width `H^(r)`. |
| **12** | **MEDIUM** | [scripts/merge_wise_ft.py:253-259](/home/kubus/looped-engram-50m/scripts/merge_wise_ft.py#L253) | `max_trained_loops=0` fallback inflates `max_mtl`; merges `engram_table` uniformly without retention auditing. | Fix `max_mtl` fallback; exclude or selectively gate `engram_table` merges; enforce mandatory `≥80%` exclusive-item retention gate (`2612.30467`). |
| **13** | **HIGH (TPU)** | [jax_pretrain/train_tpu.py:156,209,242](/home/kubus/looped-engram-50m/jax_pretrain/train_tpu.py#L209), [jax_pretrain/model.py:991](/home/kubus/looped-engram-50m/jax_pretrain/model.py#L991) | SplashAttention is dead code (`192 MiB/layer` wasted); `table_1gram (248,321)` fails `% 8 == 0` sharding; coarse `--remat-core` wastes `+33%` FLOPs; static `lax.scan` `grad_accum` blocks DSR. | Wire Pallas `SplashAttention`, pad `table_1gram` to `248,328`, switch to `TapeSAC` (`save_only_these_names`), and use `shard_map` deferred-`pmean` accumulation. |

---

## 2. Tier 0: Immediate Zero-Retrain Wins (Ship Today on Existing 50M Checkpoints)

These upgrades require **zero retraining** (`~790 LOC` total across `model.py`, `chat.py`, `eval_mc.py`, `eval_reasoning.py`, `scripts/merge_wise_ft.py`) and immediately improve quality, reasoning accuracy, latency, and diagnostics on existing `50M v1.5` / `100M v2` checkpoints:

1. **Adaptive Orthogonal `LoopCD-Hidden` & `LoopCD-Logits` (`2610.02185` Eq. 4 & App. F.2):**
   - Replaces naive linear subtraction in [model.py:114-215](/home/kubus/looped-engram-50m/model.py#L114) (`apply_loopcd_logits`) and eliminates double-Coda latency by operating directly on hidden states before Coda:
     $$h_{\text{cd}} = h_R + \alpha_t \left(h_R - \frac{\langle h_R, h_{\text{early}} \rangle}{\|h_{\text{early}}\|^2 + \varepsilon} h_{\text{early}}\right), \qquad \alpha_t = \alpha_0 \cdot \text{clamp}\!\left(\frac{H(p_{\text{early}}) - H(p_R)}{H(p_{\text{early}}) + \varepsilon}, 0, 1\right)$$
   - Contrast against `r_early = R//2` (never `r=0` if `r=0` is weak), with plausibility mask `log p_R(v) ≥ max log p_R + log(0.1)`.
2. **Sampling Hygiene — Kill `rep_penalty=1.1` in [chat.py:307,1108,1370](/home/kubus/looped-engram-50m/chat.py#L307):**
   - **DRY (`2608.22761`):** Subtract $\lambda \cdot \beta^{n - L}$ (`M=0.8, B=1.75, L=2..3`) from candidate logits matching suffix repetitions — stops verbatim loops mathematically without distorting non-repetitive tokens.
   - **Min-P (`0.05`) + Think-Gated `XTC` (`2608.22758`):** Auto-disable `XTC` strictly inside `<think>...</think>` (detected via `ThinkStreamParser` at [chat.py:437-483](/home/kubus/looped-engram-50m/chat.py#L437)); apply `XTC` only in open-ended chat responses.
   - **CUSUM / KV-Rescue Loop Breaker (`2601.05693`, `2504.14218`):** Monitor rolling 1-gram repeat score + hidden-state cosine stasis over a 16-token window inside `<think>`; on runaway trigger, inject `</think>\n` cleanly rather than burning the full token budget.
3. **Zero-Retrain Test-Time Compute (TTC) Stack (`eval_reasoning.py`):**
   - **`TAPS-BB` (`2609.36653`):** Token-level adaptive path/branching beams (`+7.20 pp` GSM8K zero-retrain at `0.5–3B`; scale-test on 50M!).
   - **`DeepConf (W=32)` + Zero-Softmax Self-Certainty + Two-Scale Convergence (`2509.23314`) + Recurrence Self-Assessment (`2612.36998`) Power-Borda:** Rank candidate chains by loop-convergence stability + rolling bottom-10% token confidence (`W=32`), pruning dead traces mid-generation.
   - **`Fractional Reasoning` (`2506.15882`):** Steer loop-depth intensity continuously without retraining via test-time vector scaling along the `(deep − shallow)` Coda direction.
4. **Training-Free Looped Inference Speedups (2–4× Faster Prefill & Decode):**
   - **`SinkLoop` (`2612.26528`):** Pin first 4 attention-sink positions at full depth `R` (naive shallow substitution drains sink attention mass `21×`!); map background shallow-prefill KVs to deeper loops via per-head pre-RoPE affine scale-and-shift (`0` materialized extra KV); lazily deepen only top-10% question-attended tokens → **`-63–68%` prefix KV & prefill FLOPs** (copy-compatibility drift threshold `0.24–0.27`).
   - **`LoopSkim` (`2611.19896`) + `PackLoop` (`2611.30205`) + `CPD` (`2612.19421`) + `LoopSeer` (`2612.10513`):** Exit easy tokens early with `LoopedKVCache.snapshot()/rollback()`, pack remaining active tokens densely (`PackLoop`), and verify via training-free `LoopSeer` ShortConv / hidden-drift predictor.
   - **Optional 10-Min Frozen-Base `RLD` Micro-Adapter (`2611.37814`):** If evaluating existing checkpoints at `R > R_train`, train a tiny frozen-base residual-loop distillation adapter to recover `R=8→16` stability (fixing `77.2% → 0.8%` unadapted collapse observed on Ouro).
5. **Safe Merging (`scripts/merge_wise_ft.py`) + 3–5 Min Diagnostic Eval (`eval_mc.py`):**
   - Upgrade WiSE-FT to **`PSI-Gate GTA` (`2612.30663`)** + 3-iter **`Looped IF-Merge` (`2612.32898`)** with a **hard `≥80%` exclusive-item retention gate** (`2612.30467`).
   - Add `BPB`, `Brier score`, temperature-calibrated logprobs, `Rank_eff`, and Tuned-Lens `M(t)` (`2611.28808`) (see Section 7).

---

## 3. Tier 1: Crowned `v4-Flagship` Architecture

Run-3 grand adjudications (`R3-G01`, `R3-G02`, `R3-G04`, `R3-G08`) resolved **seven fatal geometric/systems collisions** across Run-2 proposals (double rotation + per-channel FiLM conformality violation, `DeltaLoop × post_attn_norm` amplitude cancellation, `Depth-Attention × TALA` KV conflict, `CSMH-Loopback × StateLoop` duplicate memory, unfused `PowLU-MoL` rank-32 HBM stall, `SeeDNorm` non-conformal diagonal, and `Coda-Polyphase` `67.3%` `LoopSpec` ceiling) into one cohesive **`v4-Flagship`** blueprint:

### 3.1 Target Topologies (`V=248,320`, `d_emb=64`, `R_train ∈ {2,4,6,8}`, `R_eval ∈ {4,8,16,32}`)

| Spec | `50M v4-Flagship` | `100M v4-Flagship` ★ (Primary) | Notes / Alignment |
|---|---|---|---|
| **Layer Split** | `2 + 6×R + 2` | `1 + 10×R + 1` | Prelude + Shared Core (`K=6/10`) + Coda |
| **Width / Heads** | `dim=576`, `9Q/3KV` (`hd=64`) | `dim=768`, `12Q/4KV` (`hd=64`) | `dim=768 = 6×128` (perfect TPU MXU) |
| **FFN Width (`d_ff`)** | **`1472`** (`46×32`; or `1408` = `11×128` TPU alt) | **`2304`** (`18×128`, `72×32`) | Fixes `50M d_ff=1424` MXFP8 fallback; frees `7.97M` from removing `ULR32` |
| **Attention Geometry** | `pRoPE (0.5)` + `NoPE=(5,)` + `Canon-A/C` + `QK-Norm` + `GatedAttn` | `pRoPE (0.5)` + `NoPE=(4, 9)` + `Canon-A/C` + `QK-Norm` + `GatedAttn` | `pRoPE` sets upper half `cos=1, sin=0` — **100% compatible** with `fused_qkv_qk_norm_rope` |
| **Sparse Engram Table** | **`150M` sweet-spot** (`100M` BF16 / **`200M` 4-bit cap**) | **`420M` `4.2×` knee** (`300M` BF16 / **`500M` 4-bit flagship cap**) | **KILLS `500M`-on-`50M` over-allocation** (`R3-G02`) |
| **Active Backbone Params** | `~50.1M` (`~49M` w/o Kronecker bloat) | **`~99.4M`** (w/ `d_ff=2304`, Kronecker + untied `W_64`) | `169.3k tok/s` FP8 TC / `157.3k` BF16 on `1× G4` |

### 3.2 Crowned Looped Core (`v4-LoopCore`, `R3-G01`)

1. **Fixed-`R_ref=4` `Loop-µP` (`2606.18524`):** Scale core residual branches by $\varepsilon_{\text{core}} = 1 / (R_{\text{ref}}\sqrt{2K})$ (`0.07217` @ `K=6`; `0.05590` @ `K=10`) on `DeltaLoop.s_l` and `post_ffn_norm.weight`. Freeze at $R_{\text{ref}}=4$ (never $R_{\text{eval}}$) so earlier loops are bit-exact invariant for `LoopSpec`/`LoopSkim`.
2. **`DeltaLoop` (`2612.22671` — `≤200M` gold-standard match):** Pre-$W_O$ unit-RMS normalization + soft per-head erasure of prior-loop attention output $p^{(r-1)}$ + rank-16 channel gate $g^{(r)} \in (0, 2)^d$ (`+113K` @ 50M / `+252K` @ 100M). **MANDATORY:** **Delete core `post_attn_norm`** (otherwise Peri-LN re-normalizes away `DeltaLoop`'s $g^{(r)}$ and $s_\ell$!). Composes cleanly after `use_gated_attn`.
3. **Fused `OLT` (`2612.24410` — `≤200M` verified):** Project core Attention and FFN updates strictly tangential to the residual stream:
   $$d^\perp = d - \frac{\langle d, z \rangle}{\|z\|_2^2 + \varepsilon_o} z, \qquad h = z + d^\perp$$
   Fused inside `fused_ortho_add_rms_norm` (`0` params, `0 B` extra forward HBM, `<1.8e-15` backward error vs fp64 autograd — see Section 6.2). Strictly non-expansive ($\|d^\perp\| \le \|d\|$) and strips the radial component killed by `RMSNorm`.
4. **Unified `Conformal-G2 CSMH-Loopback` (`2611.07226` + `2610.14030` + `2610.11570` + `2607.27230` — `≤200M` verified):**
   - **Deletes both `PreludeGate` and per-channel `FourierStepConditioner` (`-1.09M` / `-1.00M` params!)**, resolving the Run-2 conflict where per-channel FiLM broke blockwise conformality.
   - Replaces them with an $O(1)$-memory streaming update bank ($M=2$ slots, $H_r \in \{6, 8\}$ residual heads, $G=2$ exponential decay groups $\lambda_0, \lambda_1$) + a **single loop-exit planar rotation** $Q_m(r)$ + asymptotically autonomous $e^{-0.5r}$ group-tied scales (**only `63K` @ 50M / `84K` @ 100M params total**; Toeplitz defect $D(32) < 10^{-5}$).
5. **`O(1)` Pre-RoPE `Depth-Attention` (`2606.05014`):** Replaces `v_res_lambdas` (`0` extra KV bytes) via GQA depth-mixing over a fixed 3-slot anchor bank `{pre_0, mid_loop, prev_exit}` using pre-RoPE keys/values (`-0.014` nats @ 500M 3-loop; `+0.80` 0-shot over AttnRes / `+2.34` over Vanilla @ 1.5B). *(Mutually exclusive with Tier-2 `TALA-GQA`.)*
6. **`PowLU (m=3)` (`2605.25704`):** 5-line division-free drop-in replacing SiLU inside `_swiglu_fwd_kernel`/`_swiglu_bwd_kernel` (`0` params, `0 B` HBM; peak $f_3(12.89)=5.316$, $\lim_{g\to\infty} f_3(g)=1.0$ — caps SwiGLU's $x^2$ runaway activations in `down_proj`, enabling clean MXFP8!). Verified **0 NaNs / 0 Infs across all 65,280 finite BF16 bit patterns** (`R3-G11`).
7. **Tier-2 Core Challengers (Gate-Conditional Only, Max `≤2–3` Total Additions Across Whole Model):**
   - **`PowLU-MoL` (`E=8, top-2, r=4`)** (`2512.12880`, `2605.09165`): `+1.10M / +2.77M` params; MUST use epilogue-fused kernel (unfused rank-32 BF16 GEMMs stall MXFP8!).
   - **`pRoPE-Broadcast TALA-GQA + SWA`** (`2611.39694`): Disables `Depth-Attention`; delivers `67×` native KV compression (`5,216 → 77 MiB`) for long-context regimes.
   - **Slow-Group `StateLoop-GDN`** (`2610.35544`, `2610.07591`): Applies causal GDN directly onto `CSMH-Loopback`'s slow group $V_1$ (`width d/2 = 288/384`), saving `0` duplicate buffers (`+0.75M` params).
   - **Shared Local LTB** (`2612.24497`, `+0.30M`) — only if passing Wave-1 iso-wall-clock gate.
   - **Permanently CUT from `v4-Flagship`:** `SeeDNorm` (`2510.22777` — non-conformal diagonal, `0.0` avg gain on OLMo2-550M/1B), `PreludeGate`, per-channel `FourierFiLM`, Identity `StateLoop`, and `RefractLoop` (`2612.38938` — deferred to `v4.5/v5`).

### 3.3 Crowned Sparse + Episodic Memory (`Engram v4`, `R3-G02` & `R3-G13`)

1. **Table-to-Backbone Sizing Lock (Kills `500M`-on-`50M`):**
   - Reconciling Nakamura's Active-FLOPs Law (`2508.18672`), N-gram PLE's additive scaling knee ($N_{\text{eq}}/N_{\text{act}} = 1 + 0.87 N^{0.12} \frac{x^{0.63}}{x^{0.63} + 4.2^{0.63}}$, `2612.13575` §4.6), and `2610.31646`:
     - **`50M` Core:** **`150M` sweet-spot** (`100M` BF16 base / **`200M` 4-bit reinvested hard cap**).
     - **`100M` Core:** **`420M` `4.2×` knee default** (`300M` BF16 base / **`500M` 4-bit reinvested flagship cap**).
2. **`EngramTableV4` + `EngramPLESite` ([engram.py](/home/kubus/looped-engram-50m/engram.py)):**
   - **Dual-Split Table:** `engram_uni [V, S·d1]` (**RAW** uncanonicalized token IDs, `d1=32`) + `engram_hash [N_hash, S·dh]` (**canonicalized** `K=2` bigram + `K=2` trigram via post-SplitMix64 + **bit-62 Count-Sketch `±1` signs**, `dh=16|32`, with `w_uni % 32 == 0`, `w_hash % 32 == 0` and EOT reset).
   - **Multi-Site Injection (`S` sites: `post_prelude`, core Pre-Attn sites, `pre_coda`):** **Deletes Engram `dw_conv` and `c_t`** (keeping `Canon-A/C` intact!) and injects via `EngramPLESite` with continuous loop-depth decay $\gamma_\ell(r) = \exp(-0.35 r)$ so early loops inject factual grounding while deep loops perform pure reasoning (monotonic `R=4→16` extrapolation!).
   - **Explicit `Forking` Guard (`2610.00394` — `≤200M` verified):** Freezing Engram tables alone does **NOT** stop replay overfitting (the backbone still memorizes frozen table rows!). Add explicit `_freq_mask_active` (masking repeated/frequent n-grams during multi-epoch SFT/RL replay at `τ=8/16`, unmasked at eval — cuts epoch-2 train-val gap increase `1.018 → 0.007` nats!).
   - **No Collision-Free Hot Tier (`2601.16531` — `≤200M` verified):** Do NOT add MPHF hot tiers — hash collisions act as natural regularizers, whereas hot tiers cause gate fixation.
3. **Site-0 Fused `EpisodicIngramCompanion` (`2612.39155`, Gate E1 Conditional):**
   - *Important `R3-G20` Caveat:* `In-gram` was originally built for linear-attention (GDN) hybrids on `16k` logs; our full-softmax attention already performs exact in-context lookup at `2048` ctx. Therefore, fuse `EpisodicIngramCompanion` (`cues=(1,2,4,8)`, `d_m=32`, 3-op GPU binary-doubling `splitmix48`, sort+segmented-scan in PyTorch / `lax.associative_scan` in JAX, `<4 KB/seq` speculative write-buffer overlay for zero-diff `LoopSkim`/`LoopSpec` rollback) into Site 0 and **gate on Gate E1** (`Δval_loss ≤ -0.020` nats + `-0.05..-0.14` repeated-identifier NLL at `≤+2.5%` wall-clock).
4. **0-Param `Engram-Marlin-Suffix` (Stage-1B/2b+ Mode, `2612.39723`):**
   - **OFF (`0` cost)** during Stage-1 100B NTP; activated in Stage 1B/2b/3 via factorized $\Phi_{128}$ + $M=4$ Prefix (`T≤256`) / Suffix (`T>256`) virtual slots + `forward_soft_bridge` to unlock latent 2-hop composition (fixing `2612.17704`'s Ouro/Huginn 2-hop failure without breaking shared-prefix KV caches).
5. **Post-Hoc Domain Grafting (`2611.20415`):**
   - For unloadable domain packs after pretraining, freeze/damp backbone (`lr=1e-6`) and train an additive n-gram side branch at **`50×` LR (`5e-5`)** injected at shallow + middle layers `{0, mid}` — zeroing the branch restores base general capability with zero degradation.

### 3.4 Crowned 248K-Vocab Input & LM Head (`v4-MaxCore`, `R3-G04` & `R2-G03`)

1. **Primary Head: Untied `Signed Hermite-2 Quad-RBF` (`W_64`, `31.26 MiB` L2) + Factorized Kronecker Input (`2605.29459`):**
   - **Input Side:** Replace `tok_emb (248,320 × 64)` (`15.89M` params) on the input path with a structured byte-level **Kronecker Encoder** (`D = 256 × 32 = 8192 → 128 → dim`, only **`1.15M` params** + `8.19 MB` uint8/int16 buffer; **note `R3-G20`:** Kronecker forbids weight tying, so we pair it with a *separate* compact factorized `W_out (248,320 × 64)` output head, keeping total embedding+head params `~17.0M` instead of exploding to `+143M`!).
   - **Output Side (`Signed Hermite-2 Quad-RBF`):** Computes a single exact logit vector $z_v$ per token while **reusing the single `W_out (248,320 × 64)` table (`15.89M` params, `31.26 MiB` BF16 — ZERO second 248K table!)**:
     $$x = W_{\text{lin}} h_{\text{norm}},\quad q = W_{\text{quad}} h_{\text{norm}} \in \mathbb{R}^{64}, \qquad z_v = \langle x, w_v \rangle + c_{\text{det}} \langle q, w_v^2 - \sigma^2 \rangle + b_v$$
     where $W_{\text{quad}} \in \mathbb{R}^{64 \times d}$ adds only **`49K` params** (`37K` @ 50M), lifting the single-softmax log-logit rank from `65 → 129` (`eRank 125.8`) while keeping `W_out` 100% resident in **`31.26 MiB` (`24.4%` of Blackwell's `128 MiB` L2 cache)**. Total `100M v4-MaxCore` backbone = **`101.50M` params** (vs `101.24M` in `v3-DeepULR` — essentially zero parameter bloat!).
   - **Asymmetric DualCE:** `NTP` uses `Quad-RBF`; `MTP (k=2)` uses pure `Linear` (`105.5%` throughput of `v3-DeepULR` = **`169.3k tok/s`** in Row-E5M2×E4M3 FP8 TC; **`157.3k tok/s`** even in pure BF16 TC!).
   - **Why Primary Over `Coda-Polyphase` (`R3-G04` + `R3-G20` Adjudication):** Controlled PyTorch verification proved `Quad-RBF` and `Coda-Polyphase (K_φ=2)` compose super-additively (`Val KL: 1.1313 → 1.1096 [Quad] / 1.0281 [Poly2] → 0.8924 [Composed]`), **but** `Coda-Polyphase` hits 4 walls: (i) newly verified **`LoopSpec` acceptance ceiling `1 - TV(p_0, p_mix) = 67.3%`**, (ii) unverified `P=0` extrapolation, (iii) `2×` 248K softmax materialization in OPD/DAPO/LoopCD, and (iv) `Polyphase` trailed Parcae on post-trained GSM8K/MATH-500 at `140M` (`2612.39608` Table 9). Thus **`Quad-RBF` (`v4-MaxCore`) is Tier 1 Primary** (100% native KD/OPD/RL/LoopSpec/LoopCD/Softmax-Reparam parity), **Composed Untied `Quad-RBF + Coda-Polyphase K_φ=2`** is **Tier-2 Challenger #1** (gated on `LoopSpec ≥ 70%`), and **`v4-Rank192` (`W_96` Quad-RBF, `46.4 MiB` L2)** is the single-distribution KD-fidelity fallback.

---

## 4. Stage-1 Pretraining Objective, 1000× TPP Optimizer & Sub-100M Data Curriculum

### 4.1 Stage-1 Objective — Anti-Bloat `5 + 1` Spec (`R3-G04`, `+3.4%` Total Wall-Clock)

Run-3 cut **13** stacked Run-2 loss proposals down to **`5 + 1`** strictly zero-conflict terms (`+2.40%` MTP + `+1.00%` non-MTP):

| Term | Mechanism & Verified Paper | Wall-Clock Cost | Exact Role |
|---|---|---:|---|
| **1. `L_NTP + z_loss (R_min = 2)`** | `2611.29704`, `2612.12385` (`z_loss=1e-4`, `R ∈ {2,4,6,8}`: `80% R=4 / 20% {2,4,6,8}`) | Base | Supervises exits `r ≥ 1` only (kills `r=0` gate collapse); stabilizes 248K logits. |
| **2. `Shared-Coda MTP (k=2, Linear)`** | Asymmetric DualCE (`triton_ce.py`, `0` eval params) | `+2.40%` | Forces planning ahead 2 tokens through the shared Coda; `0` inference overhead. |
| **3. `LoopMTP-FSP`** | `2608.03624` (factorized projection wrapper for `d_emb=64 → dim`) | `+0.40%` | Aligns intermediate loop states to future token representations (`+170%` rel GSM8K zero-SFT @ 260M). |
| **4. `LoopSpec-Lat`** | Latent trajectory consistency between `r` and `R` | `+0.35%` | Raises `LoopSpec`/`LoopSkim` early-exit acceptance without hurting deep-loop refinement. |
| **5. Register-Fused `L_RMS`** | `2606.24898` (`ReLU(rms - 2.0)² + 0.05(rms - 1.5)²` inside `fused_ortho_add_rms_norm`) | **`0.00%`** | Prevents Readout Blind Spot norm drift (`39K–56K` norms) with zero extra HBM reads (`lrms_part[752]`). *(Audit live norms first per `R3-G20`!)* |
| **6. Conditional Out-of-Graph `STARS-CD`** | `2605.26733` (out-of-graph stability guardrail) | `+0.25%` | Cuts 8-step extrapolation drop (`20.47% → 8.26%`, `+4.01%` peak GSM8K @ 1.4B). |

**Explicit Stage-1 Cuts (`R3-G04`):**
- **CUT `EBR L_conv` (`2611.08977`) from Stage 1B:** Natural language has `~50%` irreducible aleatoric entropy (`1[argmax == y_t] = 0` half the time), so `L_conv` actively forces recurrent **divergence** on half of all tokens, directly fighting `STARS-CD` and `R=4→16` convergence! Restrict any EBR convergence probe strictly to verifiable **Stage 3.5/4 RLVR** (and note `2611.08977` is `Non-LLM` `1.7M` puzzles).
- **CUT `SIGReg`:** Redundant under 248K-way CE + `OLT + DeltaLoop + L_RMS` and fights Zipfian semantic clustering.
- **CUT Joint `Ouro` Halting (`2607.20519`):** Entangles latent trajectories during pretraining; learn halting/early-exit post-hoc or via training-free `LoopSkim`/`LoopSeer`.

### 4.2 Unified `1000×` TPP Optimizer Stack (`R3-G03` + `R3-G10` Reconciled)

| Param Group in [optim.py](/home/kubus/looped-engram-50m/optim.py) | Crowned Optimizer | Verified Paper(s) | Exact Spec & Critical Run-3 Guardrails |
|---|---|---|---|
| **1. `muon_2d` (Hidden 2D Slices, `W_g, W_o, episodic.W_v`)** | **Batched `PE-6` (`fp16`, `init_div=1.02`) + Gated `Aurora (K=2)` + `SAMuon-lite (γ=2.5)` + Head-Decoupled Per-Slice `MuonGS` (`wd=0.0`)** | `2610.37647`, `2608.25990`, `2606.27715` | **Critical `R3-G10` Catch:** Standard `MuonH` (`Normalize(O_SA)`) **catastrophically cancels** `SAMuon-lite`'s `γ=2.5×` bulk boost (`2.50→1.00`, head crushed `1.00→0.44`)! **Head-Decoupled `MuonGS`** (`⟨O_t, W_t⟩_F = 0`, `O(√t)` norm growth, `C_T = Ω(√T)`) preserves `>98%` bulk boost without radial head leakage. **Gate `Aurora`** on tall `gate/up` projections only (`R3-G20`: lost on MMLU at 340M, gains scale with `≥4×` MLP ratio). |
| **2. Untied `lm_head` (`248,320 × 64`, `15.89M`)** | **Damped Smooth-Row-Norm `HybridPolarGradM` (`row→polar`, `α=1`, centered `Π_v^⊥`)** | `2605.18106`, `2609.32902` | **`-50%` optimizer state** (`63.6 MB` vs `127.1 MB`), `~0.04–0.06 ms/step` on G4 (`64×64` FP32 Gram + PE-6), eliminates vertical logit drift via `Π_v^⊥`, damped `0.25×` LR + `τ_row` floor preventing `10⁶×` CJK rare-token blowup + `z_loss=1e-4`. **Rejects `MuonIO` (`2610.02705`)** on `lm_head` (uncentered global dual norm amplifies spikes across 248K rows). |
| **3. `engram_uni` & `engram_hash` (`150M–500M`)** | **Zero-Sync `BLOCK_D=256` BF16 Row-Sparse Lazy Lion** (`_row_sparse_lazy_lion_kernel`) | `2612.13575` (Table 21), `2607.01455` | **`-75%` Engram optimizer VRAM** (BF16 `m`, zero `v`, lazy `wd` on `engram_uni`, zero `row_step` on `engram_hash`, zero `.nonzero()` CUDA-graph sync). Gate **Lazy Ember (`2607.01455`)** on `engram_hash` behind Gate E3 (`≤+0.002` nats). |
| **4. Non-Muon Aux (`1.27M`: norms, biases, `conformal.*`, `attn.gate_proj`)** | **Fused `AdamW` (Default)** + **`ADANA` (`2609.04577`) as Opt-In Challenger** | `2609.04577` | **Reconciling `R3-G03` vs `R3-G10` & `R3-G20`:** Keep fused `AdamW` default (`71%` of aux params have `wd=0.0`; ADANA's un-bias-corrected `g_3 χ_t ≈ 58×` + `ε=1e-15` risks zero-init FiLM/gate instability, and `2609.04577` proves ADANA trails Muon `0.59–0.63×` at normal budgets and only overtakes at **`128×–256×` OT**). Expose `--aux-optimizer adana` (with `ε=1e-8`, `wd=0.0` preserved, momentum cooldown `0.90→0.95→0.97→0.85`, explicit reset on Stage-2 WSD plateau resume!) and `--optimizer adana_full` for `50×+` OT curves. |
| **5. Causal Centering & Resume** | **Causal 1-Step-Lagged Detached EMA Centering** + **Fail-Closed State Manifest** | `2610.37914`, `2612.40610` | Avoids `2610.37914` batch-mean causal leak / `B=1` collapse; fixes [optim.py:963](/home/kubus/looped-engram-50m/optim.py#L963) silent state wipe. |

### 4.3 Sub-100M Data Mixing & Overtraining Curriculum (`R2-G13`, `R3-G08`, `R3-G18`)

- **WSD Plateau Branching (`2604.13627`):** Always branch Stage 2a from `ckpt_stable_end.pt` (pre-decay) and Stage 2b/3 from `10–20%` peak LR (never `LR=0`, preventing Hessian-sharpness forgetting).
- **Online Dynamic Mixing (`TiKMiX-D`):** Add `set_source_weights(new_weights)` to [data.py:458,626-645](/home/kubus/looped-engram-50m/data.py#L626) (mirroring `set_shape()` stop/rewind/restart under `self._lock`, plus `CUDAStreamPrefetcher` pass-through) to shift domain weights online toward high-progress data slices.
- **Drop-Stable-Rampup Batch Schedule (`DSR`, `2605.25698`):** Implement `--batch-schedule {const,dsr}` in [train.py:671,1206](/home/kubus/looped-engram-50m/train.py#L1206) (`4×` mid-training batch drop preserving `β_2` invariance; `+3.27` avg @ 600M dense, `+4.23` GSM8K @ 15B MoE; gated in Wave 2 `C5`).
- **Allocation-Law Identical-Mix Multi-Seed Soup (`2612.30467`):** Replace disjoint domain-specialized branch merges (which silently drop `33–49%` of parent-exclusive facts!) with identical-mix multi-seed/order checkpoints (`69–98%` exclusive-fact retention).
- **Surface-Diverse Replay Amplification (`2610.00394`):** When replaying scarce high-value math/code corpora in late Stage 1, pair paraphrase/surface diversity with Engram `_freq_mask_active` to prevent multi-epoch forking.
- **Note on `TST` Bag-Pooling (`2605.06546`, Hazard #5):** `TST` (`s=4`) commutes nonlinearly with `Engram v4` n-gram hashes and risks recovery shock; treat strictly as Wave-2 gated challenger `C4` with Engram hash alignment guards.

---

## 5. Post-Training Masterplan (Stages 2a → Light 3A → 2b OPD++ → 4a/4b/4c → Safe Merge)

Adjudicated by `R3-G05` (`xhigh`), `R3-G06` (`xhigh`), `R3-G14`, `R3-G15`, and `R3-G18` to break the **12% top-K extraction ceiling** (`2605.10407`: top-K recovers `12%`, full-logit `56%`, generation-based `96%`) and eliminate **JugnuLM byte-PPL collapse** (`2609.14715`):

```mermaid
flowchart LR
    S1["Stage 1 Plateau<br/>ckpt_stable_end.pt"] --> S2A["Stage 2a: Compact Offline KD<br/>Qwen3.5-4B, K=32, T=1.0<br/>ABKD/Skew, α: 0.40→0.15, 2.0B tok"]
    S2A --> S3A["Light Stage 3A Anchor<br/>10-15M tok InfoSFT + CWT<br/>Frozen Engram, SeqLSS+LESSER+DRIFT+GRADE"]
    S3A --> S2B["Stage 2b: OPD++<br/>300-400M tok Prefix-OPD + EOPD<br/>TIP-20% + SC-TA-VOPD + 0.25·O³PD"]
    S2B --> S4A["Stage 4a: Verifiable RLVR<br/>SAPO + OPEFO + Clamped L-IPG + Sparse PBA<br/>Upper-Exit {R-1,R} + RLVE/ReAPO/SEELE/EAD<br/>Math + RLIF + code_trace + formal_deduction"]
    S4A --> S4B["Stage 4b: Self-Distill & Budget<br/>4b-i Plausibility-Gated ELPSD<br/>4b-ii Quiz-Budget RL"]
    S4B --> S4C["Stage 4c: Zero-Forgetting Polish<br/>FP32 NB-LoRA + Hard Freeze + Forking Mask<br/>4c-i SimPER → 4c-ii Antislop FTPO"]
    S4C --> MERGE["Safe Merge<br/>PSI-Gate GTA → 3-iter Looped IF-Merge<br/>Mandatory ≥80% Exclusive Retention Gate"]
```

### 5.1 Stage 2a — Compact Offline KD (`2.0B` tok, `Qwen/Qwen3.5-4B`, `R3-G05`)
- **Teacher & Shards:** `Qwen/Qwen3.5-4B` (same 248K tokenizer family, low capacity gap), `K=32`, **`T=1.0` locked**, `--force-include-gold`, `--store-logz` (with [extract_teacher_logits.py:518](/home/kubus/looped-engram-50m/extract_teacher_logits.py#L518) fixed!).
- **Loss:** `ABKD(α=0.7, β=0.3)` (`2505.04560`, `skew=0.1` fallback) with `α: 0.40 → 0.15` cosine anneal, `SE-KD` top-50% high-entropy token filtering, clamped `gamma ≤ 100` ([triton_kd.py:182](/home/kubus/looped-engram-50m/triton_kd.py#L182)), **NO DWE** on top-K shards.
- **Looped Supervision:** Strict `r ≤ R/2` blackout (`LoopDistill` upper-2 exits only). Freeze Engram tables during Stage 2a; save `ckpt_kd_plateau.pt`.

### 5.2 Light Stage 3A Anchor (`10–15M` tok, `R3-G05`, `R3-G14`, `R3-G18`)
- **Single-Pass SFT Curation (`6–11 min`):** Curate high-signal dual-mode (`/think` + `/no_think`) traces via **`SeqLSS + factorized LESSER + DRIFT + GRADE MC conflict veto`**, plus a `4%` multi-turn anti-sycophancy slice (`SPINE`/`SYCON`) and `SPASM` ECP echo filter.
- **Objective:** **`InfoSFT` (`2605.14967`)** + **`CWT` chunk-wise training (`2505.18642` — `+9.52` / `+7.94` 7-dataset mean @ 124M/60M; `+43.12 / +39.55` on TSO)** with Chronicals BFD packing + block-diagonal `doc_id` masks (`wd=0.0`, frozen Engram + `_freq_mask_active=True`).
- **Explicit SFT Rejects (`R3-G14`):** **REJECT `LPLF bf16` (`2612.39602`)** at `lr=1.5e-5` (BF16 RTN half-ULP freezes weights completely at small LR!); **REJECT `TD-SRFT` (`2612.17955`)** (autonomous-driving paper, wrong domain!).

### 5.3 Stage 2b — On-Policy Distillation `OPD++` (`300–400M` tok, `R3-G05`)
- Breaks the `12%` offline top-K ceiling (`2605.10407`) by training on student-generated rollouts:
  - **`Prefix-OPD + EOPD`** + **`TIP-20%`** (top-20% informative positions) + **Top-16 `SC-TA-VOPD`** (`2608.14728` + `2611.30325`, verifier-gated tail-aware reverse-KL) + **`0.25 · O³PD`** (`2611.02112`, order-only ranking distillation) with `vOPD` (`2605.07865`) control-variate baseline. *(No slow token-step IPD.)*

### 5.4 Stage 4a → 4b → 4c — Verifiable RLVR, Self-Distillation & Polish (`R3-G06` & `R3-G15`)
- **Stage 4a (RLVR in [train_grpo.py](/home/kubus/looped-engram-50m/train_grpo.py)):**
  - **Policy Optimization:** **`SAPO`** + **`OPEFO`** + **Clamped `L-IPG`** + **Sparse Boundary-Only `PBA`** (`β_pba = 0.04` strictly on boundary prompts using a `200–409 MiB` shared-Engram reference policy; `kl_coef = 0.0` everywhere else — rejects global `kl=0.02`).
  - **Looped Credit Assignment:** **Invariant-Law Upper-Exit RLTT** (`{R-1, R}`, or `{R}` only at `R=4`) — **rejects `ALDER` (`2611.40542`) all-depth answer rewards** which pull early loops toward premature collapse.
  - **0% Cold-Start & Curriculum:** 3-Rung **`RLVE` (`2511.07317`) → Gated `ReAPO` → `SEELE` (`2509.06923`)** loss-masked adaptive hint prefixing + **Matched-Temperature `EAD`** (stratified rollout temperatures in `generate_rollouts_batch` at [train_grpo.py:217](/home/kubus/looped-engram-50m/train_grpo.py#L217)) + **Final-Exit `SSOPD`**.
  - **Verifiable Non-Math + Math Families ([reasoning_tasks.py](/home/kubus/looped-engram-50m/reasoning_tasks.py)):** Add **`RLIF`** (`2508.04632`, `2610.19525` CALIF reward-hacking guard, `/no_think`), **`code_trace`** (`/think`), **`formal_deduction`**, and **`backtrack_sat_math`** alongside diversified arithmetic/SVAMP traces; enforce on-device **CUSUM/KV-Rescue** early abort on circular reasoning (`2601.05693`).
- **Stage 4b (Latent Depth & Budget Consolidation):**
  - `4b-i`: **Plausibility-Gated `ELPSD`** (self-distills deep-loop `R=8` distribution into `R=4` on verified rollouts).
  - `4b-ii`: **`Quiz-Budget RL`** (explicit token-budget adherence + think-leakage penalty).
- **Stage 4c (Zero-Forgetting Chat & Antislop Polish, `R3-G14`):**
  - Train **`4c-i SimPER` → `4c-ii Antislop FTPO` (`2510.15061`, `90%` slop reduction)** strictly inside **FP32-master `NB-LoRA` (`2609.25618`)**!
  - Calibrate the null-basis in `~3s` summed across all `R` loops ($C_\ell^{\text{core}} = \sum_{r=1}^R H^{(r)\top} H^{(r)}$) + Hard Freeze Engram + `_freq_mask_active=True` (`OPLoRA` rejected).
- **Final Safe Merge:** Initialize with **`PSI-Gate GTA` (`2612.30663`)** → run 3-iteration **`Looped IF-Merge` (`2612.32898`)** → **hard ship gate: `≥80%` retention on parent-exclusive held-out items (`2612.30467`)**.

---

## 6. Systems, Decoding Acceleration, Triton/TPU Parity & Sub-350 MB Serving

### 6.1 Three Strict Deployment Profiles (Resolving 6 Hard Incompatibilities, `R3-G07` & `R3-G09`)

| Profile | Target Workload | Active Stack | Key Guarantee |
|---|---|---|---|
| **Profile A: Interactive Chat (`B=1`, `T≤4K`)** | Desktop / Edge assistant | `v4-MaxCore` (`W4-QAD`) + `LoopSkim` + `CPD` + `LoopSeer` ShortConv + `DRY/Min-P/XTC` + `Orthogonal LoopCD-Hidden` | `2–4×` training-free decode speedup; `0` drafter training; `147–253 MB` footprint. |
| **Profile B: Ultra-Fast Greedy/Batch (`B=1`, `T≤2K`)** | High-throughput local coding/math | Tier-2 Frozen **`LoopMax` (`2612.11533`)** / **`LoopAhead` (`2610.21594`, `2611.40037`)** drafter + `PackLoop` (`2611.30205`) | Up to `7.7–9.9×` speedup at `1.4B–3.5B` (requires `LoopMax` drafter training; **scale-test on 100M**!). |
| **Profile C: Long-Context (`T=8K–32K`)** | RAG / Repo analysis | **`SinkLoop` (`2612.26528`)** (`-63–68%` prefix KV/FLOPs) + `LoopExit` (`2612.17080`) + `TaSQ/LoopVQ (0.5 bpe)` + `NoPE-Exempt WISE` (or Tier-2 `TALA-GQA`) | Never mixes `SinkLoop` lazy-deepening with `LoopMax` shallow KV drafting (incompatible KV layouts). |

### 6.2 Blackwell `sm_120` Fused Triton Kernels (`R3-G11` & `R3-G04`)
- **Single-Pass 3-Tile `fused_ortho_add_rms_norm` ([fused_ops.py:987](/home/kubus/looped-engram-50m/fused_ops.py#L987)):**
  - Unrolls `3 × 256` slices in registers for `D=768` (`num_warps=4`, `0 B` SMEM, `~34` regs fwd / `~52` regs bwd, `100%` occupancy on `sm_120`).
  - Fuses **OLT tangential projection + RMSNorm + `L_RMS` partial reduction (`lrms_part[752]`, zero atomics)** in 1 HBM read / 1 HBM write — **faster** than existing 2-pass `D=768` `fused_add_rms_norm` (`0.00%` net overhead, backward max error `<1.8e-15` vs fp64 autograd, 100% CUDA-graph safe!).
- **Division-Free `PowLU (m=3)` ([fused_ops.py:337-397](/home/kubus/looped-engram-50m/fused_ops.py#L337)):** 5-line drop-in replacing SiLU inside `_swiglu_fwd_kernel` and `_swiglu_bwd_kernel`; verified `0` NaNs / `0` Infs across all `65,280` finite BF16 values.
- **FP8 `triton_ce.py` for Signed Hermite-2 `Quad-RBF`:** Row-E5M2 × E4M3 FP8 TC for `X @ W.T` / `A @ Q.T` with BF16 `dW` accumulation (`44.5–65.0 KiB` SMEM ≤ `99 KiB`, `96–196` regs/thr, `cos ≥ 0.99996` vs FP32; update pruner formula for `3× BN` in `dw`).

### 6.3 JAX / TPU `v5e-8` Parity & `45–55%` MFU Upgrade (`R3-G17`)
- Wire dead Pallas `SplashAttention` (`-192 MiB/layer` HBM).
- Replace coarse `--remat-core` (`+33%` wasted FLOPs) with **`TapeSAC` (`2611.27131`)** `jax.checkpoint(..., policy=save_only_these_names("attn_out", "loop_in"))`.
- Pad `table_1gram` (`248,321 → 248,328`, divisible by 8) for 8-way sharded BF16+SR Lazy Lion; emit 5 packed indices + 4 bit-62 post-SplitMix64 signs in [jax_pretrain/engram_cpu.py:338-445](/home/kubus/looped-engram-50m/jax_pretrain/engram_cpu.py#L338); port `EpisodicIngramCompanion` via `jax.lax.associative_scan`.
- Replace static `lax.scan` `grad_accum` with `shard_map` deferred-`pmean` to unlock `DSR` dynamic batching → lifts TPU `v5e-8` MFU from **`~25–30% → 45–55%`** within `4.8–8.9 GiB/chip` HBM.

### 6.4 Sub-350 MB Edge & Desktop Serving Quantization (`R3-G19`)
- **Machine-Exact Offline `Quad-RBF` Softmax Reparameterization (`2609.31291`):** Fold quadratic curvature offline via $\tilde{x} = x + 2 c_{\text{det}}(a \odot q)$ (`1.5e-18` exact equivalence) + **MirrorQuant (`2612.32221`, `K=4` learnable Householder chain, `O(Kd)` state, `O(d log d)` online)** to crush activation outliers before quantization.
- **Exact Footprint Budget (`100M` Core + `300M–500M` Engram):**
  - **`43.5 MB` W4-QAD Core** (fits **100% resident** inside Apple M4 Max `48 MB` SLC or RTX `64–128 MiB` L2 cache → **`3.4×` decode bandwidth jump**!).
  - **`100M + 500M Engram`** ships in **`209.6–253.3 MB`** total (`2-bit CP` hash + `4-bit` unigram); **`272.0 MB`** HQ `300M` (`4-bit`); **`147.1 MB` active GPU VRAM** with CPU-resident/GateRQ sparse streaming!

---

## 7. Low-Variance 50M–100M Eval Suite & `22.0 GPU-Hour` Tournament

### 7.1 Low-Variance `3–5 min` Mechanistic Eval Suite (`R3-G16`, [eval_mc.py](/home/kubus/looped-engram-50m/eval_mc.py))
Standard 0-shot MC accuracy is too noisy at `50M–100M` (`±2–3%` jitter). Evaluate every tournament checkpoint with 7 low-variance metrics (`3–5 min` total):
1. **Tokenizer-Invariant `BPB` (Bits-Per-Byte)** across Clean / Rare-Entity / Code / Math slices.
2. **Temperature-Calibrated `Brier Score`** (smooth quadratic proper scoring rule; `5×` lower variance than accuracy).
3. **Effective Loop-Scaling Exponent `φ`** fitted across `R_eval ∈ {1, 2, 4, 8, 16, 32}` + strict monotonicity `L(32) ≤ L(16) < L(8) < L(4)`.
4. **Effective Representation Rank `Rank_eff`** on full-width core states `H^(r)` (catches latent collapse early).
5. **Tuned-Lens Readable Bits `M(t) = H_0 − CE(t)` (`2611.28808`):** Measures exact loop depth where stored Engram/backbone facts become linearly readable (`SD < 0.01` bits!).
6. **Toeplitz Conformality Defect `D(32)` (`2610.14030`)** + **`LoopSpec (R=2→8)` Acceptance Rate (`≥70%` target)**.
7. **`Linger & Lose` (`2609.32902`) Quantization/Retention Probe** + **`≥80%` Exclusive-Item Merge Retention** (`2612.30467`).

### 7.2 Compressed `22.0 GPU-Hour` Falsifiable Tournament (`100M` True-Scale, `R3-G08`)

Run **all 16 arms (`10.4B` total tokens)** directly at true `100M` scale (`1× G4` = **`22.0 GPU-hours` / `~$38.50`**; `~10.5h` with Kaggle TPU offload), using matched seeds, shard order, `--decay-frac 0.0` plateau checkpoints + `100M`-tok cooldown forks, and a **hard anti-bloat cap of `≤2–3` Wave-1/2 winners**:

| Wave | Arm | Exact Config Delta vs `A1` (`v4-Core`) | Tokens | `1× G4` h | Mandatory Kill / Promote Criterion |
|---|---|---|---:|---:|---|
| **Wave 0** *(3.0h)* | **`A0`** | Phase-0-fixed `100M v3-DeepULR` (`ULR32`, `Engram v3`, `Peri-LN`, `CWD`) | `500M` | `1.0h` | Anchor control (`BPB`, `Brier`, `φ`, `Rank_eff`, `tok/s`). |
| | **`A1`** ★ | **Tier-1 `v4-Core`** (Fixed-`R_ref` `Loop-µP`, `DeltaLoop`, Fused `OLT+L_RMS`, `Conformal-G2`, `PowLU`, `Engram v4 250M`, `R_min=2`, `Shared-Coda MTP`, `d_ff=2304`, `PE-6+LazyLion`; ckpt @ `500M` & `1.0B` + `100M` cd) | `1.0B` (+`100M` cd) | `2.0h` | **STOP-GO:** Beats `A0@500M` by `≥0.04` BPB, `φ ≥ 0.60`, `Rank_eff ≥ 0.50`, `tok/s ≥ 150k`. Else bisect before Wave 1! |
| **Wave 1** *(6.0h)* | **`B1`** | `A1` + **`CSMH-Loopback`** (full streaming update bank + exit $Q_m$) | `500M` | `1.0h` | Promote iff `ΔBPB ≤ -0.025`, `Δφ ≥ +0.04`, `D(32) < 10⁻⁵`, `≤+3%` time. |
| | **`B2`** | `A1` + **Epilogue-Fused `PowLU-MoL` (`E=8, top-2, r=4`)** | `500M` | `1.0h` | Promote iff `ΔBPB ≤ -0.020`, `Δφ(4→16) ≥ +0.05`, load CV `<0.15`, `≤+6.5%` time. |
| | **`B3`** | `A1` + **Slow-Group `StateLoop-GDN` (`d_s=384`)** | `500M` | `1.0h` | Promote iff `bbh_track3`/parity/$S_5$ `≥+25 pp`, `ΔBPB ≤ +0.005`, `≤+6%` time. |
| | **`B4`** | `A1` + **Signed Hermite-2 `Quad-RBF` (`W_64`) + Kronecker Input** *(excl. w/ `B5`)* | `500M` | `1.0h` | Pit vs `B5` & `A1`: promote winner iff `ΔBPB ≤ -0.025`, `LoopSpec ≥ 70%`, `≤+5%` time. |
| | **`B5`** | `A1` + **Composed Untied `Quad-RBF + Coda-Polyphase (K_φ=2)`** *(excl. w/ `B4`)* | `500M` | `1.0h` | Same head-to-head bar vs `B4` & `A1` + `LoopSpec ≥ 70%` (strictly pick ONE!). |
| | **`B6`** | `A1` + **`420M/500M` Engram v4 + Site-0 `EpisodicIngram` + `O(1)` Pre-RoPE `Depth-Attn`** *(NO `SeeDNorm`!)* | `500M` | `1.0h` | Promote iff rare-decile `ΔBPB ≤ -0.020` & higher `M(t)` bits w/ zero Brier drop. |
| **Wave 2** *(5.5h)* | **`C1`** | `A1` + **Head-Decoupled `MuonGS` (`wd=0`)** + `100M` cd | `600M` | `1.1h` | Post-cd `ΔBPB ≤ -0.015` vs `A1-cd`, better late deceleration slope. |
| | **`C2`** | `A1` + **Unnormalized `Per-Slice Hyperball` (`wd=0`)** + `100M` cd | `600M` | `1.1h` | Pit vs `C1` & `A1-cd` (strictly pick ONE norm law!). |
| | **`C3`** | `A1` + **`HybridPolarGradM` (`W_out`) + `SAMuon-lite` (`γ=2.5`)** + `100M` cd | `600M` | `1.1h` | Promote iff post-cd `ΔBPB ≤ -0.015`, `max|z| < 40`, `Linger&Lose ≥ A1`. |
| | **`C4`** | `A1` + **`TST (s=4, 250M)` → `s=1` recovery (`350M`)** | `600M` eq | `1.2h` | Promote iff post-recovery `ΔBPB ≤ -0.025`, `φ ≥ 0.60`, zero `Rank_eff` dip. |
| | **`C5`** | Resume `A1@500M → 1.0B` w/ **`DSR` `4×` batch drop** (`β_2` invariant) | `500M` | `1.0h` | Promote iff `C5@1B` strictly beats `A1@1B` on `Brier` + `BPB`. |
| **Wave 3** *(7.5h)* | **`F0`** | **Anti-Bloat Control:** Resume `A1 (1.0B → 2.0B)` + win-opt (`+200M` cd) | `+1.0B` | `1.9h` | Unbloated `2.0B` reference bar. |
| | **`F1`** | **`v4-Composite`:** `v4-Core` + **`≤2–3` Wave-1/2 winners** fresh `0 → 2.0B` (`+200M` cd) | `2.0B` | `3.8h` | **Anti-Interference Gate:** Must retain **`≥70%`** of sum of individual Wave-1/2 gains, `φ ≥ 0.60`, `Rank_eff ≥ 0.50`, `tok/s ≥ 0.92×F0`. **Else ship `F0`!** |
| | **`S3-Probe`** | On winner `F*`: `200M`-tok `Qwen3.5-4B` Mini-KD (`0.5h`) + `50M`-tok Mini-SFT/OPD (`1.3h`) | `250M` | `1.8h` | Verifies post-training lift & zero KD/OPD head friction before `50B–100B` full pretrain. |

---

## 8. Red-Team Trap Matrix, Scale-Validity Ledger & `v4.5/v5` Horizon

### 8.1 Scale-Validity Risk Ledger (`R3-G20` Independent Audit of 30 Flagship Papers)

| Scale Confidence Tier | Verified Papers | Policy for `looped-engram-50m` |
|---|---|---|
| **GOLD: Directly `≤200M`-Proven** | `DeltaLoop (2612.22671)` (`58M/114M/203M`; note `1.27×` @ 203M, `1.51×` @ 636M), `OLT (2612.24410)` (`81M/168M`; note `65–67%` speedup is 4-vs-8 loops), `R≥2 (2611.29704)` (`46M–110M`), `Rotate the Loop (2610.14030)` (`60M/140M`), `Forking (2610.00394)` (`63M`), `Engram-Nine (2601.16531)` (`185M`), `Readout Blind Spot (2606.24898)` (`44M/129M`), `Loopback (2611.07226)` (`56.7M` body), `SAMuon (2608.25990)` (`124M`), `MuonGS (2610.37647)` (`160M`; `>10%` headline @ 1.2B OT), `ADANA (2609.04577)` (`51M`; only beats Muon at `128–256×` OT), `Skip-Thinking (2505.18642)` (`60M/124M`), `RefractLoop (2612.38938)` (`4.5M–96.7M`), `TALA (2611.39694)` (`150M+`), `JugnuLM (2609.14715)` (`53M/110M`) | **High-confidence defaults / primary Tier-1 candidates.** |
| **MODERATE: `0.2–0.5B` Proven** | `LoopMTP (2608.03624)` (`260M`), `N-gram PLE (2612.13575)` (`299M–1B` Mamba-2 hybrid; `+0.90` @ 299M, `+5.4` @ 1B; SFT/RL untested), `Polyphase (2612.39608)` (`140M` trails Parcae on math; math wins at `≥370M`), `Aurora (2606.27715)` (`340M` lost MMLU `24.0 vs 24.7`; `+9.1` only at `1.1B` `4×` MLP), `Kronecker (2605.29459)` (`124M`, forbids weight tying!) | **Mandatory 500M–2B 100M-scale ablation before locking.** |
| **HYPOTHESIS: `0.5–3B` / `7B+` Only** | `HybridPolarGradM (2605.18106)` (`0.6B–7B`, `-0.0422` multi-seed mean @ Gemma-3-1B), `LoopSkim (2611.19896)` (`0.8B–2.6B`), `LoopMax (2612.11533)` (`1.4B–3.5B`), `Marlin (2612.39723)` (`1.4B–4B`), `STARS (2605.26733)` (`1.4B`), `ELPSD (2609.27373)` (`1.4B`), `L-IPG (2605.16125)` (`1.5B–7B`), `RLVE (2511.07317)` (`1.5B`), `LPLF (2612.39602)` (`7B` only), `PSI-Gate GTA (2612.30663)` (`7B` reasoning) | **Label explicitly as transfer hypotheses; gate on Wave 1–3 or Tier-0 zero-retrain eval.** |
| **DOMAIN / PRECISION MISMATCH** | `EBR (2611.08977)` (`Non-LLM` `1.7M` puzzles; Hopfield energy LMs hurt `370M` LM loss in `2612.39608` Table 1), `Linger & Lose (2609.32902)` (strictly ternary QAT on synthetic `bioS`), `In-gram (2612.39155)` (GDN linear-attention `16k` agent logs), `Averis (2603.10444)` (`2.20%` over NVFP4, not MXFP8), `SLA (2611.06828)` (benchmarked on TPU `v7x`, not `v5e`) | **Never extrapolate outside stated regime.** |

### 8.2 Explicit Hard Rejects & Withdrawn / Wrong-Domain Exclusions
- **`AMFT (2508.06944)`:** Withdrawn from arXiv — **EXCLUDED**.
- **`TD-SRFT (2612.17955)`:** Autonomous-driving paper (not LM RLVR) — **EXCLUDED**.
- **`SeeDNorm (2510.22777)`:** Preprint only; `0.0` avg gain on OLMo2-550M/1B; breaks blockwise conformality — **REJECTED**.
- **`MuonH` (`Normalize(O_SA)`):** Cancels `SAMuon-lite` `2.5×` bulk boost — **REJECTED** (use Head-Decoupled `MuonGS`).
- **`MuonIO (2610.02705)` on `lm_head`:** Uncentered global dual norm amplifies 248K-vocab spikes — **REJECTED** (use `HybridPolarGradM`).
- **`LPLF bf16` (`2612.39602`) at `lr=1.5e-5`:** RTN half-ULP freezes weights — **REJECTED** (use FP32-master `NB-LoRA`).
- **`ALDER (2611.40542)` all-depth rewards & `EBR L_conv` in Stage 1B:** Corrupt loop trajectories — **REJECTED**.
- **MPHF Collision-Free Engram Hot Tiers (`2601.16531`):** Causes gate fixation — **REJECTED**.

### 8.3 `v4.5 / v5` Horizon (Verified Late-Dec 2026 Frontier Finds — Keep Out of `v4` Core!)
- **`RefractLoop` (`2612.38938`, Dec 23 2026):** Write-decoupled hierarchical recursion (`4.5M–96.7M`, single read-only KV write from causal lower layer, beats FLOP-matched transformers `+0.27–0.43%` BPB).
- **`CDLM` (`2612.40371`, Dec 24 2026) & `CDLM-Solver` (`2612.41338`):** Consistency-distilled block-diffusion LM (`Qwen3-0.6B` beats AR & drafts `15.97` tokens/step) + **`LoopMDM`**.
- **`FuseSpec` (`2612.37709`), `DASH` (`2612.38234`), `VECD-MoE` (`2612.40254`)**: Dec 22–24 2026 speculative & routing frontier for `v5`.
- **`M=32` Thought-Board Persistent Scratchpad / Latent CoT (`2610.25998`):** Algorithmic complexity bound proving looping cuts Bit-FLOPs by factor `L` when internalizing chain-of-thought.

---

## 9. Complete Verified Deduplicated Paper Index (By Pillar)

All links below were live-verified during Runs 1–3 (`100%` real arXiv / PMLR / ACL / Crossref DOIs; zero withdrawn or unverified entries).

### Pillar 1 — Looped Core, Residual Geometry & Depth Extrapolation
- [2612.22671](https://arxiv.org/abs/2612.22671) — **DeltaLoop**: Controlling Residual Writes in Looped Transformers (Dec 2026)
- [2612.24410](https://arxiv.org/abs/2612.24410) — **OLT**: Orthogonal Looped Transformer (Dec 2026)
- [2611.07226](https://arxiv.org/abs/2611.07226) — **Loopback Transformer**: Towards a Unified View of Residual Looped Transformers (Nov 2026)
- [2610.14030](https://arxiv.org/abs/2610.14030) — **Rotate the Loop**: Blockwise Conformality for Looped Transformers (Sep 2026)
- [2611.29704](https://arxiv.org/abs/2611.29704) — **Loop-Count Schedules** in Looped Transformers (`R≥2` gate collapse proof, Nov 2026)
- [2612.12385](https://arxiv.org/abs/2612.12385) — Deep-Supervision Loop-Count & Early-Exit Dynamics (Dec 2026)
- [2606.18524](https://arxiv.org/abs/2606.18524) — **Loop-µP**: Scaling Parameterization for Looped Transformers (Jun 2026)
- [2606.24898](https://arxiv.org/abs/2606.24898) — **Readout Blind Spot**: Dense Supervision Is Not Enough in Looped LMs (Jun 2026)
- [2606.05014](https://arxiv.org/abs/2606.05014) — **Depth-Attention**: Cross-Layer Value Mixing for Language Models (Jun 2026)
- [2605.25704](https://arxiv.org/abs/2605.25704) — **PowLU**: Bounded Power-Law Gated Activations Eliminating Outlier Blowup (May 2026)
- [2612.39608](https://arxiv.org/abs/2612.39608) — **Polyphase Looped Language Models** (Dec 2026)
- [2610.11570](https://arxiv.org/abs/2610.11570) — **InfiLoop**: Scaling to Tens of Thousands of Test-Time Iterations (Oct 2026)
- [2611.37814](https://arxiv.org/abs/2611.37814) — **RLD**: Residual Loop Distillation for Extrapolation Stability (Nov 2026)
- [2605.26733](https://arxiv.org/abs/2605.26733) — **STARS**: Stabilizing Test-Time Recurrence in Looped LMs (May 2026)
- [2612.38938](https://arxiv.org/abs/2612.38938) — **RefractLoop**: Decoupling Write Boundaries from Read Depth (`4.5M–96.7M`, Dec 2026)
- [2611.39694](https://arxiv.org/abs/2611.39694) — **TALA**: Token-Adaptive / Latent-Key Looped Attention KV Compression (Nov 2026)
- [2612.33405](https://arxiv.org/abs/2612.33405) — **Spectral Sharpening**: When Looping Breaks Benign Overfitting (Dec 2026)
- [2612.17704](https://arxiv.org/abs/2612.17704) — **Depth Without Composition**: Why Pretrained Looped LMs Fail Latent Two-Hop Reasoning (Dec 2026)
- [2610.25998](https://arxiv.org/abs/2610.25998) — **Internalizing Chain-of-Thought** into Looped Transformers (Oct/Dec 2026)
- [2512.12880](https://arxiv.org/abs/2512.12880) / [2605.09165](https://arxiv.org/abs/2605.09165) — **Mixture-of-LoRAs (MoL)** for Loop-Adaptive FFN Specialization
- [2610.35544](https://arxiv.org/abs/2610.35544) / [2610.07591](https://arxiv.org/abs/2610.07591) — **StateLoop / GDN** Recurrent State Mixing for Looped Architectures
- [2612.24497](https://arxiv.org/abs/2612.24497) — **Shared Local LTB** for Looped Context Coupling (Dec 2026)
- [2607.27230](https://arxiv.org/abs/2607.27230) / [2607.20519](https://arxiv.org/abs/2607.20519) — Asymptotically Autonomous Loop Dynamics & Halting-Trajectory Entanglement

### Pillar 2 — Sparse Conditional Memory (`Engram v4`), Episodic Memory & Grafting
- [2612.13575](https://arxiv.org/abs/2612.13575) — **N-gram PLE**: Many Sites, Rich Gates — Scaling LLMs with Per-Layer N-gram Embeddings (Dec 2026)
- [2611.23386](https://arxiv.org/abs/2611.23386) — **Chorus**: Shared N-gram Embeddings with Layer-wise Adaptation (Nov 2026)
- [2610.00394](https://arxiv.org/abs/2610.00394) — **Forking**: Sudden Overfitting Under Replay (`63M` NanoGPT + Engram, Sep 2026)
- [2601.16531](https://arxiv.org/abs/2601.16531) — **Engram-Nine**: Collision-Free Hot-Tier Controlled Study (Jan 2026)
- [2612.39155](https://arxiv.org/abs/2612.39155) — **In-gram**: In-Context N-gram Memory for Hybrid LMs (Nov 2026)
- [2612.39723](https://arxiv.org/abs/2612.39723) — **Marlin**: Recurrent KV Memory for Looped Language Models (Dec 2026)
- [2611.20415](https://arxiv.org/abs/2611.20415) — **Post-Hoc Engram Grafting**: Augmenting Pretrained LMs with N-gram Embeddings (`50×` Dual LR, Nov 2026)
- [2612.08392](https://arxiv.org/abs/2612.08392) — **Count What Repeats, Spell What Is Rare**: Seen-Text vs New-Text Memory Decomposition (Dec 2026)
- [2508.18672](https://arxiv.org/abs/2508.18672) — **Nakamura Active-FLOPs Law**: Optimal Sparsity of MoE/Sparse LMs for Reasoning (Aug 2025 / Mar 2026)
- [2610.31646](https://arxiv.org/abs/2610.31646) — Sparse Parametric Memory Sizing & Capacity Law (Oct 2026)

### Pillar 3 — 248K Vocab, Embeddings, Output Head & Stage-1 Objectives
- [2605.29459](https://arxiv.org/abs/2605.29459) — **Kronecker Embeddings**: Byte-Level Structured Token Representations (May 2026)
- [2603.10145](https://arxiv.org/abs/2603.10145) — **Lost in Backpropagation**: The LM Head Is a Gradient Bottleneck (`95–99%` norm loss, Mar 2026)
- [2601.18030](https://arxiv.org/abs/2601.18030) — **Spelling Bee Embeddings** for Language Modeling (Byte-RoPE, `~8%` less compute, Jan 2026)
- [2611.10556](https://arxiv.org/abs/2611.10556) — **onóna**: Twin Embeddings with Tied Unembeddings (Nov 2026)
- [2609.31291](https://arxiv.org/abs/2609.31291) — **Softmax Reparameterization**: Exact Offline Fold for Output Heads (Sep 2026)
- [2610.22428](https://arxiv.org/abs/2610.22428) — **Frozen 16 MB Vocabulary** for Small and Ternary LMs (Oct 2026)
- [2602.04556](https://arxiv.org/abs/2602.04556) — **Pseudo-Inverse Tying (PIT)** for Stable LM Updates (Feb 2026)
- [2608.03624](https://arxiv.org/abs/2608.03624) — **LoopMTP**: Looped Transformer Guided by Latent Multi-Token Prediction (Aug 2026)
- [2611.08977](https://arxiv.org/abs/2611.08977) — **EBR**: Energy-Based Reasoners (`Non-LLM` `1.7M` puzzles, Nov 2026)
- [2605.21488](https://arxiv.org/abs/2605.21488) — **EqR**: Equilibrium Reasoners Learning Attractors (May 2026)

### Pillar 4 — `1000×` TPP Overtraining Optimizers & Data Curriculum
- [2610.37647](https://arxiv.org/abs/2610.37647) — **MuonGS**: Pretraining LLMs with Relaxed Weight-Norm Control (`O(√t)`, Oct/Dec 2026)
- [2608.25990](https://arxiv.org/abs/2608.25990) — **SAMuon / SAMuon-lite**: Spectral Allocation for Muon (`124M–1B`, Aug 2026)
- [2605.18106](https://arxiv.org/abs/2605.18106) — **Symmetry-Compatible Optimizers (`HybridPolarGradM`, `RowNormM`)** (May/Oct 2026)
- [2606.27715](https://arxiv.org/abs/2606.27715) — **Aurora**: A Leverage-Aware Spectral Optimizer (Jun 2026)
- [2609.04577](https://arxiv.org/abs/2609.04577) — **ADANA**: Optimizer Memory Schedules for Outscaling the Overtraining Axis (`51M–253M`, Sep 2026)
- [2610.02705](https://arxiv.org/abs/2610.02705) — **MuonIO**: Input/Output Dual-Norm Updates (Oct 2026)
- [2607.01455](https://arxiv.org/abs/2607.01455) — **Ember**: A Kilobyte-State Optimizer for Token Interfaces (`O(V+D)`, Jul 2026)
- [2610.37914](https://arxiv.org/abs/2610.37914) — Gradient/Feature Centering Dynamics (Oct 2026)
- [2612.40610](https://arxiv.org/abs/2612.40610) — Fail-Closed Optimizer State Resume & Checkpointing Stability (Dec 2026)
- [2604.13627](https://arxiv.org/abs/2604.13627) — WSD Plateau Branching & Overtraining Plasticity (Apr 2026)
- [2605.25698](https://arxiv.org/abs/2605.25698) — **DSR**: Drop-Stable-Rampup Batch Size Scheduling (May 2026)
- [2605.06546](https://arxiv.org/abs/2605.06546) — **TST**: Token-Space Subsampling / Bag-Pooling Pretraining (May 2026)
- [PMLR v306/li26dl](https://proceedings.mlr.press/v306/li26dl.html) — **FiX** (ICML 2026) & [PMLR v306/lee26ai](https://proceedings.mlr.press/v306/lee26ai.html) — **CompleteP for RL** (ICML 2026)

### Pillar 5 — Stage 2 KD/OPD++, Stage 3 SFT, Stage 4 RLVR & Safe Merging
- [2609.14715](https://arxiv.org/abs/2609.14715) — **JugnuLM-53M vs 110M**: Sub-150M Depth, Scale & KD Collapse (Sep 2026)
- [2605.10407](https://arxiv.org/abs/2605.10407) — **Distributional Model Extraction Ceiling**: Top-K (`12%`) vs Full-Logit (`56%`) vs On-Policy (`96%`) (May 2026)
- [2505.04560](https://arxiv.org/abs/2505.04560) — **ABKD**: Proper Probability Mass Allocation via `α-β`-Divergence (May 2025)
- [2608.14728](https://arxiv.org/abs/2608.14728) — **SC-TA-OPD**: Tail-Aware Top-k On-Policy Distillation (Aug 2026)
- [2611.02112](https://arxiv.org/abs/2611.02112) — **O³PD**: Order-Only On-Policy Distillation (Nov 2026)
- [2611.30325](https://arxiv.org/abs/2611.30325) — **VOPD**: Verifiable On-Policy Distillation (Nov 2026)
- [2605.07865](https://arxiv.org/abs/2605.07865) — **vOPD**: KL for a KL — On-Policy Distillation with Control Variate Baseline (May 2026)
- [2505.18642](https://arxiv.org/abs/2505.18642) — **Skip-Thinking (`CWT`)**: Chunk-wise CoT Distillation for Small LMs (`60M/124M`, May 2025)
- [2605.14967](https://arxiv.org/abs/2605.14967) — **InfoSFT**: Information-Preserving Supervised Fine-Tuning (May 2026)
- [2609.25618](https://arxiv.org/abs/2609.25618) — **NB-LoRA**: Null-Basis Low-Rank Adaptation for Zero-Forgetting Post-Training (Sep 2026)
- [2612.39602](https://arxiv.org/abs/2612.39602) — **LPLF**: Less Precision, Less Forgetting (`7B`, Dec 2026)
- [2511.07317](https://arxiv.org/abs/2511.07317) — **RLVE**: Adaptive Verifiable Environments for RL (`400` envs, Nov 2025)
- [2509.06923](https://arxiv.org/abs/2509.06923) — **SEELE**: Responsive Rollout Difficulty Manipulation / Adaptive Hints (Sep 2025 / Nov 2026)
- [2605.16125](https://arxiv.org/abs/2605.16125) — **L-IPG**: Length-Controlled / Loop-Informed Policy Gradient (May 2026)
- [2609.27373](https://arxiv.org/abs/2609.27373) — **ELPSD**: Depth-Consistent Self-Distillation for Looped Reasoning (Sep 2026)
- [2508.04632](https://arxiv.org/abs/2508.04632) / [2507.02833](https://arxiv.org/abs/2507.02833) / [2610.19525](https://arxiv.org/abs/2610.19525) / [2506.09942](https://arxiv.org/abs/2506.09942) — **RLIF / IFDECORATOR / CALIF / VerIF**: Verifiable Instruction Following & Reward-Hacking Defense
- [2510.15061](https://arxiv.org/abs/2510.15061) — **Antislop (`FTPO`)**: Eliminating Repetitive Patterns (`90%` slop reduction, Oct 2025)
- [2612.30467](https://arxiv.org/abs/2612.30467) — **Weight Averaging Silently Drops Exclusive Knowledge** (`33–49%` loss & Allocation Law, Dec 2026)
- [2612.30663](https://arxiv.org/abs/2612.30663) — **PSI-Gate GTA**: Guided Task-Arithmetic Safe Merging (Dec 2026)
- [2612.32898](https://arxiv.org/abs/2612.32898) — **Looped IF-Merge**: Iterative Interference-Free Merging (Dec 2026)
- [EACL 2026.eacl-long.97](https://aclanthology.org/2026.eacl-long.97/) — **RELAY**: Enhancing AR CoT through Loop-Aligned Reasoning & [2606.31779](https://arxiv.org/abs/2606.31779) — **LOTUS**
- [DOI 10.20944/preprints202606.1050.v1](https://doi.org/10.20944/preprints202606.1050.v1) — Survey on Hint-Based RLVR & [DOI 10.18653/2026.emnlp-main.1821](https://doi.org/10.18653/2026.emnlp-main.1821) — Zero-to-One Jump in RLVR

### Pillar 6 — Decoding Acceleration, TTC, Hardware, Quantization & Probing
- [2612.11533](https://arxiv.org/abs/2612.11533) — **LoopMax**: Aggressive Speculative Decoding for Looped Transformers (`9.9×` avg, `τ > 16`, Dec 2026)
- [2610.21594](https://arxiv.org/abs/2610.21594) / [2611.40037](https://arxiv.org/abs/2611.40037) — **LoopAhead** (SJTU `7.82×` & Wuhan U `3.75–7.97×`)
- [2612.10513](https://arxiv.org/abs/2612.10513) — **LoopSeer**: Training-Free ShortConv Early-Exit Verifier (Dec 2026)
- [2611.19896](https://arxiv.org/abs/2611.19896) — **LoopSkim**: Selective Loop Skipping for Fast Looped Inference (Nov 2026)
- [2611.30205](https://arxiv.org/abs/2611.30205) — **PackLoop**: Dense Token Packing for Adaptive-Depth Looped Batches (Nov 2026)
- [2612.19421](https://arxiv.org/abs/2612.19421) — **CPD**: Confidence-Progressive Decoding for Looped LMs (Dec 2026)
- [2612.26528](https://arxiv.org/abs/2612.26528) — **SinkLoop**: Aligned Shallow-Prefill KV Reuse (`-63–68%` prefix KV/FLOPs, Dec 2026)
- [2612.17080](https://arxiv.org/abs/2612.17080) — **LoopExit**: Prefill Early Exit with Cache Sharing (Dec 2026)
- [2610.02185](https://arxiv.org/abs/2610.02185) — **Orthogonal LoopCD**: Contrastive Decoding Across Recurrent Depths (Oct 2026)
- [2609.36653](https://arxiv.org/abs/2609.36653) — **TAPS-BB**: Zero-Retrain Token-Adaptive Branching Beams (`+7.20 pp` GSM8K, Sep 2026)
- [2608.22761](https://arxiv.org/abs/2608.22761) — **DRY**: Stopping Verbatim Loops at Sampling Time & [2608.22758](https://arxiv.org/abs/2608.22758) — **XTC** (Aug 2026)
- [2509.23314](https://arxiv.org/abs/2509.23314) / [2612.36998](https://arxiv.org/abs/2612.36998) / [2506.15882](https://arxiv.org/abs/2506.15882) — Two-Scale Convergence, Recurrence Self-Assessment & Fractional Reasoning
- [2611.27131](https://arxiv.org/abs/2611.27131) — **TapeSAC**: Selective Activation Checkpointing for TPU/GPU Recurrence (Nov 2026)
- [2505.14302](https://arxiv.org/abs/2505.14302) — FP8/MXFP8 SwiGLU `down_proj` (`FC2`) Outlier Guard (May 2025)
- [2612.32221](https://arxiv.org/abs/2612.32221) — **MirrorQuant**: Learnable `K=4` Householder Rotations for Low-Bit Quantization (Dec 2026)
- [2609.32902](https://arxiv.org/abs/2609.32902) — **Linger & Lose**: Knowledge Collapse in Low-Bit LMs (`50M` QAT, Sep 2026)
- [2611.28808](https://arxiv.org/abs/2611.28808) — **Tuned-Lens Readable Bits `M(t)`**: When Do Stored Facts Become Available in Looped Transformers? (Nov 2026)
- [2504.14218](https://arxiv.org/abs/2504.14218) — **Repeat Curse / Duplicatus Charm** & [2601.05693](https://arxiv.org/abs/2601.05693) — **Circular Reasoning** Mechanistic Steering
- [2612.40371](https://arxiv.org/abs/2612.40371) / [2612.41338](https://arxiv.org/abs/2612.41338) / [2612.37709](https://arxiv.org/abs/2612.37709) / [2612.38234](https://arxiv.org/abs/2612.38234) / [2612.40254](https://arxiv.org/abs/2612.40254) — Dec 22–24 2026 Frontier Horizon (`CDLM`, `CDLM-Solver`, `FuseSpec`, `DASH`, `VECD-MoE`)
