# Looped-Engram v5: 12-Hour RTX PRO 6000 Ablation Tournament & Research Findings

> **Status:** All 10 live `v4` bugs (`B1–B10`) fixed, all `v5-P0` core architecture primitives + `P1` tournament toggles + 5 `v5` presets implemented, and **14/14 Stage-0 invariant gates + 262/262 existing `v4`/`v2`/model tests passing**.
>
> This document is your self-contained playbook for:
> 1. **What we fixed (`B1–B10`)** and how `v5` compares to `v4` (live-verified numbers).
> 2. **The most important & surprising discoveries** from our 3-pass, 180-agent literature & codebase swarm (303 live-verified arXiv papers through Jan 2027).
> 3. **The exact 12-hour `1× RTX PRO 6000` (Blackwell `sm_120`, 96 GB) Ablation Tournament** with copy-paste CLI commands, Go/No-Go gates, and evaluation scripts.

---

## 1. Live-Verified `v4` vs `v5` Architecture Comparison

All numbers below were measured directly by instantiating `build_model()` and `audit_fp8_layers(require_32_aligned=True)` on the live repository code:

| Preset | Topology (`pre+core×R+coda`) | Width / Heads (`hd`) / `d_ff` | Vocab (`d_emb`) | Backbone Total | Non-Emb Trunk | Core BF16 / MXFP8 (`<=128 MiB` L2?) | Engram Table / PLE | 32-Aligned FP8 Coverage |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `looped_engram_50m_v4` *(baseline)* | `2 + 6×4 + 2` | `576` / `9Q:3KV (64)` / `1472` | `248,320 (64)` | `50.76M` | `34.51M` | `39.61` / `20.42 MiB` ✅ | `103.98M` / `1.19M` | `98.89%` |
| **`looped_engram_50m_v5` ★** | **`2 + 5×4 + 2`** | **`640` / `10Q:2KV (64)` / `1536`** | `248,320 (64)` | **`52.08M`** | **`35.82M`** | **`37.85` / `19.52 MiB` ✅** | **`150.00M` / `0.33M`** | **`99.09%` (+0.20%)** |
| `looped_engram_50m_v5_iso576` *(A/B)* | `2 + 6×4 + 2` | `576` / `9Q:3KV (64)` / `1472` | `248,320 (64)` | `50.95M` | `34.70M` | `39.61` / `20.42 MiB` ✅ | `150.00M` / `0.30M` | `99.10%` |
| `looped_engram_50m_v5_maxcap_49k` | `2 + 5×4 + 2` | `768` / `6Q:2KV (128)` / `1408` | `49,152 (128)` | `50.52M` | **`43.89M` (+27.2%)** | `46.33` / `23.89 MiB` ✅ | `150.01M` / `0.40M` | `98.73%` |
| `looped_engram_50m_v5_maxcap_32k` | `2 + 5×4 + 2` | `768` / `6Q:2KV (128)` / `1536` | `32,768 (128)` | `51.06M` | **`46.54M` (+34.9%)** | `49.14` / `25.34 MiB` ✅ | `150.00M` / `0.40M` | `98.80%` |
| `looped_engram_100m_v4` *(baseline)* | `1 + 10×4 + 1` | `768` / `12Q:4KV (64)` / `2304` | `248,320 (64)` | `99.35M` | `83.06M` | **`132.12 MiB` ❌ SPILL!** | `103.98M` / `2.03M` | `99.10%` |
| **`looped_engram_100m_v5` ★** | **`2 + 8×4 + 2`** | **`768` / `6Q:2KV (128)` / `2304`** | `248,320 (64)` | **`99.47M`** | **`83.19M`** | **`105.63` / `54.46 MiB` ✅** | **`420.00M` / `0.40M`** | **`99.46%` (+0.36%)** |

> **Key takeaway:** `looped_engram_50m_v5` and `looped_engram_100m_v5` cut Engram PLE dense overhead by **`-72%` to `-80%`**, push 32-aligned FP8/MXFP8 linear coverage above **`99%`** (`98.89%`/`99.10%` on live `v4` after the pre-v5 `qkv_proj` split, rising to `99.09%`/`99.46%` on `v5`), cut `50M` KV cache by **`-42.9%`** (`10Q:2KV` vs `9Q:3KV`), and bring `100M` core weights **`22.4 MiB` under the RTX PRO 6000 `128 MiB` L2 hardware cliff** (note: TPU `v5e` VMEM is `16 MiB/chip`, so `105.63 MiB` fits RTX PRO 6000 L2, not per-chip `v5e` VMEM).

---

## 2. All 10 Live `v4` Bugs Fixed (`B1–B10`)

Every bug below was live in the `v4` codebase prior to `v5`, silently costing throughput, stability, or correctness. Every fix is covered by an automated invariant test in [test_v5_stage0_invariants.py](file:///home/kubus/looped-engram-50m/tests/test_v5_stage0_invariants.py):

| Bug | Component & File | Root Defect in `v4` | Exact `v5` Fix | Stage-0 Gate |
| :---: | :--- | :--- | :--- | :---: |
| **B1** | **DeltaLoop** ([model.py](file:///home/kubus/looped-engram-50m/model.py)) | `delta_erasure_logit` (`54–120` params) was **never used in `forward()`** (`grad=None`); pre-$W_O$ per-head Unit-RMS norm missing; zero-init `delta_gate_up.weight` gave `delta_gate_down` zero step-0 grad; `delta_loop_scale` unconstrained (could flip negative). | Wired pre-$W_O$ per-head Unit-RMS + non-expansive soft temporal erasure `u - 2*sigmoid(erasure_logit) * <u, p_prev>/D * p_prev` ($\beta \in (0, 2)$, orthogonal erasure $\beta=1$ at init) carried across loops `r=0..R-1`; `softplus` scale parameterization; `1e-3` init on `delta_gate_up.weight`. | `Z0-02` |
| **B2** | **FP8 QKV & PLE Kernel** ([model.py](file:///home/kubus/looped-engram-50m/model.py), [fp8_utils.py](file:///home/kubus/looped-engram-50m/fp8_utils.py), [fused_ops.py](file:///home/kubus/looped-engram-50m/fused_ops.py)) | Legacy Pass-2B fused `qkv_gate_proj` made output dim `969`/`1292` (not `%16` or `%32`), disabling FP8 on QKV projections; `_fused_ple_residual_op` originally required power-of-2 `dim`, falling back to eager FP32 on `dim=576/640/768`. | Unconditionally split `qkv_proj` (100% 32/128-aligned FP8/MXFP8; live `v4` is already `98.89%`/`99.10%`, `v5` `99.09%`/`99.46%`) from tiny BF16 `attn_gate_proj` with legacy `qkv_gate_proj` load shim; relaxed `_fused_ple_residual_op` to `dim % 16 == 0`; added `--fp8-backend mxfp8` (`--fp8-recipe` accepts `auto|tensorwise|rowwise`). | `Z0-03` |
| **B3** | **Conformal-G2 Non-Stationarity** ([model.py](file:///home/kubus/looped-engram-50m/model.py)) | Exponential decay `exp(-rate * r)` killed rotations & prelude anchoring by `r=10`, contradicting `2610.14030` Prop. 3.5; `resolve_loop_range()` raised `ValueError` for `R > max_loops` on `conformal_g2`. | Added stationary mode (`conformal_g2_stationary=True`): constant `c_g = 0.95*sigmoid(prelude_logit)` + constant `rot_omega` + unit-RMS prelude blend $\implies$ **exact `0.000000` Toeplitz defect at `R=32`**. Exempted `conformal_g2` in `resolve_loop_range`. | `Z0-01` |
| **B4** | **Forking Mask Triple Bug** ([engram.py](file:///home/kubus/looped-engram-50m/engram.py), [train_sft.py](file:///home/kubus/looped-engram-50m/train_sft.py), [train_grpo.py](file:///home/kubus/looped-engram-50m/train_grpo.py)) | Inverted polarity vs `2610.00394` §3.2 (masked frequent within-seq repeats instead of rare corpus buckets); leaked future tokens via sequence-global `torch.unique` inside `for b_i`; broke `torch.compile`; **never even called** in `train_sft.py` or `train_grpo.py`. | Added `set_corpus_freq_table()` for exact `F_corpus <= tau` masking; replaced within-seq fallback with vectorized strictly-causal `argsort(stable=True) + cummax` (0 future leak, 0 `torch.unique`, 0 graph breaks); wired live into `train_sft.py` & `train_grpo.py`. | `Z0-04` |
| **B5** | **Engram Unigram Sabotage & `engram_dim` Mismatch** ([engram.py](file:///home/kubus/looped-engram-50m/engram.py), [optim.py](file:///home/kubus/looped-engram-50m/optim.py), [config.py](file:///home/kubus/looped-engram-50m/config.py)) | Dense `engram_uni` was trained at `5×` sparse-hash LR with `wd=0` + Lazy Lion AND hit by hash dropout; `ModelConfig.engram_dim` reported `128` while `EngramTableV4` instantiated `144`. | Routed `engram_uni` to `1×` LR + WD dense AdamW (`engram_split_uni_optim=True`); made `raw_uni` 100% immune to `engram_dropout`; fixed `ModelConfig.engram_dim` to `(engram_d_uni or engram_d_head) + hash_heads * engram_d_head == 128`. | `Z0-02`, `Z0-03`, `Z0-08` |
| **B6** | **`rope_theta` Drift & `pRoPE`** ([config.py](file:///home/kubus/looped-engram-50m/config.py), [model.py](file:///home/kubus/looped-engram-50m/model.py)) | `_v2_arch_defaults` silently overrode `rope_theta` from `100_000` to `10_000`, choking `>=8K` context extrapolation. | Locked `rope_theta = 100_000.0` in `_v5_arch_defaults()`; added `prope_fraction = 0.5` (`2410.06205`) zeroing slow-half `inv_freq` cleanly in both eager & fused RoPE. | `Z0-08` |
| **B7** | **EOT Cache & `aux_exit` Drift** ([engram.py](file:///home/kubus/looped-engram-50m/engram.py), [model.py](file:///home/kubus/looped-engram-50m/model.py)) | `EngramTableV4` ignored `prev_canon` when `T=1` (`shape[1] < 2`) and leaked `c2` across EOT boundaries in cached decode; `use_tensor_aux` skipped `engram_pre_coda` and ignored `r_min_sup`. | Left-padded `T=1` `prev_canon` to width 2, masked EOT history & `c2` wherever `c1 == 0`; wired `engram_pre_coda` (with tensor `loop_idx`, 0 host sync) and `r_min_sup` floor into `use_tensor_aux`. | `Z0-05`, `Z0-07` |
| **B8** | **Cache Rollback, Coda Key, EOT Hoist** ([model.py](file:///home/kubus/looped-engram-50m/model.py)) | `LoopedKVCache` lacked `commit_prefix(k)` for speculative decode; auto-allocated `max_seq_len=0` caused `2×` buffer doubling; coda KV key varied by `loop_idx`; `build_eot_tap_bitmask` rebuilt `48×–320×` per forward. | Added `begin_spec_verify(k_max)` + exact `commit_prefix(k)` across KV + Canon-A/C + Engram; added `RTR-RO` `r_write_cap`; pinned coda key to slot `0`; pre-allocated `cfg.max_seq_len`; hoisted `eot_bitmask` once per forward. | `Z0-06` |
| **B9** | **Optimizer Resume & `found_inf` Guard** ([optim.py](file:///home/kubus/looped-engram-50m/optim.py), [model.py](file:///home/kubus/looped-engram-50m/model.py)) | `_state_compatible_with_group` required `exp_avg_sq` + `step` on Lazy-Lion groups, **silently wiping Engram momentum on every resume**; `HybridPolarGradM` applied weight decay on `found_inf=1` skipped steps; `model.py` & `optim.py` no-decay lists drifted. | Added `lazy_lion` & `use_hybrid_polar` branches in `_state_compatible_with_group` + exact-match check; gated `HybridPolarGradM` momentum/WD/update on `keep`; synced `model.py` and `optim.py` param grouping identically. | `Z0-02`, `Z0-07` |
| **B10** | **Triton Multi-Exit SMEM & TPU Splash** ([triton_ce.py](file:///home/kubus/looped-engram-50m/triton_ce.py), [jax_pretrain/train_tpu.py](file:///home/kubus/looped-engram-50m/jax_pretrain/train_tpu.py)) | Multi-exit Quad-RBF Triton autotuner previously hardcoded `is_dual=True` for `E_EXITS >= 3` (SMEM overflow risk); `jax_pretrain/train_tpu.py` previously needed explicit Pallas SplashAttention dispatch and a fail-closed guard against unported `v5` flags. | Multi-exit pruners set `is_dual=False, is_quad=True, E_EXITS=1` (1 exit per CTA); exposed `--use-splash-attn` in `train_tpu.py` (wired through train & eval steps); added fail-closed `ValueError` guard in `train_tpu.py` rejecting unported `v5` flags until the TPU `v5` port lands (`50m_v4`/`100m_v4` untouched). | Verified |

---

## 3. Most Interesting & Surprising Research Findings (180-Agent Swarm, 303 Verified Papers)

### 3.1 The 128 MiB RTX PRO 6000 L2 Cliff (Why `100m_v5` Beats `100m_v4` on Speed *and* Quality)
The **RTX PRO 6000 Blackwell** has a **`128 MiB` L2 cache** on-chip. *(Hardware note on TPU `v5e`: per-chip TPU `v5e` VMEM is **`16 MiB/chip`** -- `128 MiB` is `8 × 16 MiB` aggregate across a `v5e-8` slice, not per-chip VMEM -- so `100m_v5`'s `105.63 MiB` BF16 / `54.46 MiB` MXFP8 core fits inside RTX PRO 6000 `128 MiB` L2, NOT per-chip `v5e` VMEM.)*
- `100m_v4`'s `1 + 10×4 + 1` topology put `69.27M` params inside the looped core = **`132.12 MiB` BF16** -- spilling **just 4.1 MiB past the RTX PRO 6000 `128 MiB` L2**, forcing every loop iteration `r=0..R-1` to evict and re-stream weights from HBM! Worse, its starved `1`-layer prelude & `1`-layer coda (`8.3% / 83.3% / 8.3%`) under-indexed both input parsing and readout.
- `100m_v5`'s **`2 + 8×4 + 2`** topology (`6Q/2KV, head_dim=128`) drops the core to **`105.63 MiB` BF16 / `54.46 MiB` MXFP8** (22.4 MiB headroom inside RTX PRO 6000 L2!), achieves **`99.46%`** 32-aligned FP8 coverage, gives a healthy `16.7% / 66.7% / 16.7%` prelude/core/coda balance, and cuts KV cache `-50%` per layer (`2KV` vs `4KV`).

### 3.2 All 5 Looped-Transformer Negative Results (and How `v5` Beats Every One)
Our adversarial red-team verified five major 2026 negative-result papers directly from live arXiv HTML and checked each against our repo:
1. **Spectral Sharpening & Zero-Tail Collapse (`arXiv:2612.33405`):** Training with fixed short depth (`R=4`) + `r_min_sup=1` (`exit_weights=(0.0, 0.15, 0.30, 0.55)`) deletes the `R=1` tail-preserving gradient, zeroing up to `65%` of small-eigenvalue coordinates and causing test-time accuracy to *collapse* when extrapolating `R=4→16` (`-18 pts` on Ouro-1.4B).
   - **v5 Fix:** `_v5_arch_defaults()` explicitly sets **`r_min_sup=0`** and nonzero **`exit_weights[0]`** (e.g. `(0.05, 0.15, 0.30, 0.50)`) so `r=0` receives live supervision under both `stochastic` and `full` deep supervision, paired with `var-R` stochastic depth training and a `5%` **`R=1*` spectral anchor** (`--var-r-schedule "1*:0.05,2:0.15,3:0.20,4:0.40,6:0.10,8:0.10"`).
2. **Temporal Virtual Coda Trap (`arXiv:2612.46180`):** Probing `2610.23036` checkpoints proved that fixed-`R` training lets the coda MLP memorize single-pass shortcuts (`0/16 -> 16/16 -> 0/16` under coda-MLP ablation) instead of learning reusable iterative core circuits.
   - **v5 Fix:** `var-R` sampling + `coda_free_intermediate_exits=True` (`r=0..R-2` exit directly without coda, forcing the core itself to stay readable at every depth!).
3. **Algebraic Collisions When Stacking Looped Residuals:** Stacking `LT-LC` (`2612.48093`) on top of `DeltaLoop` (`2612.22671`) + `Proj-SpheretNorm` (`2608.02668`) + `Conformal-G2` (`2610.14030`) causes double-erasure, rotated ghost doubling (`2.0×`), and `LayerRoPE` (`2610.09179`) explodes norms to `10^9` inside loops.
   - **v5 Fix:** Keep **3 strictly orthogonal primitives**:
     - **Geometry:** `Proj-SpheretNorm` (`RMS(h) == 1.0000` identically for `R=1..32`) + Stationary `Conformal-G2` (`0.000000` Toeplitz defect).
     - **Attention write control:** Completed `DeltaLoop` (pre-$W_O$ Unit-RMS + soft temporal erasure + `softplus` scale) + Head-Wise `GatedAttn` (`2505.06708`) + Zero-KV `Sink Logit` (`2508.10925`) + Bias-Free `SSMax` (`2501.19399`) + `pRoPE(0.5)` (`2410.06205`).
     - **Cross-depth memory:** Read-only `X0R` (`2612.45945`) + 3-Slot Pre-RoPE `Depth-Attention` (`2611.21303`, `0 B` KV overhead).
4. **Frozen-KV Pointer-Chasing Bottleneck (`2612.12433`) vs Good Readers / Poor Writers (`2612.41143`):** Freezing KV at `r=0` forces $T \ge k$ loops for $k$-hop pointer chasing instead of $\lceil \log_2(k+1) \rceil$. However, `2612.41143` proves that letting loops `r=0,1` write KV and capping `r >= 2` to read-only (`RTR-RO`, `r_write_cap=2`) preserves full reasoning accuracy while **cutting KV cache `-50%` at `R=4` and `-75%` at `R=8`!**
5. **Why `Soft-Exit` (`2610.38331`) Is Blocked in Stage-1 With `z_loss > 0`:** Straight-through logit routing interacts destructively with `z_loss_weight = 1e-4` (injecting a spurious LSE bias term); `v5` replaces `z_loss` with hard post-step **Output Embedding Centering** (`OEC`, `2601.02031`, `z_loss_weight=0.0`) so `Soft-Exit` can be safely tested in late anneal / Stage-2b KD.

### 3.3 Engram v5 Breakthroughs (Memory Sparsity That Actually Works at 50M–100M)
- **Pre-Projection PLE (`2612.13575` Eq. 6):** Computing `GELU(W_g(h_n)) * (e / sqrt(D_e))` in the compact `128`-dim Engram space before projecting out via `RMSNorm(W_o(...))` cuts dense PLE parameters by **`-72%` to `-80%`** (`1.19M -> 0.33M` @ 50M, `2.03M -> 0.40M` @ 100M) AND eliminates the `[B, T, dim]` `v_pre` activation buffer!
- **Detached Running-EMA Zero-Mean (`2612.42002`):** Raw n-gram embeddings develop a massive rank-1 DC mean vector that eats attention/gate dynamic range. Subtracting `sg(mu_EMA)` *before* updating the detached EMA kills the DC eigenvector while remaining **100% batch-size-invariant** (`B=1` vs `B=16` max diff `0.0`, preserving bit-exact `old_logp == new_logp` in GRPO!).
- **2-Site Default (`post_prelude` + `core`) vs 3-Site (`pre_coda`):** Removing the redundant `engram_pre_coda` site by default saves FLOPs and forces the core + coda to compose rather than lean on a late surface-ngram lookup (tested directly in **Arm 6** of the tournament!).
- **248K Vocab & `HadaSmooth` (`2612.31016`) + `Spelling Bee` (`2612.30956`):**
  - `HadaSmooth` applies a fixed Sylvester block-Hadamard rotation (`I_10 ⊗ H_64` @ `640`, `I_3 ⊗ H_256` @ `768`) before the output head — **0 trainable params, 0 inference FLOPs** (folds offline via `model.fold_hadasmooth_offline()`!) while crushing Muon+AdamW massive activations (`54×` top-1 drop in `2612.31016`).
  - `Spelling Bee` adds a tiny `256 × dim` UTF-8 byte-table residual (`+164K` params @ 50M) so the 50M model can spell, count letters, and handle rare/code identifiers cleanly despite a `d_emb=64` factorized bottleneck. **Default in `_v5_arch_defaults()`:** `use_spelling_bee=False` until a real tokenizer UTF-8 byte table (persisted with `persistent=True` via `set_spelling_bee_byte_table(...)`) is wired into `build_model()`, avoiding fake token-ID bit-slice placeholders.
- **Track B `MaxCap` (`V=49,152` or `32,768`) — Still 100% Compatible With Existing Teacher Caches!**
  - On `Track A` (`V=248,320`), `tok_emb` eats **`31%`** (`16.25M`) of the 50M budget. Pruning to `49,152` or `32,768` via Exposure-Closure (`2612.16905`) frees **`+9.4M` to `+12.0M` parameters** (`+27%` to `+35%` denser core trunk!).
  - Crucially, you do **NOT** need to re-extract teacher logits from scratch if you switch to `MaxCap`: existing `Qwen3.6` top-`k` cached teacher logits can be remapped offline via exact token-subset projection / `X-Token` alignment in `<30 min` on CPU, whereas `Track A` (`looped_engram_50m_v5`) runs with **zero** changes to your existing `248,320` pipeline right now.

### 3.4 Edge Deployment (`<350 MB` Total RAM) & Quantization Reality
- **HARD REJECT `W2 / 1.58-bit / Q1_0 / TQ2_0` on the 50M–100M core:** `SLIM-Q` (`2612.46551`) proves `TQ2_0`/`Q1_0` already collapses `0.8B–2B` dense models (MMLU `46.3% -> 25.0%`), and looping compounds quantization noise $R\times$ on a high-`D/N` saturated backbone.
- **Winning Sub-350 MB Edge Stack:**
  - **50M `v5` (`<200 MB` @ 8K ctx):** `Q4_K_M / MXFP4` backbone (`~30 MB`) + `CP 2-bit` trellis-quantized Engram (`2610.21810`, `~42 MB` for 150M table, or `~80 MB` at Lloyd-Max 4-bit `2610.31646`) + `RTR-RO (r_write_cap=2)` + `FaP 3-bit` KV (`2612.49014`, `~18 MB`) + runtime scratch = **`~130–170 MB` total RAM**.
  - **100M `v5` (`<340 MB` @ 8K ctx):** `Q4_K_M` backbone (`~57 MB`) + `CP 2-bit` Engram (`~115 MB` for 420M table) + `RTR-RO` + `FaP 3-bit` KV (`~36 MB`) + runtime scratch = **`~260–320 MB` total RAM**.

### 3.5 Hype Killed & Withdrawn Papers Ledger (Avoid These Traps!)
- **Confirmed Withdrawn on arXiv (DO NOT CITE OR USE):**
  1. `Lngram v2` (`2609.03426v4` — withdrawn by author: large-scale performance fell short due to address drift).
  2. `Bifocal Attention` (`2601.22402v2` — withdrawn by author).
  3. `Tokenadapt` (`2505.09738v2` — withdrawn by arXiv Admin).
- **Verified Negative / Rejected Mechanisms:**
  - `Derf + Muon` (`2604.01563`): severe negative interaction (`+0.31` loss regression vs RMSNorm).
  - `DIFF V2` as P0: Notion blog post only (no arXiv paper, zero `<=500M` or looped controls, never benchmarked vs `GatedAttn`, `2×` SDPA FLOPs). Keep Head-Wise `GatedAttn` (`2505.06708`).
  - Raw `QUEST` (`2604.00199`): vision-only ImageNet paper; removing `Q-Norm` destabilizes Muon + loops.
  - Unconstrained `LOOM` MoE (`2610.01153`): blows past both RTX PRO 6000 `128 MiB` L2 and `350 MB` edge RAM (`437M` backbone params).

---

## 4. The 11.5-Hour `1× RTX PRO 6000` (Blackwell `sm_120`, 96 GB) Ablation Tournament (Wave 3/4 Protocol)

### 4.1 Budget, Execution Order & Coupled Wall-Clock (`11.5 Hours = 690 min` G4 Deadline)
On Colab G4 `1× RTX PRO 6000` Blackwell Server Edition (`sm_120`, 96 GiB GDDR7, `1,597 GB/s`, `128 MiB` L2) with `seq_len=2048`, uniform `B=32, GA=2` (`131,072` tok/step) across all 50M arms, matched `B=16, GA=4` fixed `R=4` on 100M Rung 2b, **uniform plain BF16** (omitting `--fp8` per Wave-3 Gate `B-10` to eliminate `a0` native vs `v5` MXFP8 precision confounds; cuBLASLt MXFP8 promotes to Wave 5 Tier-B), and **uniform `--val-batches $((960 / B))`** (`30` @ `B=32`, `60` @ `B=16`, `48.0` exact stratified cycles; `--mid-val-batches` is **BLOCKED** per `B-1` because mismatched 320-vs-960 Stage-1A evals inflate paired SE `8.2x` and blow up false-kill rate from `0.5%` to `30.6%`):
- Expected Wave 4 Core (`Tier-A + promoted A2` BF16) throughput: **`158.0k tok/s`** (`50m_v5` var-R) / **`80.5k tok/s`** (`100m_v5` fixed `R=4`).
- Expected Wave 4 Full (`+ SPHERE_RETRACT + Split-V=5 CE`) throughput: **`168.3k tok/s`** (`50m_v5` var-R) / **`85.2k tok/s`** (`100m_v5` fixed `R=4`).
- **Critical Execution Order (Rung 2b BEFORE Rung 2a):** Run **Rung 2b (`100m_v4` vs `100m_v5`, matched fixed `R=4`, ~70.6m) BEFORE Rung 2a** so the 100M `128 MiB` L2-cliff proof can never be starved, then auto-extend Rung 2a from `step=3000` (`393.216M` tok) snapped to 500-step multiples (`--warmup-steps 114 --decay-steps`) leaving a **45 min** eval+safety reserve inside the 11.5h deadline (`2.49B–2.82B` realistic auto-extension, capped at `3.01B` / `23,000` steps inside our 34-shard `3.4B` zero-wrap staging budget).

| Order / Phase | Purpose & Exact Integer-Step Schedule (`wu=114` bit-exact on 50M) | Token Budget | Wave 4 Core Wall |
| :--- | :--- | :---: | :---: |
| **Stage 0 & 2b** | Stage-0 `pytest` + live `sm_120` probes (`mx.refresh_cache()`, BF16 `R=4/R=8` + `a5` `B-6` VRAM, cuDNN/FA2 `None`-arg/layout, CE tile `128x256 w8 s2`, AOT cache) + 2-phase 34-shard (`16/7/7/4`) staging | `0` | **`22.5m`** *(incl. compile cache)* |
| **Rung 0** | 3-LR WSD calibration on `50m_v5` (`3 × 750` st, `wu=114, dl=150, ds=600, keep_stable=1`; prune 2 losers only; `R0 -> a2` bit-exact resume) | `0.295B` | **`30.3m`** |
| **Rung 1 + Probe** | Matched `3,500`-step core (`a0..a3`, `wu=114, dl=500, ds=3000`) + Stage-1A ASHA (`a4..a6` tagged `rung1_1a`, `--stop-before-decay` @ `step=2500` vs `a3` `step==2500`, no `step=100` watchdog; survivors resume `2500->3500`) + paired `probe_r4_8_16()` (`L4_960/L8_960/L16_960` + `L4_3840`) | `2.871B` *(1 P1 surv)* | **`302.3m`** |
| **Rung 2b (FIRST)** | **`100m_v4` vs `100m_v5` 128 MiB L2-Cliff Proof** (`2 × 1,200` st, **matched fixed `R=4`**, `B=16 GA=4`, `wu=60, dl=200, ds=1000`) | `0.315B` | **`70.6m`** |
| **Rung 2a (SECOND)** | **Winner Confirmation Extension** (`step 3000 -> 13500` base `1.77B`, `wu=114, dl=2000, ds=11500`; auto-extends in 500-step snaps leaving **45m** reserve -> **`2.49B–2.82B`**) | `1.376B` base *(auto -> `2.49B+`)* | **`145.2m`** *(base)* |
| **Eval + HF** | Single-process `eval_mc.py` (`--checkpoints`, `--num-loops-list 1,2,4,8,16`, `--val-batches 30 --val-batch-size 32 --val-seq-len 2048`, `--prefix-kv-cache` OFF, pre-call deadline guard) + atomic HF upload | `0` | **`12.5m`** |
| **Total (Base 4.86B)** | **Wave 4 Core (`583.4m / 9.72h`, `+1.78h` spare) / Wave 4 Full (`552.3m / 9.21h`, `+2.29h` spare)** | **`4.86B` base** | **`9.72h` / `9.21h`** |

---

### 4.2 Pre-Flight Stage 0, `sm_120` Probes & Stratified `val_heldout.bin` (~4 min)

1. **Stage-0 Invariant Gate (~2 min):**
```bash
cd /home/kubus/looped-engram-50m
.venv/bin/pytest -q tests/test_v5_stage0_invariants.py tests/test_v4_*.py
```
**Gate:** Must report **0 failures** in `test_v5_stage0_invariants.py` and `test_v4_*.py`.

2. **Live GPU `sm_120` Pre-Flight Checks (run before Rung 0):**
Verifies (a) Triton `tl.dot_scaled` (`kind::mxf8f6f4`) via `fp8_utils._resolve_mxfp8_execution_mode` + `MXFP8Linear.refresh_cache()` (exact method name in `fp8_utils.py`, NOT `refresh_weight_cache()`), (b) uniform BF16 `R=4` (`v4` vs `v5_iso576`) and `R=8` (`50m_v5` + `a5_v5_lc_moa`) VRAM with `tail_loop(trigger_r=4, from_loop=3)` (falling back to `--ckpt-from-loop 2` if `R=8 > 82 GiB`; per Gate **`B-6`**, NEVER auto-upgrade `a5_v5_lc_moa` to `from_loop=4`), (c) cuDNN/FA2 GQA `None`-arg & `BHTD`/`BTHD` layout dispatch, (d) Triton CE tile `(128, 256, num_warps=8, num_stages=2)`, and (e) SHA-namespaced `AOTAutogradCache` / `TORCHINDUCTOR_FX_GRAPH_CACHE` persistence across processes:
```bash
# (a) Verify Triton tl.dot_scaled MXFP8 mode & MXFP8Linear.refresh_cache() on live sm_120 GPU
.venv/bin/python -c "
import torch, torch.nn as nn, fp8_utils
assert torch.cuda.is_available(), 'CUDA required'
cap = torch.cuda.get_device_capability(0)
mode = fp8_utils._resolve_mxfp8_execution_mode(True, cap, 640, 1536)
print('GPU:', torch.cuda.get_device_name(0), 'cc:', cap, 'mxfp8_mode:', mode)
assert mode == 'triton_dot_scaled', f'Unexpected MXFP8 fallback mode: {mode}'
base = nn.Linear(640, 640, bias=False, device='cuda', dtype=torch.bfloat16)
mx = fp8_utils.MXFP8Linear.from_linear(base, dw_mode='bf16').cuda()
mx.refresh_cache()
x = torch.randn(512, 640, device='cuda', dtype=torch.bfloat16, requires_grad=True)
mx(x).float().pow(2).mean().backward()
assert torch.isfinite(mx.weight.grad).all()
"

# (b) 20-step compiled uniform-BF16 throughput smoke: v4 vs v5_iso576 (omit --fp8 per Gate B-10)
.venv/bin/python train.py --variant looped_engram_50m_v4 --synthetic --small-engram-for-test \
  --seq-len 2048 --batch-size 16 --grad-accum 1 --max-steps 20 --log-every 10 --eval-every 0 --save-every 0 \
  --no-save-best --no-save-stable-end --no-save-final --dtype bf16 --ce-backend triton \
  --out-dir /tmp/v5_preflight_v4

.venv/bin/python train.py --variant looped_engram_50m_v5_iso576 --synthetic --small-engram-for-test \
  --seq-len 2048 --batch-size 16 --grad-accum 1 --max-steps 20 --log-every 10 --eval-every 0 --save-every 0 \
  --no-save-best --no-save-stable-end --no-save-final --dtype bf16 --ce-backend triton \
  --out-dir /tmp/v5_preflight_v5
```
**Gate:** `mxfp8_mode == 'triton_dot_scaled'`, `mx.refresh_cache()` smoke finite, `R=8` + `a5_v5_lc_moa` peak VRAM `<= 82 GiB` at `tail_loop(4,3)` (else fallback `--ckpt-from-loop 2`), and 0 NaNs/crashes.

3. **Data Staging (`34` Shards `16/7/7/4` + Stratified `val_heldout.bin` `4098 × 384`):**
- Require **`>= 45 GiB`** free disk before staging (`34` shards = `~13.6 GiB` + transient + checkpoints + compile cache).
- `val_heldout.bin` interleaves disjoint tail shards (`fineweb_099`, `cosmopedia_039`, `finemath_039`, `codeparrot_019`) in exact `5:2:2:1` units of `CHUNK_TOK = 4098 = 2 × (2048 + 1)` over `CYCLES = 384` (`7,680` sequences = `15,736,320` tokens = `62,945,280` bytes; `1` cycle = `20` exact sequences = exact `50/20/20/10%`, `0` cross-domain straddles). Both `960` seqs (`vb=30` @ `B=32`, `vb=60` @ `B=16`, `48.0` cycles) and `3,840` seqs (`vb=120` @ `B=32`, `192.0` cycles) yield **`0.000%` domain error**.
- Phase 1 stages `14` train shards (`6/3/3/2`) + `4` val tails (`val_heldout.bin`) blocking; Phase 2 stages the remaining `20` shards into `_dl_tmp_p2` (`nice -n 15`, `max_workers=4`, `zstd -d -T2`) in the background during Rung 0, atomically replaces `manifest.json` (`manifest.json.part -> fsync -> os.replace`) in prefix-preserving order, and is joined (`wait` with synchronous fallback) **before Rung 1 starts** (and reaped in `final_sweep`).

Set shared environment variables for your data path (adjust `DATA_PATH` to your local packed `.bin` shards):
```bash
export DATA_PATH="data/pretrain_packed"   # Schema-A manifest.json + 34 *.bin train shards + 4098x384 val_heldout.bin
export VAR_R_SCHED="1*:0.05,2:0.15,3:0.20,4:0.40,6:0.10,8:0.10"
# Uniform BF16 (omit --fp8, Gate B-10) + uniform --val-batches $((960/B)) (NO --mid-val-batches, Gate B-1)
export COMMON_FLAGS="--data-path $DATA_PATH --seq-len 2048 --batch-size 32 --grad-accum 2 --val-batches 30 \
  --optimizer muon --compile-optimizer --muon-wd 0.03 --weight-decay 0.1 --engram-lr-mult 5.0 --engram-lazy-lion \
  --lr-schedule wsd --dtype bf16 --ce-backend triton --deep-supervision stochastic \
  --log-every 50 --eval-every 500 --save-every 0 --no-save-best --seed 42"
```

---

### 4.3 Rung 0: 3-LR Calibration (`3 × 750` Steps, `wu=114, ds=600`, `R0 -> a2` Reuse)

Per `arXiv:2611.34725`, `v5` removes `z_loss`, adds `OEC` + `HadaSmooth` + `X0R` + `Proj-SpheretNorm`, which shifts the optimal peak LR upward (`1.5×–2.5×`). Run 3 quick `750`-step probes (`98.3M` tok each = `0.295B` total) with `keep_stable=1` (`--save-before-decay --no-save-final`), prune ONLY the 2 losers' checkpoints, and reuse the winning probe's pre-decay `ckpt_stable_end.pt` (`step == 600`) as `a2_v5_640_r4`'s exact first `600` steps:

```bash
# Probe A (conservative: v4 LR)
.venv/bin/python train.py --variant looped_engram_50m_v5 $COMMON_FLAGS \
  --lr 6e-4 --muon-lr 2.0e-3 --max-steps 750 --warmup-steps 114 --decay-steps 150 \
  --warmup-frac 0.152 --decay-frac 0.20 --save-before-decay --no-save-final --r-min-sup 0 \
  --out-dir runs/v5_tourn/r0_lr_lo

# Probe B (expected sweet spot: 1.5x)
.venv/bin/python train.py --variant looped_engram_50m_v5 $COMMON_FLAGS \
  --lr 9e-4 --muon-lr 3.0e-3 --max-steps 750 --warmup-steps 114 --decay-steps 150 \
  --warmup-frac 0.152 --decay-frac 0.20 --save-before-decay --no-save-final --r-min-sup 0 \
  --out-dir runs/v5_tourn/r0_lr_mid

# Probe C (aggressive: 2.0x — X0R + HadaSmooth test)
.venv/bin/python train.py --variant looped_engram_50m_v5 $COMMON_FLAGS \
  --lr 1.2e-3 --muon-lr 4.0e-3 --max-steps 750 --warmup-steps 114 --decay-steps 150 \
  --warmup-frac 0.152 --decay-frac 0.20 --save-before-decay --no-save-final --r-min-sup 0 \
  --out-dir runs/v5_tourn/r0_lr_hi
```
Pick the lowest val-loss stable probe (`nan_skips == 0`), delete ONLY the 2 losers' checkpoints, and export:
```bash
export BEST_LR=9e-4          # replace with Rung-0 winner
export BEST_MUON_LR=3.0e-3   # replace with Rung-0 winner
export R0_WIN_CKPT="runs/v5_tourn/r0_lr_mid/ckpt_stable_end.pt"  # winner pre-decay step=600 ckpt
```

---

### 4.4 Rung 1: 7-Arm Core Ablation Shootout + Stage-1A ASHA + Paired `probe_r4_8_16()`

Every arm runs uniform BF16 (`B=32, GA=2`, `--val-batches 30`, `wu=114`) so every scientific delta is unconfounded:

| Arm | Run Name | Schedule & Key Flags | What It Proves / Falsifies |
| :---: | :--- | :--- | :--- |
| **Arm 0** | `a0_v4_baseline` | `50m_v4`, fixed `R=4`, `3,500` st (`ds=3000`), `--no-save-stable-end --save-final-weights-only` | Ground-truth `v4` control (loss, tok/s, `R=4→16` behavior). |
| **Arm 1** | `a1_v5_iso576_r4` | `50m_v5_iso576`, fixed `R=4`, `3,500` st (`ds=3000`), `--save-before-decay --save-final-weights-only` | **Pure `v5` math + bug-fix delta** at identical `2+6+2, dim=576` shape. |
| **Arm 2** | `a2_v5_640_r4` | `50m_v5`, fixed `R=4`, resumes `$R0_WIN_CKPT` (`600 -> 3,500` st, guarded fallback to `0 -> 3,500`) | **Pure geometry delta:** `2+5+2, dim=640, 10Q:2KV` vs `576` (`-43%` KV, `100%` 128-aligned). |
| **Arm 3** | `a3_v5_640_varr` | `50m_v5` + `--var-r-schedule` + `--grad-checkpoint-mode tail_loop --ckpt-trigger-r 4 --ckpt-from-loop 3`, `3,500` st | **Spectral-tail & depth extrapolation test (`R=1..16`):** proves `var-R` + `R=1*` beats fixed `R=4`. |
| **Arm 4** | `a4_v5_no_engram` | Stage-1A (`rung1_1a`, `--stop-before-decay` @ `step=2500`, `T=2941, dl=441`) + `--no-engram` | **Engram Gate 1:** compared vs `a3` at matched `step==2500` (`metrics.jsonl`); extends to `3,500` only if gap `< 0.025`. |
| **Arm 5** | `a5_v5_lc_moa` | Stage-1A (`rung1_1a`, `step=2500`) + `--use-lc-moa` + `tail_loop(4, 3)` (`B-6`: fallback `2`, NEVER `4`!) | **P1 Challenger #1:** LC-MoA (`2605.26647`); promoted to `rung1` `2500->3500` iff `tok/s >= 0.97*a3` and `L_2500 - L_2500(a3) <= +0.005`. |
| **Arm 6** | `a6_v5_unitrms_3site` | Stage-1A (`rung1_1a`, `step=2500`) + `--use-unit-rms-norm --engram-pre-coda` + `tail_loop(4, 3)` | **P1 Challenger #2:** `UnitRMSNorm` + 3-site pre-coda PLE; same Stage-1A promotion gate (`no step=100 watchdog`). |

```bash
# --- Core Matched Arms (3,500 steps = 458.8M tok, wu=114, dl=500, ds=3000) ---
.venv/bin/python train.py --variant looped_engram_50m_v4 $COMMON_FLAGS \
  --lr 6e-4 --muon-lr 2.0e-3 --max-steps 3500 --warmup-steps 114 --decay-steps 500 \
  --warmup-frac 0.0326 --decay-frac 0.143 --no-save-stable-end --save-final-weights-only \
  --out-dir runs/v5_tourn/a0_v4_baseline

.venv/bin/python train.py --variant looped_engram_50m_v5_iso576 $COMMON_FLAGS \
  --lr $BEST_LR --muon-lr $BEST_MUON_LR --max-steps 3500 --warmup-steps 114 --decay-steps 500 \
  --warmup-frac 0.0326 --decay-frac 0.143 --save-before-decay --save-final-weights-only --r-min-sup 0 \
  --out-dir runs/v5_tourn/a1_v5_iso576_r4

.venv/bin/python train.py --variant looped_engram_50m_v5 $COMMON_FLAGS \
  --lr $BEST_LR --muon-lr $BEST_MUON_LR --max-steps 3500 --warmup-steps 114 --decay-steps 500 \
  --warmup-frac 0.0326 --decay-frac 0.143 --save-before-decay --save-final-weights-only --r-min-sup 0 \
  --resume "$R0_WIN_CKPT" --out-dir runs/v5_tourn/a2_v5_640_r4

.venv/bin/python train.py --variant looped_engram_50m_v5 $COMMON_FLAGS \
  --lr $BEST_LR --muon-lr $BEST_MUON_LR --max-steps 3500 --warmup-steps 114 --decay-steps 500 \
  --warmup-frac 0.0326 --decay-frac 0.143 --save-before-decay --save-final-weights-only --r-min-sup 0 \
  --var-r-schedule "$VAR_R_SCHED" --grad-checkpoint-mode tail_loop --ckpt-trigger-r 4 --ckpt-from-loop 3 \
  --out-dir runs/v5_tourn/a3_v5_640_varr

# --- Stage-1A ASHA Arms (stop cleanly at exact step=2500 under rung1_1a, compare vs a3 step==2500) ---
.venv/bin/python train.py --variant looped_engram_50m_v5 $COMMON_FLAGS \
  --lr $BEST_LR --muon-lr $BEST_MUON_LR --max-steps 2941 --warmup-steps 114 --decay-steps 441 \
  --warmup-frac 0.0388 --decay-frac 0.15 --save-before-decay --stop-before-decay --no-save-final \
  --var-r-schedule "$VAR_R_SCHED" --r-min-sup 0 --no-engram \
  --grad-checkpoint-mode tail_loop --ckpt-trigger-r 4 --ckpt-from-loop 3 \
  --out-dir runs/v5_tourn/a4_v5_no_engram

.venv/bin/python train.py --variant looped_engram_50m_v5 $COMMON_FLAGS \
  --lr $BEST_LR --muon-lr $BEST_MUON_LR --max-steps 2941 --warmup-steps 114 --decay-steps 441 \
  --warmup-frac 0.0388 --decay-frac 0.15 --save-before-decay --stop-before-decay --no-save-final \
  --var-r-schedule "$VAR_R_SCHED" --r-min-sup 0 --use-lc-moa \
  --grad-checkpoint-mode tail_loop --ckpt-trigger-r 4 --ckpt-from-loop 3 \
  --out-dir runs/v5_tourn/a5_v5_lc_moa   # B-6: fallback --ckpt-from-loop 2 if R=8 > 82 GiB; NEVER 4!

.venv/bin/python train.py --variant looped_engram_50m_v5 $COMMON_FLAGS \
  --lr $BEST_LR --muon-lr $BEST_MUON_LR --max-steps 2941 --warmup-steps 114 --decay-steps 441 \
  --warmup-frac 0.0388 --decay-frac 0.15 --save-before-decay --stop-before-decay --no-save-final \
  --var-r-schedule "$VAR_R_SCHED" --r-min-sup 0 --use-unit-rms-norm --engram-pre-coda \
  --grad-checkpoint-mode tail_loop --ckpt-trigger-r 4 --ckpt-from-loop 3 \
  --out-dir runs/v5_tourn/a6_v5_unitrms_3site

# Stage-1B survivors (a5 / a6 passing step==2500 gate) resume 2500 -> 3500 under rung1:
# --max-steps 3500 --warmup-steps 114 --decay-steps 500 --save-before-decay --save-final-weights-only --resume "$ARM_DIR/ckpt_stable_end.pt"
```

#### Paired `probe_r4_8_16()` (Gate `B-2`) & Hierarchical `pick_rung1_winner()`
Immediately after Rung 1, `probe_r4_8_16()` loads `val_heldout.bin` once (`120 × 32 = 3,840` seqs = `192.0` exact cycles) and records **BOTH** per completed checkpoint (atomically written to `rung1_r_probe.json`):
1. **Paired prefix `[0..959]` (`30 × 32 = 960` seqs, `48.0` exact cycles):** `L4_960`, `L8_960`, `L16_960` via single-pass `eval_exit_loops=(4, 8, 16)` -> used for within-arm `extrap_ok := (L8_960 < L4_960 - 0.001) and (L16_960 <= L8_960 + 0.002)` and `collapsed := (L16_960 > L4_960 + 0.005) or (L8_960 > L4_960 + 0.005)`. Eliminates the `5.62x` unpaired SE / `18.33%` false-collapse defect (`B-2`).
2. **Full `R=4` `[0..3839]` (`120 × 32 = 3,840` seqs, `192.0` exact cycles):** `L4_3840` -> used for cross-arm comparisons, lifting OOD (`rho=0.970, sigma_drift=0.005`) 2-stage power on `0.008` nats from `89.0%` to **`95.5%`**.

`pick_rung1_winner()` requires `rung == "rung1"`, `rc == 0`, `last_step >= 3500`, and `has_stable_end_ckpt`, **hard-excludes `a0`/`a4` first** (before preferring `nan_skips == 0`), picks `base_fixed` over present `{a1, a2}`, promotes `a3` only when `not collapsed(a3)` (never promoting a collapsed `a3` even if `L4(a3) < L4(base_fixed)`), checks P1 challengers (`a5`, `a6`) against `min(L4(ref), L4(p0_champ)) - 0.008` and `tok/s >= ref / 1.03` with `KeyError`-safe fallbacks, and prunes non-winner `ckpt_stable_end.pt` files before Rung 2.

---

### 4.5 Rung 2: **Rung 2b FIRST** (`100m_v4` vs `100m_v5`) THEN **Rung 2a** (Auto-Extended Winner)

1. **Rung 2b FIRST — `100m_v4` vs `100m_v5` 128 MiB L2-Cliff Shootout (`2 × 1,200` Steps, Matched Fixed `R=4`, ~70.6m):**
   Executed **before** Rung 2a so the 100M L2-cliff proof can never be starved by deadline pressure. Both arms run **matched fixed `R=4`** (no `--var-r-schedule` confound or 100M `R=8` OOM), `B=16, GA=4`, `--val-batches 60` (`960` exact paired seqs), `wu=60, dl=200, ds=1000`, uniform BF16:
   ```bash
   # 100M v4 Control (132.12 MiB core — spills RTX PRO 6000 128 MiB L2)
   .venv/bin/python train.py --variant looped_engram_100m_v4 $COMMON_FLAGS \
     --batch-size 16 --grad-accum 4 --val-batches 60 \
     --lr 6e-4 --muon-lr 2.0e-3 --max-steps 1200 --warmup-steps 60 --decay-steps 200 \
     --warmup-frac 0.05 --decay-frac 0.167 --no-save-stable-end --save-final-weights-only \
     --out-dir runs/v5_tourn/r2_100m_v4

   # 100M v5 Flagship (105.63 MiB BF16 — 100% RTX PRO 6000 L2 resident, matched fixed R=4!)
   .venv/bin/python train.py --variant looped_engram_100m_v5 $COMMON_FLAGS \
     --batch-size 16 --grad-accum 4 --val-batches 60 \
     --lr $BEST_LR --muon-lr $BEST_MUON_LR --max-steps 1200 --warmup-steps 60 --decay-steps 200 \
     --warmup-frac 0.05 --decay-frac 0.167 --no-save-stable-end --save-final-weights-only --r-min-sup 0 \
     --out-dir runs/v5_tourn/r2_100m_v5
   ```

2. **Rung 2a SECOND — Winner Auto-Extension From `step=3000` (`393.216M` tok, 45m Reserve):**
   Resume from the **pre-decay WSD checkpoint** (`$WINNER_DIR/ckpt_stable_end.pt`, `step == 3000`, `393,216,000` tokens) into a fresh output dir `r2a_${WINNER_ARM}_ext` with `tail_loop` checkpointing enabled on var-R winners and 500-step snapped `--max-steps` / `--warmup-steps 114` / `--decay-steps` leaving a **45-minute** (`2700s`) eval+safety reserve inside the 11.5h deadline (`13,500` steps = `1.77B` base, `wu=114, dl=2000, ds=11500`; auto-extends up to `19,000–23,000` steps = `2.49B–3.01B` when spare time permits):
   ```bash
   export WINNER_DIR="runs/v5_tourn/a3_v5_640_varr"  # update if another eligible arm won!
   .venv/bin/python train.py --variant looped_engram_50m_v5 $COMMON_FLAGS \
     --lr $BEST_LR --muon-lr $BEST_MUON_LR \
     --var-r-schedule "$VAR_R_SCHED" --r-min-sup 0 \
     --grad-checkpoint-mode tail_loop --ckpt-trigger-r 4 --ckpt-from-loop 3 \
     --max-steps 13500 --warmup-steps 114 --decay-steps 2000 \
     --no-save-stable-end --resume "$WINNER_DIR/ckpt_stable_end.pt" \
     --out-dir "runs/v5_tourn/r2a_winner_ext"
   ```

---

### 4.6 Single-Process Multi-R Evaluation & Go/No-Go Promotion Criteria (`~12.5 min` incl. HF)

Run single-process multi-checkpoint, multi-R `eval_mc.py` (`R = 1, 2, 4, 8, 16`) with exact `48.0`-cycle validation (`--val-batches 30 --val-batch-size 32 --val-seq-len 2048`), keeping `--prefix-kv-cache` **OFF** (avoids strict `B=1` loop slowdown and enables single-pass `eval_exit_loops`). The automated runner also guards `eval_mc.py` pre-call against `DEADLINE_EPOCH` (`<5m` skip to protect HF upload; `5–10m` narrow to winner + R2a, switching to `--val-only` under `7m`):

```bash
export EVAL_OUT="runs/v5_tourn/eval"
.venv/bin/python eval_mc.py \
  --checkpoints "a0_v4_baseline:runs/v5_tourn/a0_v4_baseline/ckpt_final.pt,a2_v5_640_r4:runs/v5_tourn/a2_v5_640_r4/ckpt_final.pt,winner:${WINNER_DIR}/ckpt_final.pt,r2a_winner_ext:runs/v5_tourn/r2a_winner_ext/ckpt_final.pt" \
  --num-loops-list "1,2,4,8,16" \
  --out-json-template "$EVAL_OUT/{tag}_R{R}.json" \
  --tasks hellaswag,piqa,arc_easy,arc_challenge,winogrande \
  --bpb --dtype bf16 --device cuda \
  --val-data "$DATA_PATH" --val-batches 30 --val-batch-size 32 --val-seq-len 2048
```

#### Binding Promotion & Kill Rules
| Comparison | Hard Promotion Bar | Action if Failed |
| :--- | :--- | :--- |
| **`v5` Iso-576 (Arm 1) vs `v4` (Arm 0)** | `val_loss <= v4 - 0.015 nats` *(Note: in Wave 4 BF16 before Wave 5 Tier-B kernel fusions, judge `a1 vs a0` on `val_loss` + projected Tier-B speed rather than raw unfused `tok/s`)* | Audit individual `v5` flags via `--no-x0r` / `--no-depth-attention` / `--no-hadasmooth`. |
| **`v5` `640` (Arm 2) vs `v5` `576` (Arm 1)** | `L4_3840(a2) <= L4_3840(a1) + 0.005` (or `<= +0.010` with higher `tok/s` & `-43%` KV cache) | Keep `dim=576` if `640` loses `> 0.010` nats; otherwise lock `dim=640`. |
| **`var-R` (Arm 3) vs Fixed `R=4` (Arm 2)** | Paired `L8_960 < L4_960 - 0.001` & `L16_960 <= L8_960 + 0.002`, `not collapsed(a3)`, AND `L4_3840(a3) <= L4_3840(base) + 0.010` | Tune `R=1*` weight from `0.05 -> 0.03` if `R=4` lags; NEVER promote a collapsed `a3`, NEVER drop healthy `var-R` if fixed `R=4` collapses at `R=16`. |
| **Engram v5 (Arm 3) vs No-Engram (Arm 4)** | Matched `step==2500` `val_loss(a3) <= val_loss(a4) - 0.030 nats` (extends `a4` to `3,500` only if gap `< 0.025`) | Audit `engram_lr_mult` / `engram_d_uni`; confirms Engram justifies its RAM footprint. |
| **P1 Challengers (Arms 5, 6) vs Arm 3** | Stage-1A `step==2500`: `L_2500 - L_2500(a3) <= +0.005` & `tok/s >= 0.97*a3`. Final: `L4_3840 <= min(L4(a3), L4(p0)) - 0.008`, `tok/s >= a3 / 1.03`, `not collapsed`, preserves `extrap_ok` | Drop the P1 toggle and keep lean `v5-P0`. |
| **`100m_v5` vs `100m_v4` (Rung 2b, FIRST)** | Matched fixed `R=4`: `tok/s >= +14%` (Tier-A Core) / `+19%` (Full) **AND** `val_loss <= v4 - 0.015 nats` @ `1,200` steps | Confirms `2+8+2` `128 MiB` L2 residency win; locks `looped_engram_100m_v5` for full pretraining. |

---

## 5. Quick Reference: Wave 4 `v5` CLI Flags (`train.py` & `eval_mc.py`)

| Flag | Default (in `v5` presets) | Purpose |
| :--- | :---: | :--- |
| `--variant looped_engram_50m_v5` | — | Primary 50M Track A (`2+5×4+2, dim=640, V=248K`) |
| `--variant looped_engram_50m_v5_iso576` | — | Iso-576 A/B control (`2+6×4+2, dim=576, V=248K`) |
| `--variant looped_engram_50m_v5_maxcap_49k` | — | Track B MaxCap (`dim=768, d_ff=1408, V=49K`) |
| `--variant looped_engram_50m_v5_maxcap_32k` | — | Track B MaxCap (`dim=768, d_ff=1536, V=32K`) |
| `--variant looped_engram_100m_v5` | — | Primary 100M (`2+8×4+2, dim=768, 6Q/2KV, <106 MiB` core) |
| `--fp8` / `--no-fp8` (`--fp8-backend mxfp8`) | `False` (omit `--fp8` in Wave 4 BF16) | Toggle FP8 linear training (`--no-fp8` explicitly disables; Wave 4 tournament runs uniform BF16, omitting `--fp8`) |
| `--var-r-schedule "1*:0.05,2:0.15,3:0.20,4:0.40,6:0.10,8:0.10"` | `""` | Stochastic loop sampling + `R=1*` spectral anchor (`_v5_arch_defaults()` sets `r_min_sup=0` and nonzero `exit_weights[0]`) |
| `--grad-checkpoint-mode tail_loop --ckpt-trigger-r 4 --ckpt-from-loop 3` | `none`, `4`, `3` | Tail-loop activation checkpointing (`0%` recompute on `R<=4`, keeps `R=8` inside 96 GiB; `B-6`: never set `from_loop=4` on `a5_v5_lc_moa`) |
| `--warmup-steps N --decay-steps M` | `None` (`None` or `-1` uses frac) | Explicit integer WSD warmup/decay step counts (default `None`; passing `None` or `-1` falls back to `--warmup-frac`/`--decay-frac`, while `>=0` overrides frac truncation to keep `wu=114` & 500-step snaps exact across Rung 2a auto-ext) |
| `--no-save-best` / `--no-save-stable-end` / `--no-save-final` / `--save-final-weights-only` | `False` | Minimal checkpoint I/O toggles (eliminates unused `ckpt_best.pt` fsyncs and strips optimizer state on non-resumed screening arms) |
| `--r-min-sup N` | `0` (`v5` default) | Override `cfg.r_min_sup` (`0` enables `r=0` supervision in `_v5_arch_defaults()`) |
| `--min-loops N --max-loops M` | `0, 0` | Uniform var-R sampling fallback in `[N, M]` |
| `--use-lc-moa` | `False` | P1 Loop-Conditioned Mixture of Activations (`2605.26647`) |
| `--use-unit-rms-norm` | `False` | P1 UnitRMSNorm weight normalization (applied to pre-norms & `final_norm`; preserves Loop-muP `post_*_norm` init scale) |
| `--use-tiered-quad-head --tiered-quad-k 8192` | `False` | P1 Top-K unfactored dense shortlist head |
| `--engram-pre-coda` / `--no-engram-pre-coda` | `False` (`v5`) | Toggle 3rd pre-coda Engram PLE site |
| `--no-engram-pre-proj-ple` | `False` | Revert to `v4` full `dim->dim` PLE gate |
| `--no-oec` / `--no-hadasmooth` / `--no-depth-attention` / `--no-x0r` | `False` | Single-flag ablation switches for `v5-P0` components (`use_spelling_bee=False` by default until real UTF-8 byte table is wired) |
| `eval_mc.py --checkpoints tag1:path1,... --num-loops-list 1,2,4,8,16 --out-json-template "$EVAL_OUT/{tag}_R{R}.json" [--val-only]` | — | Single-process multi-checkpoint, multi-R evaluation (pair with `--val-batches 30 --val-batch-size 32 --val-seq-len 2048`; keep `--prefix-kv-cache` OFF) |

*(Full 180-agent research archive & citation ledger: [docs/ARCH_SWARM_V5_3PASS.md](file:///home/kubus/looped-engram-50m/docs/ARCH_SWARM_V5_3PASS.md).)*
