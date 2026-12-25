# Handoff: Pure JAX + Optax Stage 1 Pretrainer for Kaggle TPU v5e-8 (`Kairo-100M` v2)

## 1. Objective & Scope
Build a standalone, self-contained **`jax_pretrain/`** package inside `/root/looped-engram-50m` (repo `https://github.com/hkubus/looped-engram-50m`, baseline `main@cdf1704`) to run **Stage 1 pretraining** (15–25B tokens) on Kaggle's free **TPU v5e-8** (8 chips, 16 GB HBM/chip = 128 GB total, ~1,576 TFLOPS BF16, 9h max session, 20h/week quota).

- **Framework choice (locked)**: **Pure JAX (functional pytrees) + Optax** (no Flax/Haiku overhead, zero Flax version-breakage on Kaggle TPU images, exact 1:1 `state_dict` key naming, fastest XLA compilation and execution).

- **Do NOT modify** existing PyTorch/CUDA/Triton files (`model.py`, `engram.py`, `train.py`, `train_kd.py`, `train_sft.py`, `train_grpo.py`, `eval_*.py`).
- **Hard requirement**: Export checkpoints directly to our exact PyTorch `.pt` format so `build_model(cfg).load_state_dict(ckpt["model_state_dict"], strict=True)` works out-of-the-box for Stage 2 KD, Stage 3 SFT, Stage 4 DAPO/GRPO, and `eval_mc.py`/`eval_reasoning.py` on GPU.
- **Primary target**: `looped_engram_100m_v2b` (`dim=768`, `12Q/4KV`, `d_ff=1792`, `d_emb=128`, `2 prelude + 8 core (R=4, max_loops=16) + 2 coda`, `~103M` sparse Engram). Also support `looped_engram_100m_v2c`, `looped_engram_50m_v15`, and `looped_engram_50m` (for parity tests).

---

## 2. Source-of-Truth Files to Read First (`main@cdf1704`)
Read these before writing any code so every formula, init scale, and state_dict key matches bit-for-bit:

1. `config.py` — `ModelConfig`, `_v2_arch_defaults()`, `looped_engram_100m_v2b()`, `looped_engram_100m_v2c()`, `looped_engram_50m_v15()`.
2. `model.py` — `LoopedTransformer`, `BaseFactorizedLM`, `TransformerBlock`, `GQAAttention`, `SwiGLU`, `RMSNorm`, `PerHeadRMSNorm`, `RotaryEmbedding`, `CausalDepthwiseConv1d` (EOT-masked), `FourierStepConditioner`, `PreludeGate`, `EngramTableV2`, `EngramGateV2`, `convert_state_dict_to_unfused()`.
3. `engram.py` — `EngramTable`, `EngramGate`, canonical token mapping, SplitMix64 hash finalizer, Count-Sketch `+/-1` signs, 1-gram + 4x 2-gram + 4x 3-gram prime tables, EOT (`248_044`) boundary masking.
4. `optim.py` — `MuonAdamW`, `zeropower_via_newtonschulz5`, parameter partitioning (`tok_emb`/`emb_proj_*` `wd=0`, `PreludeGate` split, 2D Muon vs 1D/bias/norm/gate AdamW, Engram AdamW).
5. `losses.py` — multi-exit deep supervision (`exit_weights`), chunked CE, `z_loss_weight=1e-4`.
6. `train.py` — `wsd_lr_multiplier`, checkpoint payload schema (`save_checkpoint`), `.bin.zst` uint32 shard reader (`FineWebEduStream`).

---

## 3. Architecture Parity Checklist (`_v2_arch_defaults`)
Every one of these flags is ON in `looped_engram_100m_v2b` and MUST match `model.py` / `engram.py` exactly:

- **Factorized tied embeddings**: `tok_emb [V=248320, d_emb=128]`, `emb_proj_in [dim=768, d_emb=128]`, `emb_proj_out [d_emb=128, dim=768]`, `vocab_bias [V]` (`vocab_bias=True`).
- **Looped topology**: `2 prelude` -> `8 core` looped `R=4` times (`max_loops=16`, `exit_weights=(0.10, 0.15, 0.25, 0.50)`) -> `2 coda`.
- **Loop conditioning**: `step_cond_type="fourier_film"` (32-freq Fourier + AdaLN-Zero) and `skip_prelude_gate_r0=True`.
- **Attention & FFN upgrades**:
  - `rope_theta=10_000.0` with `nope_layer_indices=(3, 7)` (skip RoPE on core layers 3 and 7).
  - `per_head_qk_norm=True` (`PerHeadRMSNorm`).
  - `use_gated_attn=True` (headwise gated attention).
  - `use_value_residual=True` (`v_0` value residual).
  - `use_peri_ln=True` (Peri-LN).
  - `use_canon_ac=True` (`CausalDepthwiseConv1d` with EOT reset at `eot_token_id=248_044`).
  - `depth_scaled_init=True`.
- **Engram V2 (`EngramTableV2` + `EngramGateV2`)**:
  - 1-gram canonical head + 4x 2-gram primes `(500_009, 500_029, 500_041, 500_057)` + 4x 3-gram primes `(1_062_511, 1_062_521, 1_062_547, 1_062_557)`, `engram_d_head=16`, `engram_conv_kernel=4`, injected after `engram_core_layer_idx=3`.
  - `engram_1gram=True`, `engram_splitmix64=True`, `engram_count_sketch=True`, `engram_loop_gate_bias=True`, `engram_zero_init_conv=True`, `engram_dropout=0.1`, `eot_token_id=248_044`.
  - **Crucial**: Verify `uint64` arithmetic in JAX (`jax.config.update("jax_enable_x64", True)` ONLY for the index/hash computation or explicit `uint32` SplitMix64 matching PyTorch's exact integer overflow behavior — TPU lacks native 64-bit integer ALUs, so compute Engram hash indices on **CPU inside the data prefetcher** as `int32` index arrays + `int8` Count-Sketch signs! Zero TPU x64 overhead and guaranteed bit-exact match with `engram.py`!).

---

## 4. TPU v5e-8 Performance & Sharding Design
Each v5e chip has **16 GB HBM** (128 GB total across 8 chips). Design specifically around that 16 GB/chip ceiling:

1. **Modern `jax.jit` + `NamedSharding`** (no deprecated `pmap`):
   - 1D mesh `Mesh(jax.devices(), ('data',))`.
   - Replicate the ~100M backbone (`~400 MB` FP32 master weights) across all 8 chips.
   - For the ~103M Engram table (`~412 MB` FP32 weights + `~824 MB` AdamW m/v = `~1.24 GB`): replicating fits easily in 16 GB/chip, or shard row-wise across `'data'` (FSDP) if extra activation headroom is needed.
2. **Memory-safe chunked CE + z-loss over 248,320 vocab**:
   - **Never** materialize `[B, T, 248320]` FP32 logits in HBM (a single `B=4, T=2048` tensor is `8.1 GB`!).
   - Project `h -> emb_proj_out(h)` `[B*T, d_emb]`, then `jax.lax.scan` over token chunks of `512` or `1024` with `jax.checkpoint` (`remat`) around each chunk's `[chunk, d_emb] @ tok_emb.T + vocab_bias` -> FP32 `logsumexp`, NLL, and `z_loss = z_loss_weight * (logsumexp ** 2)`.
   - Remember multi-exit deep supervision: run chunked CE on each exit weighted by normalized `exit_weights`.
3. **Mixed precision & remat**:
   - FP32 master weights & optimizer states; BF16 matmuls/activations; FP32 norms, RoPE, attention softmax, and CE/z-loss.
   - `jax.checkpoint` per loop iteration (or per core block) so `seq_len=2048` fits comfortably under `14 GB/chip`.
   - Use `jax.nn.dot_product_attention(..., is_causal=True)` (XLA/Pallas FlashAttention on TPU).
4. **Optimizer (`MuonAdamW` in Optax)**:
   - Implement `zeropower_via_newtonschulz5` in pure JAX (5 unrolled BF16 steps, matching `optim.py` exact coefficients `a=3.4445, b=-4.7750, c=2.0315` and rectangular aspect-ratio scaling).
   - Match `optim.py` param partitioning identically (`_is_embedding_or_non_muon_2d`, `_is_no_decay_embedding_or_bias`, `_is_no_decay_gate_or_cond`, `tok_emb`/`emb_proj_*` `wd=0`, `engram_wd=0`).
   - Implement WSD LR schedule (`warmup_frac`, stable phase, `decay_frac` linear/cosine) + automatic **pre-decay `ckpt_stable_end.pt`** save right before decay starts.

---

## 5. Kaggle 9h Session & 20 GB Disk Architecture
Kaggle TPU v5e-8 notebooks have a **9h hard wall-clock limit** and **20 GB `/kaggle/working`** disk:

- **Streaming data loader**:
  - Pull `.bin.zst` pretrain shards (uint32 little-endian tokens) on-the-fly from `https://cp.hkub.us/...` or HuggingFace into `/tmp` (streaming decompression via `zstandard`, never hoarding >1–2 shards on disk).
  - Support weighted multi-domain interleaving (`fineweb_edu`, `finemath_4plus`, `cosmopedia_v2`, `codeparrot_clean`) with deterministic shard + token-offset cursors.
  - Precompute Engram hash indices + Count-Sketch signs on CPU worker threads (using the exact `engram.py` logic) so TPU receives `(input_ids, target_ids, engram_indices, engram_signs)` directly.
- **Checkpointing & Auto-Resume**:
  - Save full training state (JAX/Orbax or compressed numpy/safetensors + optimizer state + step/tokens/RNG/data-cursor) AND export PyTorch-compatible `.pt` weights.
  - Upload checkpoints asynchronously to `https://cp.hkub.us/le50m/kairo100m_v2_stage1/` (credentials from Kaggle Secrets, never printed to logs), keep only the latest checkpoint on local disk, and trigger a clean save + upload + exit at **8h 30m** (`--max-wall-mins 510`).
  - `--resume <url_or_path>` downloads the latest checkpoint from `cp.hkub.us` and continues seamlessly on the next 9h Kaggle session.

---

## 6. Suggested Module Layout (`jax_pretrain/`)
```text
jax_pretrain/
  __init__.py
  model.py          # Pure JAX functional LoopedTransformer + EngramV2 + FourierStepConditioner + Canon-A/C (pytree keys match PyTorch state_dict)
  engram_cpu.py     # Exact CPU hash/sign precomputer matching engram.py (uint64 SplitMix64 + Count-Sketch + EOT)
  losses.py         # Rematted chunked CE + z-loss + multi-exit deep supervision
  optim.py          # Optax MuonAdamW (Newton-Schulz 5) + WSD schedule + exact param grouping
  checkpoint.py     # JAX <-> PyTorch (.pt) weight converter (unfused keys, strict=True) + cp.hkub.us upload/resume
  data.py           # Streaming .bin.zst multi-domain prefetcher + CPU Engram precompute + device_put double-buffer
  train_tpu.py      # Main TPU v5e-8 training CLI + 8h30m graceful cutoff + val eval
  kaggle_runner.py  # Thin Kaggle notebook entrypoint (installs deps, pulls repo, runs train_tpu.py --resume)
tests/
  test_jax_parity.py # CPU parity tests against PyTorch model.py / engram.py / optim.py / checkpoint round-trip
```

---

## 7. Mandatory Verification Gates (Do Not Skip)
Before running a real multi-hour Kaggle TPU job, ALL 4 gates must pass:

1. **Gate 1 — CPU Numerical Parity (`tests/test_jax_parity.py`)**:
   - Test both `looped_engram_50m` and `looped_engram_100m_v2b` (small dims for fast CI + full shapes for one forward pass) with `use_fused_ops=False, engram_dropout=0.0`.
   - Engram hash indices & Count-Sketch signs across sequences containing `eot_token_id`: **0 mismatches** vs `engram.py`.
   - Forward hidden states & logits (FP32): `max_abs_diff < 1e-4`.
   - Multi-exit CE + z-loss: `abs_diff < 1e-5`.
   - Backward parameter gradients: cosine similarity `> 0.9999` on every parameter tensor.
2. **Gate 2 — Optimizer Parity**:
   - 5 steps of JAX `MuonAdamW` vs PyTorch `MuonAdamW` on identical synthetic batches -> max parameter diff `< 1e-3`.
3. **Gate 3 — PyTorch `.pt` Round-Trip**:
   - Export JAX checkpoint -> `.pt` -> `build_model(cfg).load_state_dict(..., strict=True)` in PyTorch -> identical forward logits (`< 1e-4`) and clean `eval_mc.py` dry-run.
4. **Gate 4 — Kaggle TPU v5e-8 100-Step Smoke + Throughput Benchmark**:
   - Verify `jax.device_count() == 8`, zero NaNs, peak HBM `< 14.5 GB/chip`, measure steady-state `tok/s` and MFU, and test one full upload -> `--resume` round-trip with `cp.hkub.us`.
