# slice 5 audit: torch.compile graph breaks, guards & inductor flags

target: pytorch 2.14 + blackwell sm_120 (training host). read-only audit; no files edited.
auditor note: this worker container is cpu-only (torch 2.16.0+cpu, no gpu), so all findings are
source-level (verified against code) and runtime perf claims on sm_120 are estimates, not measurements.

## verification method

two read-only research subagents scanned train.py/model.py and losses.py/triton_ce.py; the top
findings were then re-verified directly against source by the main auditor (file:line reads).
environment claims (torch 2.14, sm_120) could not be verified from this container.

---

## finding 1 (high): `_PowLUM3Fn` raw autograd.Function = graph break on every ffn, active by default on v4

- `model.py:186` — `class _PowLUM3Fn(torch.autograd.Function)` (raw Function, not a `torch.library.custom_op`).
- `model.py:246` — `powlu_m3_gated()` calls `_PowLUM3Fn.apply(gate, up)` directly.
- `model.py:1174-1176` — ffn forward: `if self.use_powlu: ... return self.down_proj(powlu_m3_gated(gate, up))`.
  this sits directly inside the module forward that `torch.compile(model)` traces (train.py:1095).
- `config.py:367` — v4 flagship defaults set `use_powlu=True`.
- dynamo treats a raw `autograd.Function.apply` as an opaque node: it cannot trace into it, so every
  powlu activation is a graph break / opaque island with zero inductor fusion. with ~28 layers x R
  loop unroll this multiplies across the whole forward.
- compounding: `model.py:199-200` casts `gate.float()` / `up.float()` inside forward (fp32 upcast +
  downcast per activation), and there is no fused triton powlu kernel anywhere
  (grep for `powlu` in `fused_ops.py`/`triton_ce.py` = zero hits).
- contrast: the swiglu path uses `fused_swiglu` which IS a proper custom_op
  (`fused_ops.py:1065` + `register_fake` at :1095). the powlu path bypasses fused_ops entirely.
- fix direction: convert `_PowLUM3Fn` to a `torch.library.custom_op` + `register_fake` +
  `register_autograd` (the pattern already used 8x in triton_ce.py and 6x in fused_ops.py), or add a
  fused triton powlu kernel and route through custom_op like `fused_swiglu`.

## finding 2 (high): `float(c_det.float())` host sync inside registered backward custom ops

- `triton_ce.py:3569` — inside `_triton_dual_quad_rbf_ce_bwd_op` (registered `@torch.library.custom_op`
  at `triton_ce.py:3364`): `c_f = float(c_det.float())` then used at :3570.
- `triton_ce.py:4954` — inside `_triton_quad_rbf_ce_bwd_op` (registered at `triton_ce.py:4786`):
  same `c_f = float(c_det.float())` pattern at :4954-4955.
- mechanism (stated precisely): custom_op bodies are opaque to dynamo, so this is not a dynamo
  "graph break" — it is a device-to-host sync executed every time the backward op runs. consequences:
  (a) contradicts the module docstring's "zero cpu-gpu syncs" claim (`triton_ce.py:19`);
  (b) the sync is a capture boundary that blocks cuda-graph capture of any region containing these
  ops; (c) stalls cpu run-ahead that reduce-overhead/cudagraphs rely on.
- same pattern in eager-only fallback impls (lower severity): `triton_ce.py:3139`, `:3211`, `:4610`, `:5061`.
- fix direction: keep `c_det` as a 0-dim tensor and scale tensor-wise, exactly like `scale_buf` is
  handled at `triton_ce.py:3905` / `:4947`.

## finding 3 (high when chunked backend is used on gpu): `bool(tensor.any())` syncs per ce chunk

- `losses.py:309` — `if not bool(valid_c.any()): continue` inside `_ChunkedQuadRBFCEFunction.forward` chunk loop.
- `losses.py:404` — same in `.backward`.
- `losses.py:637`, `:661` — same pattern in `_chunked_cut_cross_entropy` (entry + per chunk).
- `losses.py:727`, `:764` — `not bool((t != ignore_index).any())` guards in `chunked_linear_cross_entropy`.
- these live inside raw `torch.autograd.Function`s, so dynamo never traces them (no dynamo graph
  break), but each is a real gpu->cpu sync per chunk per call in eager, and they block cuda-graph
  capture of those paths. on the intended sm_120 + D<=256 path `backend="auto"` routes to the fused
  triton custom ops instead (`losses.py:47-56` `_should_use_triton_ce`), so severity is low there and
  high only if chunked/cce is forced on gpu (e.g. D>256, or `ce_backend="chunked"`).
- docstring overclaim: `losses.py:264` says plain tensor ops inside a custom autograd.Function are
  "compatible with torch.compile" — misleading; the Function is opaque to dynamo and gets zero
  fusion benefit. compile-compatible only in the sense that it does not crash compile.

## finding 4 (medium): seq-warmup shape changes force full-graph recompiles, no dynamic shapes configured

- `train.py:119-149` `get_curriculum_seq_batch` + `train.py:1221-1237`: `--seq-warmup-frac > 0` ramps
  (batch, seq_len) through power-of-2 stages (e.g. 512->1024->2048 with inverse batch scaling).
- no `torch._dynamo.mark_dynamic` / `dynamic_shapes=` anywhere in the repo (grep confirmed zero hits),
  so every stage change is a full static-shape recompile of the entire unrolled-loop graph.
- `train.py:1092-1093` raises `cache_size_limit` to 32, which bounds but does not prevent thrash;
  there is no `accumulated_cache_size` monitoring, and exceeding the limit silently falls back to eager.
- other recompile triggers (guard specializations): `aux_exit` value cycling for stochastic deep
  supervision (`train.py:1271`, branch at `model.py:2528-2531`), `deep_supervision` string
  (`model.py:2508-2541`), `num_loops` (`model.py:2187`), train/eval flag flips during `evaluate_val`,
  and rope dtype/cache-key changes (`model.py:904-921`, python-side module state mutation in forward:
  `self._build_cache`, `self._cos_typed = ...`).

## finding 5 (medium): per-step `.item()` sync partially defeats reduce-overhead run-ahead

- `train.py:1387` — `is_finite_grad = bool(finite_t.item())` on every non-log training step
  (grad-finiteness guard). deliberate, but it serializes the pipeline each step and forces a
  graph-replay boundary sync when inductor cudagraphs are active (`use_inductor_cudagraphs`,
  `train.py:1084-1088`, mark at `train.py:1287-1288`).
- log-step readouts are already well fused into a single `torch.stack(...).tolist()`
  (`train.py:1350-1373`) — good.

## finding 6 (medium): no inductor/triton flag tuning anywhere in the repo

- grep across all .py/.sh/.toml/.json: zero hits for `torch._inductor.config`, `epilogue_fusion`,
  `coordinate_descent_tuning`, `max_autotune_gemm`, `triton.cudagraphs`.
- the only compile knobs are `--compile-mode` choices
  (default / reduce-overhead / max-autotune / max-autotune-no-cudagraphs, `train.py:757-760`) passed
  to `torch.compile(model, mode=...)` at `train.py:1095`, plus `cache_size_limit=32`.
- consequence: with the default `--compile-mode default` there is no cudagraphs, no max_autotune, no
  coordinate_descent_tuning — just baseline inductor. on blackwell sm_120 this leaves perf on the
  table vs `max-autotune` (which internally enables coordinate_descent_tuning + max_autotune_gemm).
- handled well: `train.py:1073-1081` downgrades reduce-overhead/max-autotune when the manual
  `StaticStepCUDAGraphRunner` (`--cudagraphs`) is active, avoiding nested cuda graphs; `train.py:1098-1102`
  disables manual capture under fp16 GradScaler. both correct.

## finding 7 (low/medium, triton_ce.py specific)

- autotune configs are explicitly sm_120-tuned (`triton_ce.py:93-95` header; `_SM120_MAX_SMEM_BYTES=101376`
  at :61; analytic smem pruner `:64-88`, `:176-258` with runtime `shared_memory_per_block_optin` query).
  no sm_80/sm_90 hardcoding. good.
- `N_BUCKET = _next_pow2(N)` (`:3790` et al.) is the autotune key but is never referenced inside any
  kernel body — it exists solely as a key. each new pow2 bucket triggers a fresh 15-19-config autotune
  sweep on first encounter; combined with seq-warmup this means re-autotune stalls at stage boundaries.
- `EVEN_N`/`EVEN_V` constexprs (`:3913`, `:4863`) flip with N,V divisibility -> extra triton jit
  specializations when sequence lengths vary.
- config space caps at num_warps=8 / num_stages<=4 and the pruner caps smem at 99 KiB vs sm_120's
  228 KB opt-in — conservative-correct, possibly a few % perf left for D=64 bf16.
- no device guard (`torch.cuda.device_of`/`DeviceGuard`) anywhere; raw `kernel[grid](...)` launches
  (`:3314`, `:3820`, `:4874`) target the current device. fine on single-gpu, a latent multi-gpu/ddp bug.

## what is already well-handled (keep)

1. all 8 triton ce ops use `@torch.library.custom_op` + `register_fake` + `register_autograd`
   (`triton_ce.py:3232-5238`) — the correct compile-native pattern; fwd/bwd are single opaque nodes
   with sound meta kernels.
2. fused_ops.py qkv-qk-norm-rope and swiglu are custom_ops with register_fake (`fused_ops.py:677,796,1065,...`).
3. `_quad_weight_h2` cache bypass keyed on `torch.compiler.is_compiling()` (`model.py:1609`) — correct,
   since tensor `_version` is untraceable.
4. `cudagraph_mark_step_begin` placement is correct in both eval (`train.py:638-639`) and the
   micro-step loop (`train.py:1287-1288`).
5. loss/grad-norm accumulators kept on-device as tensors; single fused sync on log steps.
6. `_compute_grad_norm` uses `torch._foreach_norm`, results stay on-device (`train.py:886-893`).
7. all `checkpoint()` calls use `use_reentrant=False` + `preserve_rng_state=False` (compile-friendly).
8. no `.cpu()`/`.numpy()`/`nonzero()`/tensor-`print()` in any hot path (grep-verified).
9. triton kernels mask partial tiles in-kernel (`n_mask`/`v_mask`) — no separate remainder kernel.

---

## estimated speedup (estimates, not measured — no gpu in this container)

| change | est. speedup | basis |
|---|---|---|
| convert `_PowLUM3Fn` to custom_op (or fused triton powlu) | 5-15% step time | removes a graph break + fp32 up/downcast per ffn activation, x ~28 layers x R loops; enables inductor fusion across the ffn |
| replace `float(c_det.float())` with tensor-wise scale (2 sites) | 1-3% | removes a per-backward d2h sync; unblocks cuda-graph capture of the ce backward |
| default `--compile-mode default` -> `max-autotune` on sm_120 | 5-20% | enables coordinate_descent_tuning + max_autotune_gemm + (with reduce-overhead) cudagraphs; blackwell gemms benefit disproportionately |
| eliminate per-step `.item()` at train.py:1387 (defer finiteness check to log steps or async) | 2-5% when cudagraphs/reduce-overhead active | restores cpu run-ahead across the replay boundary |
| mark_dynamic on (batch, seq) or drop seq-warmup | avoids recompile stalls | one-time cost per stage boundary, not steady-state |

these are order-of-magnitude estimates from the structure of the code, not benchmarks. they must be
validated on the sm_120 host with torch 2.14 before being acted on.

## not exercised / unverified

- no gpu in this container (torch 2.16.0+cpu): zero runtime measurement, zero compile runs, zero
  triton kernel launches performed. all perf numbers are estimates.
- pytorch 2.14 + sm_120 target host not reachable from here; version/capability claims unverified.
- multi-gpu/ddp device-guard issue (finding 7) not reproducible here.
- actual dynamo graph-break counts (torch._dynamo.explain) not captured — would need a gpu run.
