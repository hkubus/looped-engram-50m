# stage 3: two-stage sft (3a general instruct -> 3b distilled reasoning)

## why two stages

mobilellm-r1 showed joint general+reasoning sft drops gsm8k 68.5 -> 53.1 (catastrophic
interference between the two data distributions). stage 3 is therefore two distinct
sequential runs:

```
stage 2 (kd/pretrain ckpt) ----> stage 3a general instruct ----> eval --> stage 3b distilled reasoning --> eval
                                   (60m tok, lr 1.5e-5)                  (80m tok, lr 1e-5, from 3a ckpt)
```

stage 3b loads the stage 3a weights via `--ckpt` with a **fresh out-dir**, which resets
the optimizer and lr schedule cleanly. `train_sft.py` now refuses `--ckpt` combined with
`--resume` (that would silently continue the old stage's optimizer state) and records a
`--stage-tag` in checkpoint `extra_meta["stage"]` so the handoff is auditable.

## step 1: build the datasets (streaming, 10 gig ram safe)

```bash
python scripts/prepare_stage3_sft.py --stage both --out-dir data/stage3 \
    --max-assistant-tokens 512   # 512 for 3a; use 768 for 3b if traces need room
```

- every hf source is read with `streaming=true`; nothing is downloaded whole.
- small-model trace hygiene: `--max-assistant-tokens` caps assistant turns (filters
  bloated 8k-16k cot rambles), degenerate-repetition detection rejects loop traces,
  slop/openers and non-english rows are filtered for 3a.
- eval decontamination: a `ContaminationFilter` (exact sha256 + 13-gram shingles +
  short-prompt containment) is built from the same hf eval splits that `eval_reasoning.py`
  and `eval_mc.py` use (gsm8k, svamp, bbh_*, hellaswag, piqa, arc_easy, winogrande).
  every candidate prompt is checked before being written. use `--eval-cache-dir` to also
  index local eval cache jsons, `--no-decontam` to skip (not recommended).
- outputs: `stage3a.jsonl` / `stage3b.jsonl` (directly consumable by
  `train_sft.py --sft-data`) plus `stage3{a,b}_manifest.json` with exact per-source
  counts, pass rates, and token-length percentiles.
- stage 3a replay inside stage 3b: `--stage3a-replay-frac` (default `0.15`, range
  `[0.0, 0.5]`, `0.0` disables) mixes a deterministic general-instruct replay slice
  from `stage3a.jsonl` (found in `--out-dir` or `--replay-from DIR`) into the freshly
  built `stage3b.jsonl`, guarding against catastrophic forgetting of 3a chat behavior
  during 3b. the frac is the target replay share of the final mixed file, so
  `n_replay = round(n_3b * frac / (1 - frac))`. replay rows are verbatim stage3a
  records (identical chatml formatting, no split-brain system/turn mismatch),
  re-validated and re-decontaminated, then shuffled with the reasoning rows via a
  seeded proportional merge + shuffle buffer (bounded memory, deterministic per
  `--seed`). exact replay counts/fraction are recorded under `replay` in
  `stage3b_manifest.json`.

verified live sources (streamed on ct124, datasets 5.2.0):

| stage | source | config / split | notes |
|---|---|---|---|
| 3a | `allenai/tulu-3-sft-mixture` | `default` / `train` | keys: id, messages, source |
| 3a | `HuggingFaceTB/smoltalk` | `all` / `train` | keys: messages |
| 3a | `HuggingFaceTB/smoltalk2` | `SFT` / `OpenHermes_2.5_no_think` etc | split names are per-source; use `*_no_think` only |
| 3b | `meta-math/MetaMathQA` | - / `train` | query, response (concise; best for 50m) |
| 3b | `microsoft/orca-math-word-problems-200k` | - / `train` | question, answer (very concise) |
| 3b | `nvidia/OpenMathReasoning` | `default` / `cot` | problem, generated_solution (r1-style, often long -> capped) |
| 3b | `open-r1/OpenR1-Math-220k` | `default` / `train` | problem, solution, answer |
| 3b | `nvidia/Nemotron-Post-Training-Dataset-v1` | `default` / `math` | messages; the un-suffixed name does not exist, -v2 is gated |
| 3b | `nvidia/OpenCodeReasoning` | `split_0` / `split_0` | input, output (think), solution (code) |

## step 2: run the pipeline

```bash
bash scripts/run_stage3_sft.sh \
  --variant looped_engram_50m_v4 \
  --stage2-ckpt runs/stage2_kd/ckpt_final.pt \
  --data-dir data/stage3 \
  --work-root runs/stage3
```

key knobs (env-overridable): `S3A_MAX_TOKENS` (60m), `S3A_LR` (1.5e-5),
`S3B_MAX_TOKENS` (80m), `S3B_LR` (1e-5), `S3{A,B}_MIN/MAX_LOOPS` (4..8),
`S3A_LOOP_SCHEDULE` (uniform), `S3B_LOOP_SCHEDULE` (high_weighted), `EVAL_BETWEEN` (1).
`--dry-run` prints every command without running. `--skip-3a` / `--skip-3b` resume from
an existing stage checkpoint.

the `stage3a` / `stage3b` presets in `train_sft.py` set these defaults automatically;
the runner passes them explicitly so the shell script is self-documenting.

## step 3 (optional): stage 3c on-policy rejection-sampling rft

`--enable-rft` (or `ENABLE_RFT=1`) appends a third stage after 3b: on-policy
rejection-sampling rft. it is off by default, so existing two-stage flows and
`--dry-run` output are unchanged.

```
stage 3b ckpt --> generate_rft_rollouts.py (n rollouts/prompt, two-stage filter)
                --> stage3c_rft.jsonl (+ 3a replay slice) --> train_sft.py
                    (from 3b ckpt, fresh out-dir/optimizer, lr 5e-6, 20m tok) --> eval
```

1. rollout generation (`scripts/generate_rft_rollouts.py`): loads the stage 3b
   checkpoint (`--ckpt`, `--variant`, `--num-loops`, `--dtype bf16`, `--batch-size`)
   and samples `--num-samples 8` rollouts per prompt at `--temperature 0.7`
   `--top-p 0.95` `--max-new-tokens 512`, batched on gpu (right-padded full-forward
   sampling; causal attention makes padding exact). prompts come from
   `--from-stage3b DIR` (mines `stage3b.jsonl`: user turn = prompt, answer extracted
   from the assistant turn), `--prompts` jsonl files with ground-truth answers, and/or
   `--synthetic N` offline `reasoning_tasks.py` verifiable examples. every prompt is
   decontaminated against the eval sets with the same `ContaminationFilter` index the
   stage 3 builder uses (`--no-decontam` to skip, not recommended). prompts are sent
   with the exact eval-time wrapper (`eval_reasoning.format_task_prompt`) and chatml
   formatting, so rollouts are on-policy for training and eval.
2. two-stage filter:
   - trajectory: forbidden special tokens, length cap, slop openers, degenerate
     repetition / n-gram loop detection (reuses the stage 3 hygiene suite +
     `reasoning_tasks.detect_repetition_loop`), malformed `<think>` balance.
   - outcome: final answer extracted and verified against the oracle with the eval
     contract (`eval_reasoning.extract_answer` + `is_correct`). up to
     `--max-per-prompt 2` correct traces are kept per prompt, preferring the shortest
     clean correct trace so the 50m learns concise reasoning.
3. output: `stage3c_rft.jsonl` + `stage3c_rft_manifest.json` (`prompts_seen`,
   `total_rollouts`, `pass_at_1` = correct rollouts / total rollouts, `pass_at_n` =
   prompts with >=1 correct / prompts seen, `traj_rejected`, `outcome_rejected`,
   `kept_rows`, `correct_overflow`, reject reasons, token-length percentiles).
   `--replay-3a-frac 0.15` (default) mixes a deterministic stage 3a replay slice into
   the output with the same helper as the 3b replay mixing.
4. stage 3c sft: `train_sft.py` starts from the stage 3b ckpt via `--ckpt` with a
   fresh out-dir (fresh optimizer + lr schedule), `--lr 5e-6`,
   `--max-tokens 20000000`, `--stage-tag stage3c`, wsd schedule, loops 4..8
   high_weighted. no `train_sft.py` preset is needed; the runner passes every knob
   explicitly.

```bash
bash scripts/run_stage3_sft.sh \
  --variant looped_engram_50m_v4 \
  --stage2-ckpt runs/stage2_kd/ckpt_final.pt \
  --data-dir data/stage3 \
  --work-root runs/stage3 \
  --enable-rft
```

stage 3c knobs (env-overridable): `S3C_MAX_TOKENS` (20m), `S3C_LR` (5e-6),
`S3C_LR_SCHEDULE` (wsd), `S3C_MIN/MAX_LOOPS` (4..8), `S3C_LOOP_SCHEDULE`
(high_weighted), `RFT_NUM_SAMPLES` (8), `RFT_TEMPERATURE` (0.7), `RFT_TOP_P` (0.95),
`RFT_MAX_NEW_TOKENS` (512), `RFT_MAX_PER_PROMPT` (2), `RFT_REPLAY_3A_FRAC` (0.15),
`RFT_BATCH_SIZE` (8), `RFT_DTYPE` (bf16), `RFT_NUM_LOOPS` (ckpt default),
`RFT_PROMPTS`, `RFT_SYNTHETIC` (0), `RFT_OUT_DIR` (default: data dir).

hardening (adversarial gate fixes):
- decode is memory-safe: only active rows are forwarded per step under
  `torch.inference_mode()` with `return_logits=false, return_final_hidden=true`;
  only the `(active, d_emb)` last-token hidden states (+ `final_quad_hidden` when
  present) are projected via `model._project_logits_from_emb`, so no full-sequence
  `(b, t, v)` logits tensor (tens of gib with the 248k vocab) is ever allocated.
- `--from-stage3b` mining is strict: only numeric-math sources
  (`metamath`, `orca_math`, `openmath_cot`) or rows with explicit answer/task
  fields, and only when the assistant turn shows an explicit `#### <num>` or
  numeric `\boxed{...}` answer. stage3a replay chat rows and opencode rows are
  never mined as math prompts, and there is no bare last-number fallback.
  questions already containing `#### `/`\boxed{` are never double-wrapped.
- rollouts are decoded with `skip_special_tokens=false` (matching
  `eval_reasoning.py`) so leaked special tokens stay visible to the
  forbidden-token filter; `<think>` tags must strictly alternate (reversed,
  nested, stray, or unclosed tags are rejected).
- `kept_rows == 0` exits non-zero with a diagnostic manifest and writes no
  0-byte `stage3c_rft.jsonl` (override with `--allow-empty`); the runner also
  guards `[ -s stage3c_rft.jsonl ]` before invoking `train_sft.py` for stage 3c.

## recommended hyperparameters (50m/100m v4)

| knob | stage 3a (general) | stage 3b (reasoning) | stage 3c (rft, optional) |
|---|---|---|---|
| token budget | 60m | 80m | 20m |
| peak lr | 1.5e-5 | 1e-5 (lower: protect 3a chat behavior) | 5e-6 (lowest: polish only) |
| schedule | wsd (5% warmup, 20% decay) | wsd | wsd |
| loops R | 4..8 uniform | 4..8 high_weighted (bias to deep R) | 4..8 high_weighted |
| deep supervision | stochastic | stochastic | stochastic |
| grad checkpoint | loop | loop | loop |
| engram lr mult | 0.0 (frozen) | 0.0 (frozen) | 0.0 (frozen) |
| max assistant tokens (data) | 512 | 768 | 512 (rollout cap) |
| data | general instruct | distilled reasoning | on-policy verified rollouts + 15% 3a replay |

run `eval_reasoning.py` + `eval_mc.py` between 3a and 3b (the runner does this by
default) and compare against the stage 2 baseline before committing to 3b; if 3a dropped
reasoning sharply, lower `S3A_LR` or `S3A_MAX_TOKENS` and rebuild.

## tests

```bash
python -m pytest tests/test_stage3_sft.py tests/test_stage3_rft.py -q
```

covers stage 3a/3b filtering, trace-length caps, degenerate repetition, decontamination,
chatml formatting, a v4 synthetic smoke step, and the 3a -> 3b handoff (weights carry
over, optimizer/lr reset, `--ckpt`+`--resume` conflict refused), plus the stage 3a
replay mixing (determinism, exact fraction accounting, manifest recording, hygiene
re-validation) and the stage 3c rft pipeline (prompt normalization, trajectory +
outcome filtering with a stub model, batched rollout sampling, replay mixing,
manifest accounting, and `run_stage3_sft.sh --dry-run` with and without
`--enable-rft`).
