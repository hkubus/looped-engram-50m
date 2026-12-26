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

## recommended hyperparameters (50m/100m v4)

| knob | stage 3a (general) | stage 3b (reasoning) |
|---|---|---|
| token budget | 60m | 80m |
| peak lr | 1.5e-5 | 1e-5 (lower: protect 3a chat behavior) |
| schedule | wsd (5% warmup, 20% decay) | wsd |
| loops R | 4..8 uniform | 4..8 high_weighted (bias to deep R) |
| deep supervision | stochastic | stochastic |
| grad checkpoint | loop | loop |
| engram lr mult | 0.0 (frozen) | 0.0 (frozen) |
| max assistant tokens (data) | 512 | 768 |

run `eval_reasoning.py` + `eval_mc.py` between 3a and 3b (the runner does this by
default) and compare against the stage 2 baseline before committing to 3b; if 3a dropped
reasoning sharply, lower `S3A_LR` or `S3A_MAX_TOKENS` and rebuild.

## tests

```bash
python -m pytest tests/test_stage3_sft.py -q
```

covers stage 3a/3b filtering, trace-length caps, degenerate repetition, decontamination,
chatml formatting, a v4 synthetic smoke step, and the 3a -> 3b handoff (weights carry
over, optimizer/lr reset, `--ckpt`+`--resume` conflict refused).
