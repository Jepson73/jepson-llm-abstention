# Pre-registration: v3 Study 2 — does the agreement gain hold as models get larger?

Written and frozen (`freeze_v3.sh study2`) before any Study 2 model is trained or any of its test
questions is paraphrased or evaluated.

## Background

Study 1 (confirmatory, `logs/study1/STUDY1_RESULT.md`): on fresh questions, agreement across independent
paraphrases beat single-pass confidence for 1.7B abstention-trained models, +1.12 [+0.52, +1.60] points of
accuracy at 2–5 % error. In v2's exploratory data, Qwen3-4B-Instruct-2507 on PopQA showed the opposite
(−1.03). Larger models are usually better calibrated, so a single answer may already carry what several
wordings reveal. This study tests whether the gain shrinks, holds or grows with size, with model family,
dataset and training recipe held fixed.

## Models

One family, one dataset, one recipe. Abstention training (B): v2's `train_v2.py` unchanged, λ = 0,
`--max_idk_frac 0.5`, LoRA r = 16, α = 32, lr 1e-4, 2 epochs, gradient checkpointing, seeds 0 and 1.

| Size | Model | Precision | Adapters |
|---|---|---|---|
| 0.6B | Qwen/Qwen3-0.6B | bf16 | trained here |
| 1.7B | Qwen/Qwen3-1.7B | bf16 | v2 frozen `gen_eq_q17_L0_s0/s1` (same recipe and training data) |
| 4B | Qwen/Qwen3-4B | bf16 | trained here |
| 8B | Qwen/Qwen3-8B | 4-bit (QLoRA) | trained here |

Notes fixed in advance:
- Qwen3-4B here is the hybrid model of the same release as 0.6B/1.7B/8B, not v2's Instruct-2507 variant.
- 8B is loaded in 4-bit for probing, training and evaluation because bf16 does not fit 12 GB. Size and
  quantisation are therefore confounded at the top of the ladder; this is a known limitation.
- Each new size gets its own knowledge labels from v2's `probe_knowledge.py`, unchanged, on v2's
  EntityQuestions training and validation questions (frozen release `gen_final_20261121_1308`).

## Test data

Questions 2,001–4,000 of `reserved/eq_reserved.jsonl` (Study 1 used 1–2,000), verified against
`reserved/SHA256SUMS`, with independent Phi-3.5-mini paraphrases from v2's `repara_test.py`, unchanged
(4 paraphrases, meaning check on, batch size 12). The same questions and wordings are used for every size.
This uses up the EntityQuestions reserve; later EntityQuestions confirmations need a new reserve.
If fewer than 1,000 questions survive the meaning check, that is reported as reduced power.

## Evaluation and signals

As Study 1: v2's `curve_eval.py` (forced answers and P("I don't know.") per wording) and v2's
`agreement_analysis.py` policies S1 (single wording), S2 (agreement), S3 (agreement × confidence), all
unchanged. Metric: accuracy at 2–5 % error (mean of 2, 3, 5 %), averaged over the two seeds per size.

## Endpoints

Co-primary, Bonferroni-corrected over two (97.5 % intervals):

- **P1, trend:** ordinary least-squares slope of (S3 − S1) against log10(parameters in billions:
  0.6, 1.7, 4, 8), in points per tenfold increase.
- **P2, largest model:** S3 − S1 at Qwen3-8B.

Secondary (95 % intervals): S3 − S1 and S2 − S1 at each size.

Descriptive (no test): greedy share of wrong, correct and "I don't know" answers for the base model and
for B at each size (v2's `evaluate_v2.py`), to show whether abstention training itself behaves the same
across size.

## Statistics

Percentile bootstrap over questions, 2,000 draws, seed 0. All sizes answer the same questions, so every
draw resamples questions once and recomputes all sizes and the slope jointly.

## Decision rules

- P1: **SHRINKS WITH SIZE** if the slope's 97.5 % interval lies entirely below 0; **GROWS WITH SIZE** if
  entirely above 0; otherwise **NO TREND SHOWN**.
- P2: **HELPS AT Qwen3-8B** if the 97.5 % interval lies entirely above 0; **HURTS AT Qwen3-8B** if entirely
  below; otherwise **NOT SHOWN AT Qwen3-8B**.

Both verdicts are reported together. The practical reading: P2 says whether the method is still worth its
extra compute at 8B; P1 says which way it is heading.

Expectation (not a hypothesis test): the gain shrinks with size, based on v2's single 4B observation. A
study with four sizes has little power for a slope; a null trend with a positive P2 would still be
informative.

## What does not change after freezing

Models, precision, recipe, training and test data, paraphraser and settings, policies, endpoints,
bootstrap and decision rules. `run_study2.sh` refuses to run if any code differs from the frozen release
or if v2's imported code differs from v2's frozen copy.

Allowed without re-freezing, only if a job runs out of memory, and recorded under "Deviations" in the
working copy of this file after the run: lower inference batch sizes (`PROBE_BS`, `EVAL_BS`), and
`TRAIN_SPLIT=1`, which halves the groups per step and doubles gradient accumulation (same effective batch;
v2.2's window-normalised accumulation makes the update equivalent up to floating-point order).

## Deviations

- Qwen3-8B training (both seeds) ran out of GPU memory with the default settings (groups_per_batch 4, grad_accum 4) and was rerun with `TRAIN_SPLIT=1` (groups_per_batch 2, grad_accum 8; same effective batch), as allowed by the pre-registration. All other jobs used the defaults.
