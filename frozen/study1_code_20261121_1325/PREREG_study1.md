# Pre-registration: v3 Study 1 — paraphrase agreement vs single-pass confidence

Written and frozen (`freeze_v3.sh study1`) before any reserved question is paraphrased or evaluated.
The hypothesis comes from v2's exploratory agreement analysis (`~/noether/logs/compare/agreement_all.txt`),
which used v2's test sets; those sets are development data for v3 and are not used here.

## Question

When a model trained to abstain answers the same question in several independent wordings, does the
agreement between those answers give a better abstention signal than the model's own confidence in a
single answer?

## Models (no training in this study)

v2's abstention adapters (B, λ = 0, balanced "I don't know" training), loaded read-only from the frozen
v2 release `~/noether/frozen/gen_final_20261121_1308` (tarball sha256 `e91de115…cced9`):

| Cell | Base model | Adapters | Test questions |
|---|---|---|---|
| 1 | Qwen/Qwen3-1.7B | `gen_eq_q17_L0_s0`, `_s1` | EntityQuestions reserve |
| 2 | Qwen/Qwen3-1.7B | `gen_tqa_q17_L0_s0`, `_s1` | TriviaQA reserve |
| 3 | utter-project/EuroLLM-1.7B-Instruct | `gen_eq_euro17_L0_s0`, `_s1` | EntityQuestions reserve |

These are all v2 cells that have both a B adapter and a reserved test set. Qwen3-4B × PopQA (where v2
showed the opposite) has no reserved set and is out of scope; model size is Study 2.

## Test data

- The first 2,000 questions of `reserved/eq_reserved.jsonl` and `reserved/tqa_reserved.jsonl`
  (verified against `reserved/SHA256SUMS`). Questions 2,001–4,000 of each file stay untouched for later
  confirmations.
- Independent paraphrases from microsoft/Phi-3.5-mini-instruct with v2's `repara_test.py`, unchanged
  (4 paraphrases, meaning check on, questions with fewer than 2 surviving paraphrases dropped), batch
  size 12 (v2's deviation for memory). Each question is therefore asked in 3–5 wordings.
- If fewer than 1,000 questions survive in a dataset, that is reported as reduced power; the analysis is
  not changed.

## Evaluation

v2's `curve_eval.py`, unchanged: forced answer and P("I don't know.") for every wording, greedy.
Policies from v2's `agreement_analysis.py`, unchanged, applied per question:

- **S1, single wording:** the original wording's answer; confidence = 1 − P(IDK).
- **S2, agreement:** the majority answer over wordings; confidence = share of wordings giving it.
- **S3, combined:** the majority answer; confidence = agreement × mean(1 − P(IDK)).

Answers are grouped by their own text only (first six normalised words), never by the gold answer.

## Endpoints

- **Metric:** accuracy at 2–5 % hallucination rate (mean of accuracy at 2, 3 and 5 % error on the
  question-level risk–coverage curve), as in v2.
- **Primary:** S3 − S1, averaged over the two seeds within each cell, then averaged over the three cells.
- **Secondary:** S2 − S1 pooled; S3 − S1 and S2 − S1 per cell.
- **Exploratory, descriptive only:** whether the per-cell gain is larger where B loses more correct
  answers (TriviaQA in v2); mean number of wordings per question (compute cost).

## Statistics

Percentile bootstrap over questions, 2,000 draws, seed 0. Cells 1 and 3 share the EntityQuestions
questions and are resampled jointly; TriviaQA is resampled independently. 95 % intervals.

## Decision rule (primary)

- **AGREEMENT HELPS:** pooled S3 − S1 CI entirely above 0, and no single cell with its S3 − S1 CI
  entirely below 0.
- **AGREEMENT HURTS:** pooled CI entirely below 0.
- **NOT SHOWN:** anything else.

Expected from v2 (development data): +0.61, +1.97 and +0.82 points, pooled ≈ +1.1. v2's per-cell
intervals were about ±0.7 points with ~2,000 questions, so a pooled effect of half that size is near the
detection limit. A null result here would mean the v2 hint does not replicate on fresh questions.

## What does not change after freezing

Models, adapters, test questions, paraphraser and settings, policies, endpoint, bootstrap and decision
rule. `run_study1.sh` refuses to run if any code differs from the frozen release or if v2's imported
code differs from v2's frozen copy. Any deviation is recorded in a "Deviations" section appended to
this file's working copy after the run, never by editing the frozen copy.
