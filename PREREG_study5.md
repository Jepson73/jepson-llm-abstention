# Pre-registration: v3 Study 5 — does the agreement gain replicate on a second dataset?

Written and frozen (`freeze_v3.sh study5`) before the second TriviaQA reserve is drawn, before Study 5's test
questions are paraphrased, and before any Study 5 model is trained or evaluated.

## Background

Studies 1–4 (confirmatory) showed that asking a question in 3–5 independent wordings and abstaining when the
answers disagree (S3) beats single-pass confidence (S1) by about one point of accuracy at 2–5 % error, in three
model families (Qwen3, Gemma 4, OLMo 3) and at sizes from 0.6B to 12B. Apart from one cell in Study 1 (Qwen3-1.7B
on TriviaQA, +1.14 [−0.03, +2.51]), all of that evidence comes from one dataset, EntityQuestions: short
template questions about a single entity and one relation. This study tests whether the gain depends on that
dataset, using TriviaQA, whose questions are written by trivia enthusiasts, vary in form and length, and cover
open topics without a fixed template.

## Models and recipe (as Study 4, unchanged)

The six Study 4 models: google/gemma-4-E2B-it, google/gemma-4-E4B-it, google/gemma-4-12B-it,
allenai/Olmo-3-7B-Instruct, Qwen/Qwen3-4B, Qwen/Qwen3-8B. All 4-bit. Abstention training B: v2's `train_v2.py`
unchanged, λ = 0, `--max_idk_frac 0.5`, LoRA r = 16, α = 32, lr 1e-4, 2 epochs, gradient checkpointing, seeds 0
and 1, 2 groups per step × 8 accumulation steps, through Study 4's launcher (`study4/s4_launch.py`: no fp32 cast,
LoRA without vision/audio modules). Environment `.venv4`, unchanged since Study 4 (`study4/venv4_freeze.txt`).
Phi-3.5-mini paraphrasing in `.venv`, as in Studies 1–4.

**Training data is TriviaQA:** v2's TriviaQA training and validation questions (frozen release
`gen_final_20261121_1308`), with knowledge labels per model from v2's `probe_knowledge.py`, unchanged. New
adapters are trained for every model; no Study 4 adapter is reused. This matches how v2 and Study 1 treated
TriviaQA (trained and tested in-domain).

## Pre-flight

As Study 4, on 16 of v2's TriviaQA validation questions: v2's `model_check.py` and `study4/eot_check.py`, same
pass criteria. The feature smoke test is not repeated (feature extraction is unchanged and passed for all six
models in Study 4). A failure stops the run before training; changing the model set requires an amendment
recorded and re-frozen before any of that model's Study 5 outputs exist.

## Data

- **Test:** questions 2,001–4,000 of `reserved/tqa_reserved.jsonl` (Study 1 used 1–2,000), verified against
  `reserved/SHA256SUMS`. Never used before.
- **Probe data:** `study5/reserve_tqa2.py` reconstructs the TriviaQA pool of `reserve_testset.py` (same seed),
  verifies that pool[:4000] reproduces `reserved/tqa_reserved.jsonl` in order, and takes pool[4000:7000] as
  `tqa_probe_train5` and pool[7000:7500] as `tqa_probe_val5` (development data). If the reconstruction does not
  reproduce the first reserve (for example because the source dataset changed), the run stops before any
  question is drawn.
- TriviaQA has no subject field; questions are split by id, as in v2. No overlap with v2's data, Study 1's test
  questions, or each other.
- All splits get independent Phi-3.5-mini paraphrases with v2's `repara_test.py`, unchanged (4 paraphrases,
  meaning check on, batch size 12). Fewer than 1,000 surviving test questions is reported as reduced power.
  Every model answers the same questions.

## Signals

Unchanged from Studies 1–4: S1 and S3 from v2's `agreement_analysis.py`; S4 and S4p exactly as Studies 3–4,
with probes from `study3/fit_probes.py` and features from `study4/extract_features4.py`, one probe per adapter.

## Endpoints

Metric: accuracy at 2–5 % error (mean of 2, 3, 5 %), averaged over the two seeds per model.

- **Primary:** S3 − S1 averaged over all six models.
- **Secondary (95 % intervals):**
  - S3 − S1 per model and per family (Gemma: mean of three; OLMo; Qwen: mean of two).
  - S4 − S1 and S4p − S1 over all six models and per model; S3 − S4; share of the multi-pass gain recovered in
    one pass, (S4 − S1) / (S3 − S1).
- **Descriptive (no test):** greedy shares of wrong, correct and "I don't know" answers for each base model and
  its B adapters; probe layer, α and validation R² per adapter; Study 4's EntityQuestions numbers for the same
  models, side by side, without a test of the difference.

## Statistics and decision rule

Percentile bootstrap over test questions, 2,000 draws, seed 0, all models resampled jointly (same questions).
95 % intervals.

- **AGREEMENT REPLICATES ON TRIVIAQA:** the primary interval lies entirely above 0, and no model has its S3 − S1
  interval entirely below 0.
- **AGREEMENT HURTS ON TRIVIAQA:** the primary interval lies entirely below 0.
- **NOT SHOWN:** anything else.

The primary analysis runs as soon as the test evaluations are done (`STUDY5_RESULT_primary`); the probe
secondaries are added afterwards (`STUDY5_RESULT`). The primary numbers are identical in both.

Expectation (not tested): positive, possibly smaller or noisier than on EntityQuestions. TriviaQA questions are
more varied, so paraphrases may change meaning more often, and models know more of the answers, which can leave
less room for an abstention signal. A null here would mean the gain is at least partly a property of
EntityQuestions-style questions.

## Uncertainty and limitations

Intervals come from bootstrapping test questions and are conditional on the trained adapters and fitted probes;
they do not capture variation from training seeds or probe selection. Models and dataset are crossed with Study 4,
but the two datasets are not compared by a test. English only; short answers; non-thinking mode; all models
4-bit with unquantised embeddings.

## What does not change after freezing

Models, precision, recipe, training data, test set, reserve procedure and split sizes, paraphraser and settings,
pre-flight criteria, feature position, probe family and selection, signals, endpoints, bootstrap and decision
rule. `run_study5.sh` refuses to run if any code differs from the frozen release, if v2's imported code differs
from v2's frozen copy, if Study 3's or Study 4's reused code differs from its frozen copy, or if `.venv4`'s
packages differ from `study4/venv4_freeze.txt`.

Pre-registered inference batch sizes: evaluation 16, knowledge labels 24, features 8. Allowed without
re-freezing, only if a job runs out of memory, and recorded under "Deviations" in the working copy of this file
after the run: lower inference batch sizes (`EVAL_BS`, `PROBE_BS`, `FEAT_BS`), and `TRAIN_GPB1=1` (1 group per
step × 16 accumulation steps, same effective batch). TriviaQA questions are longer than EntityQuestions, so
these may be needed.

## Deviations (added after the run)

- Gemma 4 E4B training ran out of memory on both seeds with 2 groups x 8 accumulation steps (logs kept as
  logs/study5/train_g4_s*_oom_attempt1.log). Resumed with the pre-registered TRAIN_GPB1=1 (1 x 16, same
  effective batch) for Gemma 4 E4B, Qwen3-4B and Gemma 4 E2B. Gemma 4 12B, OLMo 3 7B and Qwen3-8B were
  trained with 2 x 8.
- Gemma 4 E4B test evaluation ran out of memory with batch size 16 (logs kept as
  logs/study5/curve_g4_s*_test_oom_attempt1.log). Resumed with the pre-registered EVAL_BS=8 for all remaining
  evaluations (multi-wording test evaluation of Gemma 4 E4B, Qwen3-4B and Gemma 4 E2B, all greedy evaluations,
  and all probe-data evaluations). Gemma 4 12B, OLMo 3 7B and Qwen3-8B test evaluations used batch size 16.
