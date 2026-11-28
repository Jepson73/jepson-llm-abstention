# Pre-registration: v3 Study 4 — does the agreement gain hold in other model families?

Written and frozen (`freeze_v3.sh study4`) before the third reserve is drawn and before any Study 4 model
is trained or evaluated on Study 4 data.

## Background

Studies 1–3 (confirmatory) showed that asking a question in 3–5 independent wordings and abstaining when
the answers disagree (S3) beats single-pass confidence (S1) by about one point of accuracy at 2–5 % error.
All of that evidence comes from Qwen3 models (0.6B–8B), apart from one EuroLLM-1.7B cell in Study 1's pooled
estimate. Study 3 found that a one-pass probe (S4) recovers about a third of the gain. A result found in a
single model family may be a property of that family's training rather than of the method. This study
repeats the test in two other families, built by other teams, on other data, with other tokenisers.

## Models

New families (role "new", they make up the primary endpoint):

| Tag | Model | Total parameters |
|---|---|---|
| g2 | google/gemma-4-E2B-it | 5.1B (2B effective; large per-layer embeddings) |
| g4 | google/gemma-4-E4B-it | 8.0B (4B effective) |
| g12 | google/gemma-4-12B-it | 12.0B |
| o7 | allenai/Olmo-3-7B-Instruct | 7.3B |

Reference (role "ref", secondary only): Qwen/Qwen3-4B and Qwen/Qwen3-8B, retrained with the Study 4 recipe.

Selection: the newest instruction-tuned releases of both families that fit the pipeline on two 12 GB cards
(compatibility tests `multigpu/compat_families.sh` and `multigpu/compat2.sh`, development data only, no
results). Not included because they do not fit: Gemma 4 26B-A4B (does not load on 2 × 12 GB in 4-bit),
Gemma 4 31B, OLMo 3 32B and Qwen3-32B (training does not fit). These are postponed, not dropped.

## Environment

`.venv4`: as `.venv` (Studies 1–3) except transformers 5.24.0 instead of 5.23.0, required by Gemma 4. Package
list frozen as `study4/venv4_freeze.txt`; the run refuses to start if `.venv4` differs. In the compatibility
test, Qwen3-1.7B gave identical forced answers on all 198 prompts and identical P(IDK) (max difference 0.000)
in both environments. Phi-3.5-mini paraphrasing runs in `.venv`, exactly as in Studies 1–3.

## Training recipe (all six models, identical)

Abstention training B: v2's `train_v2.py` unchanged, λ = 0, `--max_idk_frac 0.5`, LoRA r = 16, α = 32,
lr 1e-4, 2 epochs, gradient checkpointing, seeds 0 and 1, 2 groups per step × 8 accumulation steps. All
models 4-bit (NF4, double quantisation, bf16 compute). Knowledge labels per model from v2's
`probe_knowledge.py`, unchanged, on v2's EntityQuestions training and validation questions.

Two changes from Studies 1–3, applied to every model through `study4/s4_launch.py` (v2 code untouched):

1. **No fp32 cast.** peft's `prepare_model_for_kbit_training` casts all non-quantised weights to fp32. For
   Gemma 4 E2B/E4B this is a single 8.75 / 10.5 GiB embedding tensor that fits on neither card. Study 4 uses
   the same function without the cast: frozen weights stay bf16 (as they always were for Studies 1–2's bf16
   models); freezing and gradient checkpointing are unchanged; LoRA weights are created as before.
2. **LoRA on the language model only.** `target_modules="all-linear"` with vision and audio modules
   excluded; Gemma 4 loads its multimodal towers, which never see input here. No effect on Qwen or OLMo.
   The launcher refuses to train if any LoRA module lands in a vision or audio module.

A short comparison on Qwen3-4B (4-bit, 4 optimizer steps) gave the same validation loss before training
(0.603 vs 0.605) and similar but not identical loss afterwards (0.280 vs 0.301); without a same-recipe noise
baseline the difference cannot be attributed. Therefore Qwen is retrained here with the Study 4 recipe and
the Studies 1–3 Qwen adapters are not reused. Qwen3-4B is 4-bit here (bf16 in Study 2), so that every model
is quantised the same way.

## Pre-flight (per model, before any training; development data only)

On 16 questions of v2's EntityQuestions validation set: v2's `model_check.py` unchanged (special end-of-turn
token, no `<think>` output, answers not empty or cut off), `study4/eot_check.py` (the untrained model ends
at least 75 % of its answers with the end-of-turn token training will append, and no other special token ends
more than 10 %), and a feature-extraction smoke test. If any model fails, the run stops before training.
Dropping or changing a model then requires an amendment to this file, recorded and re-frozen before any of
that model's Study 4 outputs exist.

Known template details, fixed in advance: Gemma 4 12B's template appends an empty thinking block
(`<|channel>thought <channel|>`) to every prompt, which is how it disables thinking; it is left as the
template makes it. OLMo 3's default system text ("helpful function-calling AI assistant") is replaced by
v2's system prompt, as for every model.

## Data: a third EntityQuestions reserve

`study4/reserve_third.py` reconstructs the pool of `reserve_testset.py` (same seed), verifies that
pool[0:9500] reproduces `reserved/` and `reserved2/` in order, and draws:

| Split | Questions | Source | Use |
|---|---|---|---|
| `eq_test4` | 2,000 | pool[9500:11500] | confirmatory test, opened once |
| `eq_probe_train4` | 3,000 | following questions, subject not in `eq_test4` | fit probes (development) |
| `eq_probe_val4` | 500 | likewise | choose layer and ridge strength (development) |

No overlap with v2's data or earlier reserves; no subject shared with v2's training data or between the test
and probe splits (new compared with Study 3, following review). All splits get independent Phi-3.5-mini
paraphrases with v2's `repara_test.py`, unchanged (4 paraphrases, meaning check on, batch size 12). Fewer
than 1,000 surviving test questions is reported as reduced power. Every model answers the same questions.

## Signals

As in Studies 1–3, unchanged: S1 (original wording, confidence 1 − P(IDK), one pass) and S3 (majority answer
over wordings, confidence agreement × mean(1 − P(IDK)), 3–5 passes) from v2's `agreement_analysis.py`.
As in Study 3, unchanged: S4 (original answer, confidence = probe-predicted agreement × (1 − P(IDK)), one pass)
and S4p (probe-predicted agreement alone), with probes from `study3/fit_probes.py` (ridge on the last prompt
token's hidden states, every layer; layer and α ∈ {10, …, 10⁵} chosen by validation R²), one per adapter.
Features from `study4/extract_features4.py`, which differs from Study 3's only in reading the layer count from
the text config (Gemma 4 has a composite config).

## Endpoints

Metric: accuracy at 2–5 % error (mean of 2, 3, 5 %), averaged over the two seeds per model.

- **Primary:** S3 − S1 averaged over the four new-family models (g2, g4, g12, o7).
- **Secondary (95 % intervals):**
  - S3 − S1 per model, and per family (Gemma: mean of three; OLMo).
  - S3 − S1 for the Qwen reference (mean of 4B and 8B): a fourth replication, under the Study 4 recipe.
  - S4 − S1 and S4p − S1 over the new families and per model; S3 − S4; share of the multi-pass gain
    recovered in one pass, (S4 − S1) / (S3 − S1); S4 − S1 for the Qwen reference.
- **Descriptive (no test):** greedy shares of wrong, correct and "I don't know" answers for each base model
  and its B adapters (v2's `evaluate_v2.py`): does abstention training itself work in other families?
  Probe layer, α and validation R² per adapter.

## Statistics and decision rule

Percentile bootstrap over test questions, 2,000 draws, seed 0, all models resampled jointly (same questions).
95 % intervals.

- **AGREEMENT GENERALISES:** the primary interval lies entirely above 0, and no new-family model has its
  S3 − S1 interval entirely below 0.
- **AGREEMENT HURTS:** the primary interval lies entirely below 0.
- **NOT SHOWN:** anything else.

The primary analysis runs as soon as the test evaluations are done (`STUDY4_RESULT_primary`); the probe
secondaries are added afterwards (`STUDY4_RESULT`). The primary numbers are identical in both.

Expectation (not tested): a positive effect of similar size to Qwen's (about +1 point). A null in one family
would mean the gain is not universal, which is worth knowing either way.

## Known limitations

Family and size are confounded (three Gemma sizes, one OLMo size). All models are 4-bit, and bitsandbytes
does not quantise embeddings, so Gemma E2B/E4B keep large bf16 embedding tables. One dataset (EntityQuestions,
English, short factual answers). Thinking is off for every model, so this says nothing about reasoning modes.

## What does not change after freezing

Models, precision, recipe and its two changes, training data, reserve procedure and split sizes, paraphraser
and settings, pre-flight criteria, feature position, probe family and selection, signals, endpoints, bootstrap
and decision rule. `run_study4.sh` refuses to run if any code differs from the frozen release, if v2's imported
code differs from v2's frozen copy, if Study 3's probe code differs from its frozen copy, or if `.venv4`'s
packages differ from `study4/venv4_freeze.txt`.

Pre-registered inference batch sizes: evaluation 16, knowledge labels 24, features 8. Allowed without
re-freezing, only if a job runs out of memory, and recorded under "Deviations" in the working copy of this
file after the run: lower inference batch sizes (`EVAL_BS`, `PROBE_BS`, `FEAT_BS`), and `TRAIN_GPB1=1`
(1 group per step × 16 accumulation steps, same effective batch).
