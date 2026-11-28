# Pre-registration: v3 Study 6 — does agreement over wordings work better when the model thinks?

Written and frozen (`freeze_v3.sh study6`) before the third TriviaQA reserve is drawn, before its questions are
paraphrased, and before any Study 6 evaluation.

## Background

Studies 1–5 tested agreement over wordings with thinking switched off. An exploratory pilot
(`pilot_thinking/`, README "Exploratory pilot") on 200 TriviaQA development questions per model then compared
thinking off and on in base models. In all four piloted models, agreement with thinking on (S3) beat the best
signal without thinking: Qwen3-1.7B 16.5 vs 7.0, Qwen3-4B 24.0 vs 11.3, Gemma 4 E2B 19.8 vs 16.7, Gemma 4 E4B
29.0 vs 21.5 (accuracy at 2–5 % error). The mechanism differed by family: thinking made Qwen3 overconfident ("I
don't know" disappeared and its own confidence stopped working) and made Gemma 4 more cautious. Three sampled
repeats of Qwen3-1.7B varied by about 3 points, far less than the effect. The pilot also found and fixed three
measurement errors in its own code (unfinished chains counted as agreeing, direct answers counted as cut off,
memory in scoring); the version used here is pilot v3, after those fixes. This study tests the pilot's main
pattern on fresh questions with intervals.

## Models

Base models, no adapter (the Studies 1–5 adapters were trained without thinking). Both families switch thinking
on and off inside the same model through the chat template's `enable_thinking`:

| Tag | Model | Precision | Thinking batch size |
|---|---|---|---|
| q17 | Qwen/Qwen3-1.7B | bf16 | 16 |
| q4 | Qwen/Qwen3-4B | 4-bit | 8 |
| g2 | google/gemma-4-E2B-it | 4-bit | 8 |
| g4 | google/gemma-4-E4B-it | 4-bit | 4 |

Not included: OLMo 3 (its thinking version is a separate model, so on and off would not be the same model), and
larger models (thinking runtime). Environment `.venv4`, unchanged since Study 4 (`study4/venv4_freeze.txt`).

## Procedure (pilot v3, frozen as `study6/thinking_core.py`)

For each test question and each wording (original + paraphrases, up to 5), each model answers twice with v2's
system prompt: thinking off and thinking on, greedy decoding.

- Thinking off: up to 32 new tokens. Thinking on: up to 2,048 new tokens for reasoning and answer.
- The answer is the first non-empty line after the reasoning block (`</think>` for Qwen3, `<channel|>` for
  Gemma 4). If the model answers without a reasoning block, that answer counts.
- A chain is *cut* only if it used the whole token budget without closing its reasoning; it then has no answer
  and is scored as wrong, as v2 scores unfinished output.
- An "I don't know" answer counts as abstaining. Correctness: v2's alias matching, unchanged.
- P(IDK) is scored at the answer position (after the reasoning block when there is one).
- S1: original wording's answer, confidence 1 − P(IDK).
- S3: majority answer over wordings with v2's text grouping (first six normalised words), confidence = agreement
  × mean(1 − P(IDK)). A cut chain or an empty answer is no answer: it gets its own group and never agrees with
  anything; in a tie a real answer wins over no answer.

Greedy outputs of long chains can depend on which questions share a batch, so the thinking batch sizes above
and the question order are fixed. Reruns on the same hardware reproduce them; other hardware may differ in
individual chains.

## Data

`study6/reserve_tqa3.py` reconstructs the TriviaQA pool (same seed), verifies that pool[0:7500] reproduces
`reserved/tqa_reserved.jsonl` and `reserved_tqa2/` in order, and draws pool[7500:8500] as `reserved_tqa3/tqa_test6.jsonl`
(1,000 questions, never used). Phi-3.5-mini paraphrases with v2's `repara_test.py` in `.venv`, unchanged (4
paraphrases, meaning check on, batch size 12). Fewer than 500 surviving questions is reported as reduced power.

## Endpoints

Metric: accuracy at 2–5 % error (mean of 2, 3, 5 %), in percentage points.

- **Primary:** S3 with thinking minus S3 without thinking, mean over the four models.
- **Secondary (95 % intervals):**
  - the primary difference per model and per family (Qwen: mean of two; Gemma: mean of two);
  - S3 on − S1 on (agreement under thinking), overall and per model;
  - S1 on − S1 off (does thinking change the value of the model's own confidence?), overall and per model;
  - S3 on minus the better of S1 off and S3 off, overall and per model.
- **Descriptive (no test):** shares right / wrong / "I don't know" for the original wording in both modes; share
  of chains cut by the budget; share answered without reasoning; mean reasoning length; minutes per mode.

## Statistics and decision rule

Percentile bootstrap over test questions, 2,000 draws, seed 0, all models and both modes resampled jointly (same
questions). 95 % intervals.

- **THINKING STRENGTHENS AGREEMENT:** the primary interval lies entirely above 0, and no model has its interval
  entirely below 0.
- **THINKING WEAKENS AGREEMENT:** the primary interval lies entirely below 0.
- **NOT SHOWN:** anything else.

Expectation (from the pilot, not tested): positive, larger for Qwen3 than for Gemma 4.

## Uncertainty and limitations

Intervals come from bootstrapping test questions and are conditional on the models' greedy outputs; they do not
capture run-to-run variation of thinking chains (the pilot's three sampled repeats varied by about 3 points).
Base models only, so this says nothing about abstention-trained models in thinking mode. One dataset
(TriviaQA, English); small models; thinking costs roughly 30–100 times the computation per answer, and five
wordings multiply that again.

## What does not change after freezing

Models, precision, batch sizes, budget, prompt, parsing and scoring rules, grouping, test set, reserve
procedure, paraphraser and settings, endpoints, bootstrap and decision rule. `run_study6.sh` refuses to run if
any code differs from the frozen release, if v2's imported code differs from v2's frozen copy, if
`reserve_testset.py` differs from Study 3's frozen copy, or if `.venv4`'s packages differ from
`study4/venv4_freeze.txt`.

Allowed without re-freezing, only if a job runs out of memory, and recorded under "Deviations" after the run: a
lower scoring batch size (`SCORE_BS`, default 4; scoring only, no effect on generated answers). A different thinking batch size changes
greedy chains, so it would be a deviation to report with the reason, applied to the affected model only.
