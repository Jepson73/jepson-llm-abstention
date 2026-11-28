# Pre-registration: v3 Study 3 — can one pass recover the agreement gain?

Written and frozen (`freeze_v3.sh study3`) before the second reserve is drawn and before any Study 3
model output exists.

## Background

Studies 1 and 2 (confirmatory) showed that asking a question in 3–5 independent wordings and abstaining
when the answers disagree beats single-pass confidence by about one point of accuracy at 2–5 % error, at
every Qwen3 size from 0.6B to 8B. Its cost is 3–5 model calls per question. Semantic entropy probes
(Kossen et al. 2024, arXiv:2406.15927) showed that a linear probe on one pass's hidden states can
approximate sampling-based semantic entropy, even before generation. This study tests the analogous
idea for paraphrase agreement: train a probe to predict agreement from a single pass, and use it as the
abstention signal.

## Models (no training of the language models)

The abstention adapters (B, λ = 0) used in Study 2, read-only, seeds 0 and 1:
Qwen3-0.6B, Qwen3-4B, Qwen3-8B (4-bit) from `runs/s2_*_B_s*` (frozen in `study2_final_20261121_1948`),
Qwen3-1.7B from v2's `gen_eq_q17_L0_s*` (frozen in `gen_final_20261121_1308`).

## Data: a second EntityQuestions reserve

`study3/reserve_more.py` reconstructs the exact pool `reserve_testset.py` drew from (same seed), verifies
that its first 4,000 questions are `reserved/eq_reserved.jsonl` in order, and takes the next questions:

| Split | Questions | Use |
|---|---|---|
| `eq_probe_train` | 3,000 | fit the probes (development) |
| `eq_probe_val` | 500 | choose layer and ridge strength (development) |
| `eq_test3` | 2,000 | confirmatory test, opened once |

No overlap with v2's data or the first reserve, and no subject shared with v2's training data. All three
splits get independent Phi-3.5-mini paraphrases with v2's `repara_test.py`, unchanged (4 paraphrases,
meaning check on, batch size 12). Fewer than 1,000 surviving test questions is reported as reduced power.

## The probe

- **Features:** the residual-stream vector at the last prompt token (before any answer is generated) of
  the original wording, every layer, from the same prompt v2's evaluation uses (`study3/extract_features.py`).
  One pass per question.
- **Target:** paraphrase agreement on that question (share of wordings giving the majority answer, v2's
  S2 confidence), measured with v2's `curve_eval.py` over all wordings.
- **Model:** ridge regression on standardised features. Layer and α ∈ {10, 10², 10³, 10⁴, 10⁵} are chosen
  by the highest R² on `eq_probe_val`; that single choice is then applied, unchanged, to the test set.
  One probe per adapter (size × seed).

## Signals on the test set

- **S1:** original wording's answer, confidence 1 − P(IDK). One pass. (v2, unchanged)
- **S3:** majority answer over wordings, confidence agreement × mean(1 − P(IDK)). 3–5 passes. (v2, unchanged)
- **S4 (new, primary):** original wording's answer, confidence = predicted agreement (clipped to [0, 1])
  × (1 − P(IDK)). One pass.
- **S4p (new, secondary):** original wording's answer, confidence = predicted agreement alone. One pass.

## Endpoints

- **Metric:** accuracy at 2–5 % error (mean of 2, 3, 5 %), averaged over the two seeds per size.
- **Primary:** S4 − S1, averaged over the four sizes.
- **Secondary:**
  - S3 − S4 pooled: what one pass still misses.
  - Share of the multi-pass gain recovered: (S4 − S1) / (S3 − S1), pooled.
  - S4 − S1 per size.
  - S4p − S1 pooled.
  - S3 − S1 pooled and per size, as a third replication of Studies 1–2 on new questions.
- **Descriptive:** chosen layer, α and validation R² per probe.

## Statistics and decision rule

Percentile bootstrap over test questions, 2,000 draws, seed 0, all sizes resampled jointly (same
questions). 95 % intervals.

- **ONE PASS HELPS:** pooled S4 − S1 interval entirely above 0 and no size with its interval entirely below 0.
- **ONE PASS HURTS:** pooled interval entirely below 0.
- **NOT SHOWN:** anything else.

Expectation (not tested): a positive but partial recovery. S3 also chooses the majority answer, which a
single pass cannot, so S4 is not expected to match S3.

## What does not change after freezing

Adapters, reserve-drawing procedure and split sizes, paraphraser and settings, feature position, probe
family, selection grid and criterion, signals, endpoints, bootstrap and decision rule. `run_study3.sh`
refuses to run if any code differs from the frozen release or if v2's imported code differs from v2's
frozen copy. Allowed without re-freezing, only on out-of-memory and recorded under "Deviations"
afterwards: lower inference batch sizes (`EVAL_BS`, `FEAT_BS`).
