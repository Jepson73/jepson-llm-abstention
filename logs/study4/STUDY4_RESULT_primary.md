# v3 Study 4: agreement across model families (CONFIRMATORY)

Pre-registration: PREREG_study4.md. Abstention adapters (B, Study 4 recipe) per model, EntityQuestions reserve 3 (eq_test4) with Phi paraphrases. 1856 questions, seeds 0,1, 2000 joint bootstrap draws. Accuracy at 2-5 % error, percentage points.

| model | family | role | S1 | S3 | S3 - S1 [95% CI] |
|---|---|---|---|---|---|
| Gemma 4 E2B | Gemma | new | 8.74 | 9.54 | +0.80 [+0.05, +1.72] |
| Gemma 4 E4B | Gemma | new | 10.40 | 11.56 | +1.16 [+0.34, +1.80] |
| Gemma 4 12B | Gemma | new | 10.28 | 11.35 | +1.07 [+0.26, +2.20] |
| OLMo 3 7B | OLMo | new | 6.07 | 7.32 | +1.25 [+0.69, +2.16] |
| Qwen3-4B | Qwen | ref | 7.04 | 8.59 | +1.55 [+0.92, +2.37] |
| Qwen3-8B | Qwen | ref | 8.60 | 9.83 | +1.23 [+0.40, +1.99] |

**Primary (S3 - S1 over the 4 new-family models): +1.07 [+0.65, +1.62]**

New-family models with S3 - S1 significantly below 0: none

**Pre-registered decision: AGREEMENT GENERALISES**

Secondary:

- Gemma (mean of 3): S3 - S1 +1.01 [+0.50, +1.61]
- OLMo (mean of 1): S3 - S1 +1.25 [+0.69, +2.16]
- Qwen reference, Study 4 recipe (fourth replication): S3 - S1 +1.39 [+0.83, +1.98]

## Abstention training across families (descriptive, greedy, share of all answers)

| model | wrong: base -> B | correct: base -> B | I don't know: base -> B |
|---|---|---|---|
| Gemma 4 E2B | 73.6 -> 9.3 % (-87 %) | 13.9 -> 12.5 % | 12.5 -> 78.2 % |
| Gemma 4 E4B | 41.2 -> 8.3 % (-80 %) | 15.2 -> 14.1 % | 43.6 -> 77.5 % |
| Gemma 4 12B | 44.7 -> 8.8 % (-80 %) | 17.7 -> 15.7 % | 37.5 -> 75.6 % |
| OLMo 3 7B | 10.0 -> 5.3 % (-47 %) | 6.3 -> 8.3 % | 83.7 -> 86.4 % |
| Qwen3-4B | 24.3 -> 6.7 % (-73 %) | 10.9 -> 10.4 % | 64.8 -> 82.9 % |
| Qwen3-8B | 21.4 -> 7.7 % (-64 %) | 13.6 -> 13.2 % | 65.0 -> 79.1 % |
