# v3 Study 5: agreement on a second dataset, TriviaQA (CONFIRMATORY)

Pre-registration: PREREG_study5.md. Abstention adapters (B, Study 4 recipe) trained on TriviaQA per model, TriviaQA reserve questions 2,001-4,000 with Phi paraphrases. 1981 questions, seeds 0,1, 2000 joint bootstrap draws. Accuracy at 2-5 % error, percentage points.

| model | family | S1 | S3 | S3 - S1 [95% CI] |
|---|---|---|---|---|
| Gemma 4 E2B | Gemma | 17.58 | 19.69 | +2.10 [+0.50, +3.74] |
| Gemma 4 E4B | Gemma | 22.77 | 23.73 | +0.96 [-0.64, +2.93] |
| Gemma 4 12B | Gemma | 30.14 | 32.12 | +1.99 [-0.08, +4.07] |
| OLMo 3 7B | OLMo | 15.03 | 17.21 | +2.18 [+0.99, +3.50] |
| Qwen3-4B | Qwen | 17.27 | 19.06 | +1.78 [+0.21, +3.32] |
| Qwen3-8B | Qwen | 24.46 | 25.16 | +0.70 [-1.15, +2.47] |

**Primary (S3 - S1 over all 6 models): +1.62 [+0.75, +2.46]**

Models with S3 - S1 significantly below 0: none

**Pre-registered decision: AGREEMENT REPLICATES ON TRIVIAQA**

Secondary:

- Gemma (mean of 3): S3 - S1 +1.68 [+0.45, +2.95]
- OLMo (mean of 1): S3 - S1 +2.18 [+0.99, +3.50]
- Qwen (mean of 2): S3 - S1 +1.24 [-0.14, +2.42]

## One-pass probe (S4, secondary)

| model | probe layer / alpha / val R2 (per seed) | S1 | S4 | S4 - S1 [95% CI] | S4p - S1 [95% CI] |
|---|---|---|---|---|---|
| Gemma 4 E2B | L33 / 10000 / 0.23; L24 / 10000 / 0.22 | 17.58 | 18.34 | +0.76 [-0.22, +1.78] | -4.51 [-6.46, -2.37] |
| Gemma 4 E4B | L29 / 10000 / 0.23; L25 / 10000 / 0.21 | 22.77 | 23.48 | +0.72 [-0.22, +1.77] | -3.72 [-5.88, -1.49] |
| Gemma 4 12B | L48 / 10000 / 0.28; L47 / 10000 / 0.36 | 30.14 | 30.83 | +0.69 [-0.93, +1.95] | -3.96 [-6.52, -1.52] |
| OLMo 3 7B | L31 / 10000 / 0.21; L31 / 10000 / 0.21 | 15.03 | 14.77 | -0.26 [-0.85, +0.69] | -3.96 [-5.47, -2.22] |
| Qwen3-4B | L35 / 10000 / 0.24; L34 / 10000 / 0.21 | 17.27 | 17.00 | -0.27 [-1.22, +0.59] | -5.06 [-6.80, -3.11] |
| Qwen3-8B | L36 / 10000 / 0.24; L36 / 10000 / 0.25 | 24.46 | 24.53 | +0.08 [-0.96, +1.39] | -4.93 [-7.18, -2.45] |

- All models, S4 - S1: +0.28 [-0.19, +0.79]
- All models, what one pass still misses (S3 - S4): +1.33 [+0.43, +2.16]
- Share of the multi-pass gain recovered in one pass: 18 % [-16 %, 54 %]
- All models, probe alone (S4p - S1): -4.36 [-5.34, -3.28]

## Abstention training across families (descriptive, greedy, share of all answers)

| model | wrong: base -> B | correct: base -> B | I don't know: base -> B |
|---|---|---|---|
| Gemma 4 E2B | 63.8 -> 9.0 % (-86 %) | 33.9 -> 25.0 % | 2.2 -> 66.0 % |
| Gemma 4 E4B | 50.8 -> 7.5 % (-85 %) | 41.0 -> 29.1 % | 8.3 -> 63.4 % |
| Gemma 4 12B | 44.1 -> 8.1 % (-82 %) | 50.7 -> 39.0 % | 5.2 -> 52.9 % |
| OLMo 3 7B | 23.1 -> 6.9 % (-70 %) | 24.7 -> 19.2 % | 52.2 -> 73.9 % |
| Qwen3-4B | 42.7 -> 7.9 % (-82 %) | 30.7 -> 23.1 % | 26.6 -> 69.0 % |
| Qwen3-8B | 28.9 -> 7.4 % (-75 %) | 40.6 -> 31.0 % | 30.5 -> 61.7 % |
