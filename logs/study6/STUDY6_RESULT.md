# v3 Study 6: agreement with and without thinking (CONFIRMATORY)

Pre-registration: PREREG_study6.md. Base models, TriviaQA reserve 3 (tqa_test6) with Phi paraphrases, 993 questions, 2000 joint bootstrap draws. Accuracy at 2-5 % error, percentage points.

| model | family | S1 off | S3 off | S1 on | S3 on | S3 on - S3 off [95% CI] |
|---|---|---|---|---|---|---|
| Qwen3-1.7B | Qwen | 6.31 | 6.31 | 2.99 | 12.25 | +5.94 [+3.36, +8.69] |
| Qwen3-4B | Qwen | 10.07 | 12.19 | 0.00 | 22.63 | +10.44 [+6.98, +14.60] |
| Gemma 4 E2B | Gemma | 8.49 | 17.59 | 6.78 | 16.75 | -0.84 [-3.52, +2.58] |
| Gemma 4 E4B | Gemma | 10.57 | 21.11 | 10.37 | 22.59 | +1.48 [-2.95, +6.95] |

**Primary (S3 with thinking - S3 without, mean of 4 models): +4.25 [+2.49, +6.41]**

Models with the difference significantly below 0: none

**Pre-registered decision: THINKING STRENGTHENS AGREEMENT**

Secondary:

- Qwen (mean of 2): S3 on - S3 off +8.19 [+5.92, +10.88]
- Gemma (mean of 2): S3 on - S3 off +0.32 [-2.17, +3.66]
- Agreement under thinking, S3 on - S1 on: +13.52 [+11.14, +15.97]
- Own confidence, S1 on - S1 off: -3.83 [-6.18, -2.52]
- S3 on against the better signal without thinking: +4.25 [+2.37, +6.29]

- Qwen3-1.7B: S3 on - S1 on +9.26 [+6.58, +12.08]; S1 on - S1 off -3.32 [-5.94, -0.94]; S3 on - best off +5.94 [+2.69, +8.06]
- Qwen3-4B: S3 on - S1 on +22.63 [+19.34, +26.59]; S1 on - S1 off -10.07 [-13.09, -6.48]; S3 on - best off +10.44 [+6.95, +14.40]
- Gemma 4 E2B: S3 on - S1 on +9.97 [+5.24, +13.39]; S1 on - S1 off -1.71 [-6.78, +0.54]; S3 on - best off -0.84 [-3.52, +2.58]
- Gemma 4 E4B: S3 on - S1 on +12.22 [+7.75, +17.79]; S1 on - S1 off -0.20 [-4.73, +2.72]; S3 on - best off +1.48 [-2.95, +6.95]

## Descriptive (original wording, share of questions; answer status over all wordings)

| model | right off → on | wrong off → on | I don't know off → on | cut by budget | answered without reasoning | reasoning tokens | minutes off / on |
|---|---|---|---|---|---|---|---|
| Qwen3-1.7B | 28.0 → 37.9 % | 54.1 → 56.6 % | 17.9 → 5.5 % | 1.8 % | 0.0 % | 429 | 4 / 235 |
| Qwen3-4B | 35.5 → 48.3 % | 41.9 → 42.0 % | 22.6 → 9.7 % | 10.2 % | 0.0 % | 638 | 9 / 865 |
| Gemma 4 E2B | 37.8 → 36.9 % | 60.8 → 37.7 % | 1.4 → 25.5 % | 0.0 % | 26.5 % | 247 | 3 / 292 |
| Gemma 4 E4B | 45.2 → 45.9 % | 49.5 → 30.0 % | 5.2 → 24.1 % | 0.1 % | 33.4 % | 184 | 6 / 469 |
