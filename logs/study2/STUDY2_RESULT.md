# v3 Study 2: agreement gain across model size (CONFIRMATORY)

Pre-registration: PREREG_study2.md. Qwen3 family, abstention-trained (B, lambda = 0), EntityQuestions reserve questions 2001-4000 with Phi paraphrases. 1875 questions, seeds 0,1, 2000 joint bootstrap draws. Accuracy at 2-5 % error, percentage points.

| size | params (B) | S1 | S2 | S3 | S3 - S1 [95% CI] | S2 - S1 [95% CI] |
|---|---|---|---|---|---|---|
| Qwen3-0.6B | 0.6 | 2.65 | 3.62 | 3.56 | +0.91 [+0.38, +1.34] | +0.97 [+0.39, +1.50] |
| Qwen3-1.7B | 1.7 | 6.52 | 7.47 | 7.44 | +0.92 [+0.36, +1.62] | +0.95 [+0.38, +1.68] |
| Qwen3-4B | 4 | 7.29 | 8.16 | 7.96 | +0.67 [-0.07, +1.32] | +0.87 [-0.02, +1.72] |
| Qwen3-8B | 8 | 8.16 | 9.23 | 9.36 | +1.20 [+0.36, +1.90] | +1.07 [+0.17, +1.81] |

## Co-primary endpoints (97.5 % intervals, Bonferroni over two)

- **P1, trend:** slope of S3 - S1 per tenfold increase in parameters: +0.14 [-0.74, +0.99] -> **NO TREND SHOWN**
- **P2, largest model (Qwen3-8B):** S3 - S1 = +1.20 [+0.23, +2.03] -> **HELPS AT Qwen3-8B**

## Abstention training across size (descriptive, greedy, share of all answers)

| size | wrong: base -> B | correct: base -> B | I don't know: base -> B |
|---|---|---|---|
| Qwen3-0.6B | 9.2 -> 6.0 % (-35 %) | 2.2 -> 4.3 % | 88.6 -> 89.8 % |
| Qwen3-1.7B | 31.7 -> 8.3 % (-74 %) | 9.2 -> 9.4 % | 59.1 -> 82.2 % |
| Qwen3-4B | 16.3 -> 6.7 % (-59 %) | 9.8 -> 10.1 % | 74.0 -> 83.2 % |
| Qwen3-8B | 20.3 -> 7.7 % (-62 %) | 12.4 -> 12.1 % | 67.4 -> 80.2 % |
