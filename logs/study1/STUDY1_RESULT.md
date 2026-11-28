# v3 Study 1: paraphrase agreement vs single-pass confidence (CONFIRMATORY)

Pre-registration: PREREG_study1.md. Accuracy at 2-5 % error, percentage points, 95 % percentile bootstrap (2000 draws). Models: v2 abstention adapters (B, lambda = 0), frozen release gen_final_20261121_1308. Test data: reserved questions, Phi paraphrases.

| cell | questions | seeds | S1 | S2 | S3 | S3 - S1 [95% CI] | S2 - S1 [95% CI] |
|---|---|---|---|---|---|---|---|
| Qwen3-1.7B x EntityQuestions | 1882 | 2 | 5.93 | 7.12 | 7.13 | +1.20 [+0.52, +1.93] | +1.19 [+0.46, +2.07] |
| Qwen3-1.7B x TriviaQA | 1987 | 2 | 9.62 | 10.21 | 10.76 | +1.14 [-0.03, +2.51] | +0.59 [-0.58, +2.00] |
| EuroLLM-1.7B x EntityQuestions | 1882 | 2 | 8.44 | 9.42 | 9.45 | +1.01 [+0.14, +1.52] | +0.98 [+0.10, +1.56] |

**Primary (pooled S3 - S1): +1.12 [+0.52, +1.60]**

Secondary (pooled S2 - S1): +0.92 [+0.34, +1.51]

Cells with S3 - S1 significantly below 0: none

**Pre-registered decision: AGREEMENT HELPS**
