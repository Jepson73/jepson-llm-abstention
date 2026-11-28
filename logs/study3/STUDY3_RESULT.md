# v3 Study 3: one-pass agreement probe vs single-pass confidence (CONFIRMATORY)

Pre-registration: PREREG_study3.md. Qwen3 abstention adapters (B) from Studies 1-2, EntityQuestions reserve 2 (eq_test3) with Phi paraphrases. 1875 questions, seeds 0,1, 2000 joint bootstrap draws. Accuracy at 2-5 % error, percentage points.

| size | probe layer / alpha / val R2 (per seed) | S1 | S4 (1 pass) | S3 (3-5 passes) | S4 - S1 [95% CI] | S3 - S1 [95% CI] |
|---|---|---|---|---|---|---|
| Qwen3-0.6B | L24 / 1000 / 0.41; L20 / 100 / 0.34 | 2.77 | 3.36 | 3.64 | +0.59 [+0.20, +0.98] | +0.86 [+0.40, +1.41] |
| Qwen3-1.7B | L20 / 1000 / 0.24; L20 / 1000 / 0.23 | 6.08 | 6.76 | 7.66 | +0.68 [+0.21, +1.18] | +1.58 [+0.87, +2.42] |
| Qwen3-4B | L33 / 10000 / 0.25; L26 / 10000 / 0.22 | 6.85 | 7.46 | 8.28 | +0.60 [-0.07, +1.10] | +1.43 [+0.65, +2.22] |
| Qwen3-8B | L34 / 10000 / 0.25; L36 / 10000 / 0.23 | 8.64 | 8.49 | 9.72 | -0.15 [-0.63, +0.36] | +1.08 [+0.41, +1.82] |

**Primary (pooled S4 - S1): +0.43 [+0.13, +0.70]**

Sizes with S4 - S1 significantly below 0: none

**Pre-registered decision: ONE PASS HELPS**

Secondary:

- What one pass still misses (pooled S3 - S4): +0.81 [+0.44, +1.27]
- Share of the multi-pass gain recovered in one pass: 35 % [11 %, 56 %]
- Probe alone (pooled S4p - S1): -0.65 [-1.26, -0.08]
- Multi-pass agreement again (pooled S3 - S1, third replication): +1.24 [+0.84, +1.70]
