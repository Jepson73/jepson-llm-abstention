# Study 3: exploratory add-ons (not pre-registered)

Intervals are over test questions, conditional on each trained adapter and fitted probe; they do not include variation from training seeds, probe-layer choice or the probe's training sample.

## A. Per size and seed

| size | seed | S4 - S1 [95% CI] | S3 - S1 [95% CI] | probe test R2 |
|---|---|---|---|---|
| Qwen3-0.6B | 0 | +0.44 [+0.05, +0.91] | +0.89 [+0.36, +1.49] | 0.38 |
| Qwen3-0.6B | 1 | +0.73 [+0.20, +1.17] | +0.84 [+0.32, +1.46] | 0.24 |
| Qwen3-1.7B | 0 | +0.92 [+0.41, +1.51] | +1.69 [+0.98, +2.72] | 0.26 |
| Qwen3-1.7B | 1 | +0.43 [-0.12, +1.07] | +1.48 [+0.68, +2.28] | 0.25 |
| Qwen3-4B | 0 | +0.50 [-0.25, +1.12] | +1.51 [+0.60, +2.49] | 0.27 |
| Qwen3-4B | 1 | +0.71 [-0.27, +1.37] | +1.35 [+0.48, +2.24] | 0.28 |
| Qwen3-8B | 0 | -0.46 [-1.07, +0.12] | +0.75 [+0.00, +1.60] | 0.27 |
| Qwen3-8B | 1 | +0.16 [-0.43, +0.85] | +1.40 [+0.66, +2.40] | 0.27 |

## B. Subject overlap with the probe's training data

- Test questions whose subject also occurs in probe train/val: 24 of 1875
- Pooled S4 - S1 on all test questions: +0.43
- Pooled S4 - S1 on test questions with unseen subjects only: +0.46 [+0.17, +0.76]
- Same question bootstrap as the primary analysis; the conclusion applies to this selected subset only.

## C. Majority abstains, original wording answers

| size | seed | such questions | original answer correct | precision: these vs other answered | S4 - S1 | S4 - S1 with these abstaining |
|---|---|---|---|---|---|---|
| Qwen3-0.6B | 0 | 21 | 0 | 0 % vs 11 % | +0.44 | +0.44 |
| Qwen3-0.6B | 1 | 6 | 0 | 0 % vs 10 % | +0.73 | +0.73 |
| Qwen3-1.7B | 0 | 2 | 0 | 0 % vs 16 % | +0.92 | +0.92 |
| Qwen3-1.7B | 1 | 0 | 0 | 0 % vs 18 % | +0.43 | +0.43 |
| Qwen3-4B | 0 | 1 | 0 | 0 % vs 19 % | +0.50 | +0.50 |
| Qwen3-4B | 1 | 3 | 0 | 0 % vs 19 % | +0.71 | +0.71 |
| Qwen3-8B | 0 | 0 | 0 | 0 % vs 21 % | -0.46 | -0.46 |
| Qwen3-8B | 1 | 1 | 0 | 0 % vs 21 % | +0.16 | +0.16 |

Diagnostic analyses only: they help interpret the pre-registered result and are not alternative endpoints.
