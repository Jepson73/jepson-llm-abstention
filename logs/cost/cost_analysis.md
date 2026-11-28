# EXPLORATORY: keeping the agreement gain at lower cost

Saved outputs only; point estimates, no intervals; accuracy at 2-5 % error in percentage points. Not pre-registered: hypothesis generation only.

## A. Fewer wordings, Study 4 (EntityQuestions), mean of six abstention-trained models

| variant | model calls per question | accuracy | gain over S1 | share of the five-wording gain kept |
|---|---|---|---|---|
| S1 | 1.00 | 8.52 | +0.00 |  |
| first 2 | 2.00 | 9.15 | +0.63 | 54 % |
| first 3 | 3.00 | 9.47 | +0.95 | 80 % |
| first 4 | 3.98 | 9.59 | +1.07 | 91 % |
| first 5 | 4.94 | 9.70 | +1.18 | 100 % |
| stop after 2 if unanimous | 3.15 | 9.17 | +0.65 | 55 % |
| stop after 3 if unanimous | 4.04 | 9.51 | +0.99 | 84 % |

## A. Fewer wordings, Study 5 (TriviaQA), mean of six abstention-trained models

| variant | model calls per question | accuracy | gain over S1 | share of the five-wording gain kept |
|---|---|---|---|---|
| S1 | 1.00 | 21.21 | +0.00 |  |
| first 2 | 2.00 | 22.30 | +1.09 | 67 % |
| first 3 | 3.00 | 22.47 | +1.27 | 78 % |
| first 4 | 3.99 | 22.64 | +1.43 | 88 % |
| first 5 | 4.97 | 22.83 | +1.62 | 100 % |
| stop after 2 if unanimous | 3.21 | 22.36 | +1.15 | 71 % |
| stop after 3 if unanimous | 4.04 | 22.62 | +1.41 | 87 % |

## B. Cascade, Study 6 (TriviaQA, base models): think only on the least confident questions

Cost is relative to agreement with thinking off on every question (five calls without thinking = 1x).

**Qwen3-1.7B** (best without thinking 6.31; thinking on everything costs 66x)

| share sent to thinking | accuracy | cost |
|---|---|---|
| 0 % | 6.31 | 1.0x |
| 10 % | 6.48 | 7.6x |
| 20 % | 6.81 | 14.3x |
| 30 % | 7.18 | 20.9x |
| 50 % | 7.15 | 34.2x |
| 70 % | 7.62 | 47.5x |
| 100 % | 12.25 | 67.5x |

**Qwen3-4B** (best without thinking 12.19; thinking on everything costs 101x)

| share sent to thinking | accuracy | cost |
|---|---|---|
| 0 % | 12.19 | 1.0x |
| 10 % | 12.52 | 11.1x |
| 20 % | 13.16 | 21.2x |
| 30 % | 13.86 | 31.2x |
| 50 % | 13.96 | 51.4x |
| 70 % | 15.81 | 71.5x |
| 100 % | 22.63 | 101.8x |

**Gemma 4 E2B** (best without thinking 17.59; thinking on everything costs 88x)

| share sent to thinking | accuracy | cost |
|---|---|---|
| 0 % | 17.59 | 1.0x |
| 10 % | 17.62 | 9.8x |
| 20 % | 17.62 | 18.6x |
| 30 % | 17.82 | 27.4x |
| 50 % | 17.79 | 45.1x |
| 70 % | 18.56 | 62.7x |
| 100 % | 16.92 | 89.1x |

**Gemma 4 E4B** (best without thinking 21.11; thinking on everything costs 76x)

| share sent to thinking | accuracy | cost |
|---|---|---|
| 0 % | 21.11 | 1.0x |
| 10 % | 21.28 | 8.6x |
| 20 % | 21.32 | 16.2x |
| 30 % | 21.38 | 23.8x |
| 50 % | 21.55 | 38.9x |
| 70 % | 21.42 | 54.1x |
| 100 % | 22.59 | 76.9x |

