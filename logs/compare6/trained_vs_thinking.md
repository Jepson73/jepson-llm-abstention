# EXPLORATORY: our trained model without thinking vs the base model with thinking

Same 993 TriviaQA questions and wordings as Study 6, same scoring (study6/thinking_core.py). Trained = Study 5 abstention adapters (TriviaQA), thinking off, mean of seeds 0 and 1. Accuracy at 2-5 % error; paired bootstrap over questions, 2000 draws. Not pre-registered.

| model | original base, 1 call | original base, 5 wordings | trained, 1 call | trained, 5 wordings | base + thinking, 1 call | base + thinking, 5 wordings | minutes base / trained / base thinking (5 wordings) |
|---|---|---|---|---|---|---|---|
| Qwen3-4B | 10.07 | 12.19 | 13.58 | 15.01 | 0.00 | 22.63 | 9 / 9 / 865 |
| Gemma 4 E2B | 8.49 | 17.59 | 16.36 | 20.16 | 6.78 | 16.75 | 3 / 5 / 292 |
| Gemma 4 E4B | 10.57 | 21.11 | 22.61 | 25.61 | 10.37 | 22.59 | 6 / 9 / 469 |

Differences (positive = our trained model without thinking is better):

- Qwen3-4B, trained 1 call vs original base 1 call (what training adds): +3.51 [+0.03, +8.16]
- Qwen3-4B, trained 5 wordings vs original base 5 wordings: +2.82 [-0.12, +6.19]
- Qwen3-4B, trained 1 call vs base + thinking 5 wordings: -9.05 [-13.58, -4.97]
- Qwen3-4B, trained 5 wordings vs base + thinking 5 wordings: -7.62 [-11.73, -3.71]
- Qwen3-4B, trained 1 call vs base + thinking 1 call: +13.58 [+10.76, +17.14]
- Gemma 4 E2B, trained 1 call vs original base 1 call (what training adds): +7.87 [+1.80, +9.75]
- Gemma 4 E2B, trained 5 wordings vs original base 5 wordings: +2.57 [+0.20, +5.47]
- Gemma 4 E2B, trained 1 call vs base + thinking 5 wordings: -0.39 [-4.67, +3.88]
- Gemma 4 E2B, trained 5 wordings vs base + thinking 5 wordings: +3.41 [-0.20, +7.10]
- Gemma 4 E2B, trained 1 call vs base + thinking 1 call: +9.58 [+4.67, +12.82]
- Gemma 4 E4B, trained 1 call vs original base 1 call (what training adds): +12.03 [+6.53, +16.58]
- Gemma 4 E4B, trained 5 wordings vs original base 5 wordings: +4.50 [+0.52, +8.95]
- Gemma 4 E4B, trained 1 call vs base + thinking 5 wordings: +0.02 [-6.33, +6.09]
- Gemma 4 E4B, trained 5 wordings vs base + thinking 5 wordings: +3.02 [-2.77, +8.24]
- Gemma 4 E4B, trained 1 call vs base + thinking 1 call: +12.24 [+7.40, +17.25]

Minutes are for all 993 questions x 5 wordings on one RTX 3060; a single call costs about a fifth.
