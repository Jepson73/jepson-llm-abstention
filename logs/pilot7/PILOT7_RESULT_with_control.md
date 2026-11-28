# PILOT 7: stricter knowledge labels, can one answer do what five wordings did?

Exploratory. Qwen3-1.7B, abstention training B, seed 0; v2 EntityQuestions test questions (2000). Accuracy at 2-5 % error.

| variant | S1 (one call) | S3 (five calls) | wrong / right / I don't know (greedy) | training rows |
|---|---|---|---|---|
| std | 5.92 | 6.32 | 8.1 / 8.6 / 83.3 % | 769 answer + 769 IDK (dropped 6462 IDK) |
| k80 | 4.50 | 5.10 | 6.3 / 6.9 / 86.9 % | 575 answer + 575 IDK (dropped 6850 IDK) |
| k100 | 4.15 | 5.13 | 5.6 / 6.2 / 88.1 % | 386 answer + 386 IDK (dropped 7228 IDK) |
| std_small | 5.68 | 6.33 | 8.3 / 8.3 / 83.4 % | 386 answer + 386 IDK (dropped 6845 IDK) |

Differences (95 % paired bootstrap):

- k80_S1 minus std_S1: -1.42 [-2.12, -0.63]
- k80_S1 minus std_S3: -1.82 [-2.87, -0.88]
- k100_S1 minus std_S1: -1.77 [-2.40, -0.88]
- k100_S1 minus std_S3: -2.17 [-3.07, -1.25]
- std_small_S1 minus std_S1: -0.23 [-0.97, +0.57]
- std_small_S1 minus std_S3: -0.63 [-1.52, +0.12]

Reading: a stricter label helps if S1 rises above std's S1; it replaces agreement if it reaches std's S3.
