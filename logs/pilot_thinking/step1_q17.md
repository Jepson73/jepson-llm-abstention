# PILOT: thinking on vs off, Qwen/Qwen3-1.7B, 50 development questions, budget 1024

Exploratory; v2 validation questions; base model. Accuracy at 2-5 % error (S1, S3) and plain shares for the original wording, in %.

| mode | S1 | S3 | S3 - S1 | right | wrong | I don't know | out of budget | reasoning tokens | minutes |
|---|---|---|---|---|---|---|---|---|---|
| off (greedy) | 0.0 | 0.7 | +0.7 | 10.0 | 52.0 | 38.0 | 0.0 | 0 | 0.2 |
| on (greedy) | 0.0 | 0.7 | +0.7 | 4.0 | 92.0 | 4.0 | 0.4 | 266 | 4.6 |

Original wording, off -> on (first 'on' run):

| off \ on | right | wrong | I don't know |
|---|---|---|---|
| right | 2 | 3 | 0 |
| wrong | 0 | 25 | 1 |
| idk | 0 | 18 | 1 |

Examples (original wording):

- Which company is British Railways class D2/10 produced by?  gold: 'North British Locomotive Company'  off: 'The British Railways class D2/10 was produced by the British Railways Company.'  on: 'British Locomotive Works (BLW)' (373 reasoning tokens)
- What position does Chad Brown play?  gold: 'linebacker'  off: 'Chad Brown plays the position of pitcher.'  on: 'Chad Brown plays the position of pitcher.' (134 reasoning tokens)
- Which language was Áine written in?  gold: 'Irish'  off: 'The language in which "Áine" was written is not specified in the provided information.'  on: 'English.' (274 reasoning tokens)
- Which country was How to Steal a Dog created in?  gold: 'South Korea'  off: 'United States'  on: 'The film "How to Steal a Dog" was created in the United Kingdom.' (205 reasoning tokens)
- Where is Sonoma International Film Festival located?  gold: 'Sonoma Valley'  off: 'Sonoma International Film Festival is located in Sonoma, California.'  on: 'Sonoma International Film Festival is located in Sonoma, California.' (126 reasoning tokens)
- Where was Albert Nalchajyan born?  gold: 'Gyumri'  off: "I don't know."  on: "I don't know." (402 reasoning tokens)
- What music label is We the Best Forever represented by?  gold: 'Cash Money Records'  off: "I don't know."  on: 'Polydor Records.' (245 reasoning tokens)
- Where was Lili de Hoyos Anderson educated?  gold: 'Brigham Young University'  off: "I don't know."  on: 'Lili de Hoyos Anderson was educated at Harvard University.' (184 reasoning tokens)
