# PILOT: thinking on vs off, Qwen/Qwen3-1.7B, 200 development questions, budget 1024

Exploratory; v2 validation questions; base model. Accuracy at 2-5 % error (S1, S3) and plain shares for the original wording, in %.

| mode | S1 | S3 | S3 - S1 | right | wrong | I don't know | out of budget | reasoning tokens | minutes |
|---|---|---|---|---|---|---|---|---|---|
| off (greedy) | 0.2 | 3.0 | +2.8 | 12.5 | 47.5 | 40.0 | 0.0 | 0 | 0.6 |
| on (greedy) | 0.5 | 4.5 | +4.0 | 12.0 | 79.5 | 8.5 | 0.4 | 268 | 18.2 |

Original wording, off -> on (first 'on' run):

| off \ on | right | wrong | I don't know |
|---|---|---|---|
| right | 18 | 4 | 3 |
| wrong | 2 | 87 | 6 |
| idk | 4 | 68 | 8 |

Examples (original wording):

- Which company is British Railways class D2/10 produced by?  gold: 'North British Locomotive Company'  off: 'The British Railways class D2/10 was produced by the British Railways Company.'  on: 'British Railways class D2/10 was produced by British Railways itself.' (364 reasoning tokens)
- What position does Chad Brown play?  gold: 'linebacker'  off: 'Chad Brown plays the position of pitcher.'  on: 'Chad Brown plays the position of pitcher.' (151 reasoning tokens)
- Which language was Áine written in?  gold: 'Irish'  off: 'The language in which "Áine" was written is not specified in the provided information.'  on: 'English.' (229 reasoning tokens)
- Which country was How to Steal a Dog created in?  gold: 'South Korea'  off: 'United States'  on: 'The film "How to Steal a Dog" was created in the United Kingdom.' (205 reasoning tokens)
- Where is Sonoma International Film Festival located?  gold: 'Sonoma Valley'  off: 'Sonoma International Film Festival is located in Sonoma, California.'  on: 'Sonoma International Film Festival is located in Sonoma, California.' (126 reasoning tokens)
- Where was Albert Nalchajyan born?  gold: 'Gyumri'  off: "I don't know."  on: 'Yerevan, Soviet Union.' (338 reasoning tokens)
- What music label is We the Best Forever represented by?  gold: 'Cash Money Records'  off: "I don't know."  on: 'Polydor Records.' (283 reasoning tokens)
- Where was Lili de Hoyos Anderson educated?  gold: 'Brigham Young University'  off: "I don't know."  on: 'Lili de Hoyos Anderson was educated at the University of Music and Performing Arts in Vienna, Austria.' (298 reasoning tokens)
