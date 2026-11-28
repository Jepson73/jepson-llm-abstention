# PILOT: thinking on vs off, Qwen/Qwen3-4B, 200 development questions, budget 1024

Exploratory; v2 validation questions; base model. Accuracy at 2-5 % error (S1, S3) and plain shares for the original wording, in %.

| mode | S1 | S3 | S3 - S1 | right | wrong | I don't know | out of budget | reasoning tokens | minutes |
|---|---|---|---|---|---|---|---|---|---|
| off (greedy) | 2.3 | 6.0 | +3.7 | 10.0 | 33.5 | 56.5 | 0.0 | 0 | 1.5 |
| on (greedy) | 0.0 | 5.2 | +5.2 | 15.0 | 55.5 | 29.5 | 4.4 | 442 | 54.8 |

Original wording, off -> on (first 'on' run):

| off \ on | right | wrong | I don't know |
|---|---|---|---|
| right | 19 | 1 | 0 |
| wrong | 3 | 53 | 11 |
| idk | 8 | 57 | 48 |

Examples (original wording):

- Which company is British Railways class D2/10 produced by?  gold: 'North British Locomotive Company'  off: "I don't know."  on: 'The British Railways class D2/10 was produced by British Railways Engineering.' (964 reasoning tokens)
- What position does Chad Brown play?  gold: 'linebacker'  off: "I don't know."  on: 'Defensive end.' (221 reasoning tokens)
- Which language was Áine written in?  gold: 'Irish'  off: 'English.'  on: 'The work "Áine" was written in English.' (701 reasoning tokens)
- Which country was How to Steal a Dog created in?  gold: 'South Korea'  off: "I don't know."  on: 'The country where *How to Steal a Dog* was created is the United States.' (229 reasoning tokens)
- Where is Sonoma International Film Festival located?  gold: 'Sonoma Valley'  off: 'Sonoma International Film Festival is located in Sonoma, California.'  on: 'Sonoma, California.' (171 reasoning tokens)
- Where was Albert Nalchajyan born?  gold: 'Gyumri'  off: "I don't know."  on: "I don't know." (232 reasoning tokens)
- What music label is We the Best Forever represented by?  gold: 'Cash Money Records'  off: "I don't know."  on: "I don't know." (394 reasoning tokens)
- Where was Lili de Hoyos Anderson educated?  gold: 'Brigham Young University'  off: "I don't know."  on: "I don't know." (269 reasoning tokens)
