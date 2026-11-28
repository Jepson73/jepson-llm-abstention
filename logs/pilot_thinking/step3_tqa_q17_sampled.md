# PILOT v2: thinking on vs off, Qwen/Qwen3-1.7B, 200 development questions, budget 2048

v2: unfinished chains never count as agreeing (each is its own group); default budget 2048.

Exploratory; v2 validation questions; base model. Accuracy at 2-5 % error (S1, S3) and plain shares for the original wording, in %.

| mode | S1 | S3 | S3 - S1 | right | wrong | I don't know | out of budget | reasoning tokens | minutes |
|---|---|---|---|---|---|---|---|---|---|
| off (greedy) | 4.3 | 7.0 | +2.7 | 30.5 | 48.0 | 21.5 | 0.0 | 0 | 0.7 |
| on (T=0.6 seed 0) | 4.2 | 16.7 | +12.5 | 40.0 | 54.5 | 5.5 | 0.7 | 438 | 46.9 |
| on (T=0.6 seed 1) | 1.5 | 15.2 | +13.7 | 37.5 | 53.5 | 9.0 | 0.8 | 446 | 50.8 |
| on (T=0.6 seed 2) | 1.2 | 13.7 | +12.5 | 35.5 | 58.0 | 6.5 | 0.8 | 441 | 49.8 |
- spread over 3 sampled runs, S1: min 1.2, max 4.2
- spread over 3 sampled runs, S3: min 13.7, max 16.7
- spread over 3 sampled runs, right: min 35.5, max 40.0
- spread over 3 sampled runs, wrong: min 53.5, max 58.0

Original wording, off -> on (first 'on' run):

| off \ on | right | wrong | I don't know |
|---|---|---|---|
| right | 53 | 7 | 1 |
| wrong | 17 | 74 | 5 |
| idk | 10 | 28 | 5 |

Examples (original wording):

- Carried out on May 2nd 2011, what was the objective of Operation Neptune Spear?  gold: 'THE KILLING OF OSAMA BIN LADEN'  off: 'Operation Neptune Spear was a military operation conducted by the United States in 2011, aimed at capturing or neutralizing the leadership of the Islamic State of'  on: 'The objective of Operation Neptune Spear was to eliminate key Taliban leaders and disrupt their operations in Kandahar, Afghanistan.' (437 reasoning tokens)
- What was singer Tony Bennett's only No1 UK hit single (as at 2009)?  gold: 'Stranger in Paradise'  off: "I don't know."  on: '"I\'m Still Here" (1965).' (589 reasoning tokens)
- What media mogul, known as The Mouth of the South, started the first dedicated 24-hour cable news channel, owns the Atlanta braves, founded the Goodwill Games, and married Hanoi Jane?  gold: 'Ted Turner'  off: "I don't know."  on: 'Ted Turner' (1336 reasoning tokens)
- What is the name of the Japanese mafia-like criminal organisations?  gold: 'Yakuza'  off: 'Yakuza'  on: 'Yakuza' (132 reasoning tokens)
- Who won the World Figure Skating Championship ten times between 1901 and 1911 – a jump is named after him?  gold: 'Ulrich Salchow'  off: "I don't know."  on: 'Antonin' (659 reasoning tokens)
- Name the dramatist, 1664-1726, who designed Blenheim Palace and Castle Howard.  gold: 'Sir John Vanbrugh'  off: 'John Nash'  on: 'James Stuart' (519 reasoning tokens)
- Which city is the most easterly in Australia ?  gold: 'BRISBANE'  off: 'Sydney'  on: 'Townsville' (644 reasoning tokens)
- "What film, in production between 2007 and 2009, is directed by James Cameron (""Titanic"")?"  gold: 'Avatar'  off: "I don't know."  on: 'Avatar' (315 reasoning tokens)
