# PILOT v3: thinking on vs off, google/gemma-4-E2B-it, 200 development questions, budget 2048

v3: cut = ran out of token budget (direct answers without reasoning are answers); v2 rule kept: no-answer never agrees.

Exploratory; v2 validation questions; base model. Accuracy at 2-5 % error (S1, S3) and plain shares for the original wording, in %.

| mode | S1 | S3 | S3 - S1 | right | wrong | I don't know | out of budget | reasoning tokens | minutes |
|---|---|---|---|---|---|---|---|---|---|
| off (greedy) | 7.2 | 16.7 | +9.5 | 37.0 | 61.0 | 2.0 | 0.0 | 0 | 0.7 |
| on (greedy) | 8.0 | 19.8 | +11.8 | 33.5 | 39.0 | 27.5 | 0.1 | 281 | 65.9 |

Answer status (all wordings), in %: off (greedy): cut by budget 0.0, answered without reasoning 0.0, empty answer 0.0; on (greedy): cut by budget 0.1, answered without reasoning 22.0, empty answer 0.5

Original wording, off -> on (first 'on' run):

| off \ on | right | wrong | I don't know |
|---|---|---|---|
| right | 56 | 11 | 7 |
| wrong | 11 | 66 | 45 |
| idk | 0 | 1 | 3 |

Examples (original wording):

- Carried out on May 2nd 2011, what was the objective of Operation Neptune Spear?  gold: 'THE KILLING OF OSAMA BIN LADEN'  off: 'Eliminate Osama bin Laden'  on: 'Kill Osama bin Laden' (152 reasoning tokens)
- What was singer Tony Bennett's only No1 UK hit single (as at 2009)?  gold: 'Stranger in Paradise'  off: '"I Left My Heart in San Francisco"'  on: "I don't know." (653 reasoning tokens)
- What media mogul, known as The Mouth of the South, started the first dedicated 24-hour cable news channel, owns the Atlanta braves, founded the Goodwill Games, and married Hanoi Jane?  gold: 'Ted Turner'  off: 'Harrisson'  on: 'Hanoi Jane' (297 reasoning tokens)
- What is the name of the Japanese mafia-like criminal organisations?  gold: 'Yakuza'  off: 'Yakuza'  on: 'Yakuza' (155 reasoning tokens)
- Who won the World Figure Skating Championship ten times between 1901 and 1911 – a jump is named after him?  gold: 'Ulrich Salchow'  off: 'Axel Paulsen'  on: 'Axel Paulsen' (399 reasoning tokens)
- Name the dramatist, 1664-1726, who designed Blenheim Palace and Castle Howard.  gold: 'Sir John Vanbrugh'  off: 'Inigo Jones'  on: "I don't know" (421 reasoning tokens)
- Which city is the most easterly in Australia ?  gold: 'BRISBANE'  off: 'Darwin'  on: 'Darwin' (0 reasoning tokens)
- "What film, in production between 2007 and 2009, is directed by James Cameron (""Titanic"")?"  gold: 'Avatar'  off: 'Avatar'  on: 'Avatar' (0 reasoning tokens)
