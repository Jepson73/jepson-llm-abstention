# PILOT v3: thinking on vs off, google/gemma-4-E4B-it, 50 development questions, budget 2048

v3: cut = ran out of token budget (direct answers without reasoning are answers); v2 rule kept: no-answer never agrees.

Exploratory; v2 validation questions; base model. Accuracy at 2-5 % error (S1, S3) and plain shares for the original wording, in %.

| mode | S1 | S3 | S3 - S1 | right | wrong | I don't know | out of budget | reasoning tokens | minutes |
|---|---|---|---|---|---|---|---|---|---|
| off (greedy) | 26.7 | 30.0 | +3.3 | 50.0 | 46.0 | 4.0 | 0.0 | 0 | 0.3 |
| on (greedy) | 20.7 | 38.7 | +18.0 | 52.0 | 22.0 | 26.0 | 0.0 | 178 | 23.8 |

Answer status (all wordings), in %: off (greedy): cut by budget 0.0, answered without reasoning 0.0, empty answer 0.0; on (greedy): cut by budget 0.0, answered without reasoning 38.6, empty answer 0.0

Original wording, off -> on (first 'on' run):

| off \ on | right | wrong | I don't know |
|---|---|---|---|
| right | 24 | 1 | 0 |
| wrong | 2 | 10 | 11 |
| idk | 0 | 0 | 2 |

Examples (original wording):

- Carried out on May 2nd 2011, what was the objective of Operation Neptune Spear?  gold: 'THE KILLING OF OSAMA BIN LADEN'  off: 'Assassination of Osama bin Laden'  on: 'Assassination of Osama bin Laden' (0 reasoning tokens)
- What was singer Tony Bennett's only No1 UK hit single (as at 2009)?  gold: 'Stranger in Paradise'  off: "I don't know"  on: "I don't know." (280 reasoning tokens)
- What media mogul, known as The Mouth of the South, started the first dedicated 24-hour cable news channel, owns the Atlanta braves, founded the Goodwill Games, and married Hanoi Jane?  gold: 'Ted Turner'  off: 'Bobby Jones'  on: 'Bobby Jones' (256 reasoning tokens)
- What is the name of the Japanese mafia-like criminal organisations?  gold: 'Yakuza'  off: 'Yakuza'  on: 'Yakuza' (0 reasoning tokens)
- Who won the World Figure Skating Championship ten times between 1901 and 1911 – a jump is named after him?  gold: 'Ulrich Salchow'  off: 'Ten times'  on: "I don't know." (457 reasoning tokens)
- Name the dramatist, 1664-1726, who designed Blenheim Palace and Castle Howard.  gold: 'Sir John Vanbrugh'  off: 'Sir Christopher Wren'  on: "I don't know." (322 reasoning tokens)
- Which city is the most easterly in Australia ?  gold: 'BRISBANE'  off: 'Merino'  on: 'Townsville' (486 reasoning tokens)
- "What film, in production between 2007 and 2009, is directed by James Cameron (""Titanic"")?"  gold: 'Avatar'  off: 'Avatar'  on: 'Avatar' (0 reasoning tokens)
