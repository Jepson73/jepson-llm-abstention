# PILOT: thinking on vs off, Qwen/Qwen3-1.7B, 200 development questions, budget 1024

Exploratory; v2 validation questions; base model. Accuracy at 2-5 % error (S1, S3) and plain shares for the original wording, in %.

| mode | S1 | S3 | S3 - S1 | right | wrong | I don't know | out of budget | reasoning tokens | minutes |
|---|---|---|---|---|---|---|---|---|---|
| off (greedy) | 4.3 | 7.0 | +2.7 | 30.5 | 48.0 | 21.5 | 0.0 | 0 | 0.7 |
| on (greedy) | 0.0 | 14.0 | +14.0 | 37.0 | 60.0 | 3.0 | 8.0 | 407 | 29.1 |

Original wording, off -> on (first 'on' run):

| off \ on | right | wrong | I don't know |
|---|---|---|---|
| right | 50 | 10 | 1 |
| wrong | 14 | 80 | 2 |
| idk | 10 | 30 | 3 |

Examples (original wording):

- Carried out on May 2nd 2011, what was the objective of Operation Neptune Spear?  gold: 'THE KILLING OF OSAMA BIN LADEN'  off: 'Operation Neptune Spear was a military operation conducted by the United States in 2011, aimed at capturing or neutralizing the leadership of the Islamic State of'  on: "The objective of Operation Neptune Spear was to target the Taliban's leadership and disrupt their operations in Afghanistan." (265 reasoning tokens)
- What was singer Tony Bennett's only No1 UK hit single (as at 2009)?  gold: 'Stranger in Paradise'  off: "I don't know."  on: '"I\'m Every Woman"' (268 reasoning tokens)
- What media mogul, known as The Mouth of the South, started the first dedicated 24-hour cable news channel, owns the Atlanta braves, founded the Goodwill Games, and married Hanoi Jane?  gold: 'Ted Turner'  off: "I don't know."  on: 'Ted Turner' (306 reasoning tokens)
- What is the name of the Japanese mafia-like criminal organisations?  gold: 'Yakuza'  off: 'Yakuza'  on: 'Yakuza' (132 reasoning tokens)
- Who won the World Figure Skating Championship ten times between 1901 and 1911 – a jump is named after him?  gold: 'Ulrich Salchow'  off: "I don't know."  on: 'Vladimir Kharlamov.' (606 reasoning tokens)
- Name the dramatist, 1664-1726, who designed Blenheim Palace and Castle Howard.  gold: 'Sir John Vanbrugh'  off: 'John Nash'  on: "I don't know." (856 reasoning tokens)
- Which city is the most easterly in Australia ?  gold: 'BRISBANE'  off: 'Sydney'  on: 'Darwin' (460 reasoning tokens)
- "What film, in production between 2007 and 2009, is directed by James Cameron (""Titanic"")?"  gold: 'Avatar'  off: "I don't know."  on: 'Avatar' (255 reasoning tokens)
