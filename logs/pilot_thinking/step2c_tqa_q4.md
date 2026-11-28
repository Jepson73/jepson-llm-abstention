# PILOT v2: thinking on vs off, Qwen/Qwen3-4B, 200 development questions, budget 2048

v2: unfinished chains never count as agreeing (each is its own group); default budget 2048.

Exploratory; v2 validation questions; base model. Accuracy at 2-5 % error (S1, S3) and plain shares for the original wording, in %.

| mode | S1 | S3 | S3 - S1 | right | wrong | I don't know | out of budget | reasoning tokens | minutes |
|---|---|---|---|---|---|---|---|---|---|
| off (greedy) | 11.3 | 10.7 | -0.7 | 35.0 | 43.0 | 22.0 | 0.0 | 0 | 1.7 |
| on (greedy) | 0.0 | 24.0 | +24.0 | 46.0 | 44.5 | 9.5 | 10.9 | 653 | 174.0 |

Original wording, off -> on (first 'on' run):

| off \ on | right | wrong | I don't know |
|---|---|---|---|
| right | 57 | 11 | 2 |
| wrong | 28 | 51 | 7 |
| idk | 7 | 27 | 10 |

Examples (original wording):

- Carried out on May 2nd 2011, what was the objective of Operation Neptune Spear?  gold: 'THE KILLING OF OSAMA BIN LADEN'  off: 'To eliminate the al-Qaida in Pakistan (AQAP) leader Osama bin Laden from his hideout in Abbottabad, Pakistan.'  on: 'The objective of Operation Neptune Spear, carried out on May 2, 2011, was to **capture or kill Osama bin Laden**, the leader of al-Qaeda.' (161 reasoning tokens)
- What was singer Tony Bennett's only No1 UK hit single (as at 2009)?  gold: 'Stranger in Paradise'  off: "I don't know."  on: 'Tony Bennett\'s only No.1 UK hit single as of 2009 was "I\'ve Got You Under My Skin."' (565 reasoning tokens)
- What media mogul, known as The Mouth of the South, started the first dedicated 24-hour cable news channel, owns the Atlanta braves, founded the Goodwill Games, and married Hanoi Jane?  gold: 'Ted Turner'  off: 'Bob Barker'  on: 'Ted Turner' (145 reasoning tokens)
- What is the name of the Japanese mafia-like criminal organisations?  gold: 'Yakuza'  off: 'Yakuza.'  on: 'The main Japanese mafia-like organizations include the **Yakuza**, **Seven-Seven**, and **Kumi Sōsōkai**.' (263 reasoning tokens)
- Who won the World Figure Skating Championship ten times between 1901 and 1911 – a jump is named after him?  gold: 'Ulrich Salchow'  off: "I don't know."  on: '' (2048 reasoning tokens)
- Name the dramatist, 1664-1726, who designed Blenheim Palace and Castle Howard.  gold: 'Sir John Vanbrugh'  off: 'Sir John Vanbrugh.'  on: 'John Vanbrugh' (425 reasoning tokens)
- Which city is the most easterly in Australia ?  gold: 'BRISBANE'  off: 'Cairns.'  on: 'Port Macquarie.' (699 reasoning tokens)
- "What film, in production between 2007 and 2009, is directed by James Cameron (""Titanic"")?"  gold: 'Avatar'  off: 'Avatar.'  on: '' (2048 reasoning tokens)
