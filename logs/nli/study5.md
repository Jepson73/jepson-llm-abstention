# EXPLORATORY: meaning-grouped agreement (NLI) vs text-grouped, Study 5 test sets

Judge microsoft/deberta-large-mnli, bidirectional entailment on '<question> <answer>'. 1981 questions, seeds 0,1, 1000 joint bootstrap draws. Accuracy at 2-5 % error, percentage points. Questions (x runs) where NLI merged at least one pair of text groups: 2208 of 23772 (9.3 %). Not pre-registered: hypothesis generation only.

| model | S1 | S3 (text) | S3n (NLI) | S3n - S3 [95% CI] | S3n - S1 [95% CI] |
|---|---|---|---|---|---|
| g2 | 17.58 | 19.69 | 19.56 | -0.13 [-0.63, +0.55] | +1.98 [+0.50, +3.73] |
| g4 | 22.77 | 23.73 | 23.62 | -0.10 [-0.88, +0.26] | +0.86 [-0.84, +2.42] |
| g12 | 30.14 | 32.12 | 31.05 | -1.07 [-2.34, +0.05] | +0.92 [-1.21, +2.94] |
| o7 | 15.03 | 17.21 | 17.13 | -0.08 [-0.77, +0.17] | +2.10 [+0.77, +3.17] |
| q4 | 17.27 | 19.06 | 18.75 | -0.30 [-0.91, +0.22] | +1.48 [+0.03, +2.90] |
| q8 | 24.46 | 25.16 | 24.92 | -0.24 [-0.79, +0.68] | +0.46 [-1.11, +2.39] |

- All models, S3 - S1 (text, as pre-registered): +1.62 [+0.77, +2.46]
- All models, S3n - S1 (NLI): +1.30 [+0.52, +2.13]
- **All models, S3n - S3 (what meaning-grouping adds): -0.32 [-0.62, +0.01]**

## Does the majority answer raise correct answers? (all questions, both seeds counted)

Right = a correct answer (not "I don't know"). Fixes = original wording wrong, majority right; breaks = original right, majority wrong; both wrong = consistent or scattered errors no vote can save.

| model | grouping | both right | fixes | breaks | net (fixes - breaks) | both wrong |
|---|---|---|---|---|---|---|
| g2 | text | 1349 (34.0 %) | 133 (3.4 %) | 88 (2.2 %) | +45 (+1.1 pp) | 2392 (60.4 %) |
| g2 | nli | 1348 (34.0 %) | 132 (3.3 %) | 89 (2.2 %) | +43 (+1.1 pp) | 2393 (60.4 %) |
| g4 | text | 1642 (41.4 %) | 149 (3.8 %) | 107 (2.7 %) | +42 (+1.1 pp) | 2064 (52.1 %) |
| g4 | nli | 1640 (41.4 %) | 144 (3.6 %) | 109 (2.8 %) | +35 (+0.9 pp) | 2069 (52.2 %) |
| g12 | text | 1989 (50.2 %) | 106 (2.7 %) | 107 (2.7 %) | -1 (-0.0 pp) | 1760 (44.4 %) |
| g12 | nli | 1983 (50.1 %) | 106 (2.7 %) | 113 (2.9 %) | -7 (-0.2 pp) | 1760 (44.4 %) |
| o7 | text | 1291 (32.6 %) | 145 (3.7 %) | 111 (2.8 %) | +34 (+0.9 pp) | 2415 (61.0 %) |
| o7 | nli | 1290 (32.6 %) | 146 (3.7 %) | 112 (2.8 %) | +34 (+0.9 pp) | 2414 (60.9 %) |
| q4 | text | 1311 (33.1 %) | 130 (3.3 %) | 103 (2.6 %) | +27 (+0.7 pp) | 2418 (61.0 %) |
| q4 | nli | 1307 (33.0 %) | 128 (3.2 %) | 107 (2.7 %) | +21 (+0.5 pp) | 2420 (61.1 %) |
| q8 | text | 1805 (45.6 %) | 118 (3.0 %) | 94 (2.4 %) | +24 (+0.6 pp) | 1945 (49.1 %) |
| q8 | nli | 1805 (45.6 %) | 114 (2.9 %) | 94 (2.4 %) | +20 (+0.5 pp) | 1949 (49.2 %) |

## Examples of merges (check by eye: are these really the same answer?)

- What vocal musical term means literally 'in the style of the church/chapel'?  
  answers: Chorale | ORGANUM | ORGANUM | ORGANUM | Choral  
  groups: chorale | organum | organum | organum | chorale
- There are two perennial vegetables, rhubarb and which other?  
  answers: Spinach | POTATO | Potatoes | Asparagus | Asparagus  
  groups: spinach | potato | potato | asparagus | asparagus
- What was poet Lord Byron's first name?  
  answers: John | John | Lord Byron | Lord | John  
  groups: john | john | lord byron | lord byron | john
- The Dewey Decimal, Universal Decimal, and Bliss Bibliographic classifications are used by?  
  answers: Library | Library | Librarians | Library | Librarians  
  groups: library | library | library | library | library
- JB Who wrote the novel ‘Greenmantle’?  
  answers: Herman Melville | H.P.LOVECRAFT | H.P. LOVECRAFT | Shirley Jackson | H.P. Lovecraft  
  groups: herman melville | hplovecraft | hplovecraft | shirley jackson | hplovecraft
- By what name is the English entertainer and Disc Jockey James Wilson Vincent better known?  
  answers: James Wilson Vincent | James Wilson Vincent | James Wilson Vincent | James Wilson Vincent | James Wilson  
  groups: james wilson vincent | james wilson vincent | james wilson vincent | james wilson vincent | james wilson vincent
- An aria sung by the unknown prince 'Calaf' in Puccini's 'Turandot', how does 'Nessum Dorma' translate into English?  
  answers: NEVER SLEEP | 'NEITHER SLEEP NOR DEATH' | 'NEITHER SLEEPS' | 'Nessum Dorma' | 'Nessum Dorma'  
  groups: never sleep | neither sleep nor death | never sleep | nessum dorma | nessum dorma
- Jezebel, was the wife of which biblical King?  
  answers: AHAZARIAS | Ahab | Ahab | David | AHAZARIA  
  groups: ahazarias | ahab | ahab | david | ahazarias
- To which race of people did Goliath belong?  
  answers: Philistine | Philistines | Philistines | Philistines | Philistines  
  groups: philistine | philistine | philistine | philistine | philistine
- Who authored the 1823 immortal poem, "A Visit from St. Nicholas"?  
  answers: 'Twas the Night Before Christmas | 'Twas the Night Before Christmas | Tucker | 'Twas the Night Before Christmas | 'Twas the Night Before Christmas, 'Twas the Night Before Christmas  
  groups: twas night before christmas | twas night before christmas | tucker | twas night before christmas | twas night before christmas
- If she were real, whose measurements would be an unnatural 39-18-33?  
  answers: Marilyn Monroe | Female | 39-18-33 | 39-18-33 | A woman  
  groups: marilyn monroe | female | 391833 | 391833 | female
- "Who created the character of Doctor Finlay in the British TV series (1962-1971) ""Dr Finlay's Casebook""?"  
  answers: 'DR FINLAY' | Doctor Finlay | Peter Cook | Peter Jones | Doctor Finlay  
  groups: dr finlay | dr finlay | peter cook | peter jones | dr finlay
- What common name is given to the lowest temperature at which a material gives off enough flammable vapour for it to ignite?  
  answers: Flash point | Flashpoint | Flash point | Flash point | Flash point  
  groups: flash point | flash point | flash point | flash point | flash point
- In the Bible who was the son of Abraham and Hagar  
  answers: Ishmael | Ishmael | Ishmael | Ishmael | ISMAEL  
  groups: ishmael | ishmael | ishmael | ishmael | ishmael
- Who's missing: Bashful, Doc, Dopey, Grumpy, Happy, Sleepy  
  answers: Grumpy | Doc | Doc | Doc | Doc  
  groups: grumpy | grumpy | grumpy | grumpy | grumpy
- What was the name given to Barbary pirates who raided ships in the Mediterranean and the south European coast from bases on the north coast of Africa?  
  answers: Barbary pirates | Barbary Corsairs | North Africa | Corsairs | Barbary pirates  
  groups: barbary pirates | barbary corsairs | north africa | barbary corsairs | barbary pirates
- A baby's first teeth are called what?  
  answers: DECIDULES | Deciduous | Deciduous | DECIDUELS | Deciduous  
  groups: decidules | decidules | decidules | decidules | decidules
- "What did Shylock ask for a pound of in ""The Merchant of Venice""?"  
  answers: LEBANON | LEATHER | A pound of flesh | LEANS | A pound of flesh  
  groups: lebanon | leather | pound of flesh | lebanon | pound of flesh
- What is the least populous borough of New York City?  
  answers: Brooklyn | THE BRONX | Brooklyn | The Bronx | Brooklyn  
  groups: brooklyn | brooklyn | brooklyn | brooklyn | brooklyn
- What was the name of the Volkswagen Beetle which made it's first appearance in The Love Bug?  
  answers: The Beetle | Beetle | Beetle | VW Beetle | Beetle  
  groups: beetle | beetle | beetle | beetle | beetle
- By what name was the singer Ronnie Wycherley better known?  
  answers: Ronnie redhead | 'BOY' | Ronnie Wycherley | Ronnie | Ronnie Wycherley  
  groups: ronnie redhead | boy | ronnie wycherley | ronnie wycherley | ronnie wycherley
- Who famously had children with both Julius Caesar and Mark Antony?  
  answers: Octavia | Octavian | Octavian | Octavian | Octavian  
  groups: octavia | octavia | octavia | octavia | octavia
- On what day of the month did the Roman ‘Ides’ of March fall?  
  answers: 15 | Ides of March | 15 | Ides of March | March 15  
  groups: 15 | ides of march | 15 | ides of march | 15
- What was the name of the family in the TV series Bread  
  answers: The family in the TV series Bread | The family | Bread | The I don't know. | The Bakers  
  groups: family in tv series bread | family in tv series bread | family in tv series bread | <IDK> | bakers
- Who's missing: Frank Sinatra, Sammy Davis, Jr., Peter Lawford and Joey Bishop  
  answers: Frank Sinatra | Frank Sinatra | Frank Sinatra, Sammy Davis, Jr., Peter Lawford, and Joey Bishop | Marilyn Monroe | Peter Lawford  
  groups: frank sinatra | frank sinatra | frank sinatra | marilyn monroe | frank sinatra
