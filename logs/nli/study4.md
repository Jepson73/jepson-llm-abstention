# EXPLORATORY: meaning-grouped agreement (NLI) vs text-grouped, Study 4 test sets

Judge microsoft/deberta-large-mnli, bidirectional entailment on '<question> <answer>'. 1856 questions, seeds 0,1, 1000 joint bootstrap draws. Accuracy at 2-5 % error, percentage points. Questions (x runs) where NLI merged at least one pair of text groups: 1327 of 22272 (6.0 %). Not pre-registered: hypothesis generation only.

| model | S1 | S3 (text) | S3n (NLI) | S3n - S3 [95% CI] | S3n - S1 [95% CI] |
|---|---|---|---|---|---|
| g2 | 8.74 | 9.54 | 9.22 | -0.31 [-0.73, +0.03] | +0.48 [-0.20, +1.42] |
| g4 | 10.40 | 11.56 | 11.41 | -0.14 [-0.40, +0.04] | +1.01 [+0.18, +1.63] |
| g12 | 10.28 | 11.35 | 11.12 | -0.23 [-0.66, -0.03] | +0.84 [-0.02, +1.89] |
| o7 | 6.07 | 7.32 | 7.27 | -0.04 [-0.31, +0.04] | +1.20 [+0.62, +2.02] |
| q4 | 7.04 | 8.59 | 8.58 | -0.02 [-0.28, +0.11] | +1.54 [+0.90, +2.34] |
| q8 | 8.60 | 9.83 | 9.71 | -0.13 [-0.30, +0.13] | +1.10 [+0.37, +1.91] |

- All models, S3 - S1 (text, as pre-registered): +1.18 [+0.79, +1.63]
- All models, S3n - S1 (NLI): +1.03 [+0.60, +1.48]
- **All models, S3n - S3 (what meaning-grouping adds): -0.15 [-0.31, -0.04]**

## Does the majority answer raise correct answers? (all questions, both seeds counted)

Right = a correct answer (not "I don't know"). Fixes = original wording wrong, majority right; breaks = original right, majority wrong; both wrong = consistent or scattered errors no vote can save.

| model | grouping | both right | fixes | breaks | net (fixes - breaks) | both wrong |
|---|---|---|---|---|---|---|
| g2 | text | 603 (16.2 %) | 55 (1.5 %) | 26 (0.7 %) | +29 (+0.8 pp) | 3028 (81.6 %) |
| g2 | nli | 603 (16.2 %) | 55 (1.5 %) | 26 (0.7 %) | +29 (+0.8 pp) | 3028 (81.6 %) |
| g4 | text | 665 (17.9 %) | 45 (1.2 %) | 44 (1.2 %) | +1 (+0.0 pp) | 2958 (79.7 %) |
| g4 | nli | 664 (17.9 %) | 44 (1.2 %) | 45 (1.2 %) | -1 (-0.0 pp) | 2959 (79.7 %) |
| g12 | text | 795 (21.4 %) | 61 (1.6 %) | 47 (1.3 %) | +14 (+0.4 pp) | 2809 (75.7 %) |
| g12 | nli | 794 (21.4 %) | 60 (1.6 %) | 48 (1.3 %) | +12 (+0.3 pp) | 2810 (75.7 %) |
| o7 | text | 570 (15.4 %) | 40 (1.1 %) | 42 (1.1 %) | -2 (-0.1 pp) | 3060 (82.4 %) |
| o7 | nli | 570 (15.4 %) | 39 (1.1 %) | 42 (1.1 %) | -3 (-0.1 pp) | 3061 (82.5 %) |
| q4 | text | 667 (18.0 %) | 42 (1.1 %) | 53 (1.4 %) | -11 (-0.3 pp) | 2950 (79.5 %) |
| q4 | nli | 666 (17.9 %) | 41 (1.1 %) | 54 (1.5 %) | -13 (-0.4 pp) | 2951 (79.5 %) |
| q8 | text | 790 (21.3 %) | 47 (1.3 %) | 44 (1.2 %) | +3 (+0.1 pp) | 2831 (76.3 %) |
| q8 | nli | 788 (21.2 %) | 46 (1.2 %) | 46 (1.2 %) | +0 (+0.0 pp) | 2832 (76.3 %) |

## Examples of merges (check by eye: are these really the same answer?)

- Who owns The Patriot Ledger?  
  answers: The Patriot | Thomas Jefferson | John Adams | The Patriot | The Patriot Ledger  
  groups: patriot | thomas jefferson | john adams | patriot | patriot
- Which country was Skywire Live created in?  
  answers: United States | USA | United States | USA | United States  
  groups: united states | united states | united states | united states | united states
- Where is Ulysses Tholus located?  
  answers: Ulysses | Greece | Mars | Greece | Ulysses Tholus  
  groups: ulysses | greece | mars | greece | ulysses
- Which company is MV Amastra produced by?  
  answers: MV | Meyer Werft | Amastra | MSC Cruises | MV Amastra  
  groups: mv | meyer werft | mv | msc cruises | mv
- Which country is Castle Rock Film Festival located in?  
  answers: Canada | UK | United Kingdom | London | Castle Rock  
  groups: canada | uk | uk | london | castle rock
- Who is the author of Folklore in the Old Testament Studies in Comparative Religion Legend and Law?  
  answers: James I. I. I. | James I. I. I. | James I. I. I. | James I. I. I. I. | James I. I. I. I.  
  groups: james i i i | james i i i | james i i i | james i i i | james i i i
- Which country was Lady Melody created in?  
  answers: Great Britain | Great Britain | United Kingdom | Australia | Great Britain  
  groups: great britain | great britain | great britain | australia | great britain
- What position does Thomas Salamon play?  
  answers: soccer | soccer player | President | forward | Captain  
  groups: soccer | soccer | president | forward | captain
- Which company is USCGC Dorado produced by?  
  answers: USCGC | Lockheed Martin | USCGC Dorado | USCGC Dorado | U.S. Coast Guard  
  groups: uscgc | lockheed martin | uscgc | uscgc | us coast guard
- What type of music does Old Time Rock and Roll play?  
  answers: country | Rock and Roll | rock and roll | country music | country  
  groups: country | rock and roll | rock and roll | country | country
- Who is the author of Zeitoun?  
  answers: T.E. Lawrence | Ahmed Khaled Tawfiq | T.E. Lawrence | Ahmed Shawqi | Ahmed Khaled Tawfik  
  groups: te lawrence | ahmed khaled tawfiq | te lawrence | ahmed shawqi | ahmed khaled tawfiq
- What music label is Moods of Marvin Gaye represented by?  
  answers: Motown Records | Motown | Motown | Motown | Motown  
  groups: motown records | motown records | motown records | motown records | motown records
- What kind of work does Sam Rasoul do?  
  answers: footballer | footballer | footballer | football | footballer  
  groups: footballer | footballer | footballer | footballer | footballer
- Who performed The Best of Emerson, Lake & Palmer?  
  answers: Emerson, Lake & Palmer | Emerson, Lake & Palmer | Emerson, Lake & Palmer | Yes | Emerson, Lake & Palmer  
  groups: emerson lake palmer | emerson lake palmer | emerson lake palmer | emerson lake palmer | emerson lake palmer
- Who founded Maybach Music Group?  
  answers: Mercedes-Maybach | Mercedes-Maybach | Karl Maybach | Mercedes-Maybach | Mercedes-Benz  
  groups: mercedesmaybach | mercedesmaybach | karl maybach | mercedesmaybach | mercedesmaybach
- Which country was Poltergeist II: The Other Side created in?  
  answers: USA | United States | USA | USA | USA  
  groups: usa | usa | usa | usa | usa
- Who owns Orange County Review?  
  answers: Orange County | Orange County | The Orange County Review | Orange County | Orange County  
  groups: orange county | orange county | orange county | orange county | orange county
- What kind of work does Joseph O. Hirschfelder do?  
  answers: chemical engineer | chemical engineering | thermodynamics | chemical engineering | chemical engineering  
  groups: chemical engineer | chemical engineer | thermodynamics | chemical engineer | chemical engineer
- Which language was Le dimensioni del mio caos written in?  
  answers: Italian | italiano | italiano | italiano | italiano  
  groups: italian | italian | italian | italian | italian
- What is the capital of Province of Isernia?  
  answers: Pico | Guinche | Pistoia | Guinche | Guimarães  
  groups: pico | guinche | pico | guinche | guimarães
- Which country was Confessions of a Teenage Drama Queen created in?  
  answers: United States | United States | USA | United States | United States  
  groups: united states | united states | united states | united states | united states
- What kind of work does Nadia Giosia do?  
  answers: actress | writer | medicine | poet | actor  
  groups: actress | writer | medicine | poet | actress
- What is Epiphanius of Salamis famous for?  
  answers: Epiphanius | Epiphanius | Epiphanius of Salamis | Epiphanius of Salamis | Epiphanius of Salamis  
  groups: epiphanius | epiphanius | epiphanius | epiphanius | epiphanius
- Which company is Teledyne Ryan Scarab produced by?  
  answers: Teledyne | Teledyne | Teledyne Ryan | Teledyne | Teledyne  
  groups: teledyne | teledyne | teledyne | teledyne | teledyne
- Where was Thorr's Hammer founded?  
  answers: Norse mythology | Norse mythology | Norse | Norse | Norway  
  groups: norse mythology | norse mythology | norse mythology | norse mythology | norway
