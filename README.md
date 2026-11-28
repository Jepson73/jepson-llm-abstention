# jepson-llm-abstention

Teaching small language models to say "I don't know", and to notice when they are guessing.

A language model that doesn't know the answer rarely says so. It guesses, and the guess looks exactly like knowledge. This repository holds a year of homelab experiments on that problem, run on two RTX 3060 graphics cards with open models from 0.6 to 12 billion parameters.

It is a careful hobby project, not peer-reviewed research. Every confirmatory study was preregistered, its code was frozen with checksums before it ran, and it was tested on questions no one had looked at. What didn't work is written down just like what did.

## The inspiration

The idea comes from Emmy Noether. Her theorem links symmetry to conservation in physics. Here the symmetry is simpler. A fact should survive being asked in different words. If a model really knows the answer, the answer stays the same however the question is phrased. If it is guessing, the answers drift apart.

## What was tested

1. **Abstention training.** A small LoRA adapter teaches the model to answer "I don't know" when it is likely to be wrong.
2. **Agreement over wordings.** At answer time the question is asked in five wordings. The model answers only if the answers agree and it sounds confident.
3. **Shortcuts.** Can a probe on the model's internal state predict that agreement from one pass? Do thinking models do better? Can it be made cheaper?

## Main results

Accuracy is measured at a strict error level, 2 to 5 percent wrong answers. All six studies were preregistered.

| Study | Question | Result |
|---|---|---|
| 1 | Does agreement over wordings beat the model's own confidence? | Yes, +1.1 points, three model and dataset combinations |
| 2 | Does that hold as models grow (Qwen3 0.6B to 8B)? | Yes, about +1 point at every size, no trend |
| 3 | Can a probe predict agreement from one pass? | Partly, +0.4 points, about a third of the gain |
| 4 | Other model families (Gemma 4, OLMo 3)? | Yes, +1.1 points |
| 5 | A second dataset (TriviaQA), six models? | Yes, +1.6 points |
| 6 | Does thinking help agreement? | On average +4.3 points, but only for Qwen3, at 60 to 100 times the compute |

- Abstention training cut wrong answers by 35 to 91 percent in every model and dataset tested. On questions the models often know it also cost 6 to 12 points of correct answers.
- Three wordings keep about 80 percent of the gain of five.
- After Study 6 (not preregistered), for both Gemma 4 models one answer from the abstention-trained model without thinking scored as well as five answers from the untrained model with thinking, at a few hundred times less compute. For Qwen3-4B thinking still won.
- Stricter training labels, grouping answers by meaning with an NLI model, early stopping and a thinking cascade did not help. Details are in `LAB_NOTEBOOK.md`.

## Repository layout

| Path | What it is |
|---|---|
| `LAB_NOTEBOOK.md` | The full project log, every study, result and deviation |
| `PREREG_study*.md` | Preregistrations, written and frozen before each study ran |
| `study1/` … `study6/` | Code for each study (run scripts, analysis) |
| `frozen/` | Exact code snapshots taken before each study, with SHA256 checksums |
| `results/**/summary.json` | Summary numbers per model and study |
| `logs/**/*.md` | Analysis reports |
| `analysis_v2/`, `analysis_v3/` | Charts and exploratory analyses (not preregistered) |
| `pilot_thinking/`, `pilot_s7/` | Small pilots that shaped later studies |
| `*.py` in the top folder | Shared code: data preparation, training, evaluation, agreement signals |

## Reproducing

See `SETUP.md` for what you need to add yourself (Python environments, models, data, optional settings). Data and trained adapters are not included. The question sets are rebuilt from the public datasets with fixed seeds.

Private details such as home paths and host names were removed for this public copy. `PUBLIC_CHANGES.md` lists every changed file with the checksum of the original, so the frozen checksums can still be matched.

## Read more

- Project page: [cramech.se/project2.php](https://www.cramech.se/project2.php#noether)

## License

MIT, see `LICENSE`. The datasets (TriviaQA, EntityQuestions, PopQA) and models (Qwen3, Gemma 4, OLMo 3, EuroLLM, Phi-3.5) have their own licenses.

## Citing

Aadalen, J. (2026). Project Noether. Teaching small language models to say "I don't know". https://github.com/jepson73/jepson-llm-abstention
