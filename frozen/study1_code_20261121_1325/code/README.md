# Noether v3: use the variance, don't train it away

Separate research track. v3 changes the premise of v2, so its results are never pooled or
compared with v2 results as if they came from the same experiment. v3 never writes into
`~/noether` (v2); everything imported from v2 is listed with source and SHA256 in
`LINEAGE.sha256`.

## Lineage

| Version | Where | Idea | Status / what it showed |
|---|---|---|---|
| **v1** (2025) | `<old machine>/Python-LLM old files` (other machine) | PEFT "Noether" adapter: symmetry losses on hidden states, Falcon3-3B, single RTX 3060 | Archived. Never tested the idea: inputs held only the prompt (loss stuck at 7–10), "paraphrases" were noise on hidden states, the confidence loss minimised entropy (pushes toward overconfidence), eval was 50 TruthfulQA questions at T = 1. |
| **v2** (Nov 2026) | `~/noether` | Train invariance: JS divergence between answer distributions across paraphrases (λ · JS) on top of balanced abstention training | Finished. See below. |
| **v3** (this folder) | `~/noetherv3` | Treat cross-wording / cross-sample variance as a **signal** of not knowing, and teach the model to recognise it | Started; nothing new built yet. |

### What v2 established (details: `~/noether/README.md`, `~/noether/logs/compare/`)
- Balanced "I don't know" training is the large effect: Qwen3-1.7B / PopQA hallucinations fell
  from ~44 % to ~4–6 % of answers with no loss of correct answers.
- The invariance loss gave more correct answers at a matched hallucination rate on
  Qwen3-1.7B / PopQA: +0.83 pp [+0.43, +1.36], pre-registered, 3 seeds, independent (Phi)
  test paraphrases.
- It did **not** generalise in the first three new cells (Qwen3-1.7B on EntityQuestions and
  TriviaQA, EuroLLM-1.7B on PopQA): primary effects −0.42, −0.62, +0.18 pp, all CIs including 0.
  Night 2 (EuroLLM × EntityQuestions, Qwen3-4B × PopQA, λ sweep) and the final pre-registered
  decision: `~/noether/logs/compare/GENERALIZATION_SUMMARY.md`.
- Consistent in every cell: fewer greedy errors, higher precision, better calibration (ECE).
  In practice a caution dial rather than better self-knowledge.
- Exploratory (designed after seeing results): agreement across wordings at answer time helps
  the λ = 0 models more than the λ = 10 models. Interpretation to test: training invariance
  erases the disagreement that reveals guessing. This observation motivates v3.

### Frozen v2 releases (on the training machine `~/noether/frozen/`, copies on <backup host>)
| Release | Content | Tarball SHA256 |
|---|---|---|
| `full_q17_20261120_1606` | Qwen3-1.7B / PopQA full run + replication pre-registration | `861b89b09a8cb65586d4a3e6f19f167cd2dfc0e5efc207ce5119ed5fac380354` |
| `full_q17_20261120_1721` | + replication (seed 2, Phi test set) | `06476a684d02ad3a946fa7f4ee581b2660f4efee2408d2ba22e2db667ccb4486` |
| `gen_code_20261120_1806` | v2.2 code + generalisation pre-registration | (folder only, see its `SHA256SUMS`) |
Backups: `<backup host>:<backup folder>` and `<backup folder>`.

## v3 premise and candidate directions
A model that does not know an answer tends to answer differently each time it is asked
independently (different wordings, different samples). v2 suppressed that variance; v3 uses it.
1. **Answer-time agreement (baseline).** Ask k independent wordings, answer with the majority,
   abstain when they disagree. No training; k times the compute. (`agreement_analysis.py`)
2. **Learn to predict one's own disagreement.** Sample the model many times during data
   preparation; where it disagrees with itself the target becomes "I don't know" / low
   confidence, so a single answer carries what k answers would have shown.
3. **Cascade.** Answer directly when confident; re-ask independently only when the first answer
   looks uncertain, so the extra compute goes where it helps.
4. **Abstention-aware reinforcement learning** (later): reward correct +1, "I don't know" 0,
   wrong answers a larger penalty, so guessing stops paying.

Not "are you sure?" in the same conversation: models tend to change correct answers when
challenged, and their explanations are often post-hoc. Re-asking must be independent.

## Rules for this track
- Pre-register each confirmatory test before running it, as in v2 (`PREREG_*.md`, frozen first).
- Choose methods on development data only; v2's test sets have been looked at and are not
  fresh for v3 confirmations. New confirmation questions come from unused pools
  (EntityQuestions has ~22k test questions, TriviaQA ~18k validation; only 2000 of each were used)
  or a new dataset (e.g. Natural Questions).
- Imported code is unchanged unless a new version is declared here, with what changed and why.
  The B baseline (`train_v2.py`, λ = 0) stays byte-identical to v2 so baselines are comparable.
- Imported data under `data/` is read-only. New data goes in new folders.
- v3 has its own Python environment (`.venv`, exact v2 package versions in
  `requirements.lock.txt`) and will get its own freeze script; v2's `run_*.sh` / `freeze_code.sh`
  are not imported because they act on `~/noether`.

## Layout
| Path | Content |
|---|---|
| `*.py` | imported from v2 (see `LINEAGE.sha256`), plus new v3 code as it is written |
| `tests/` | v2 smoke and unit tests (run with `bash tests/run_smoke.sh`) |
| `data/` | imported model-independent v2 data, read-only |
| `runs/`, `results/`, `logs/`, `checks/`, `frozen/` | v3 outputs only |
| `LINEAGE.sha256` | every imported file: SHA256, v3 path, v2 source, match with the frozen v2 release |

## Preconditions for v3 (decided 2026-11-21, before any v3 experiment)

### Confirmation data
- Fresh confirmation questions are reserved once, before any v3 development, by
  `reserve_testset.py`: every question v2's data preparation *looked at* (including rejected
  candidates) is reconstructed and excluded, the reconstruction is checked against v2's data
  files, and the reserve is drawn from the test bucket only (EntityQuestions: no subject shared
  with v2 train/val). The generated section below records sizes and SHA256.
- The reserve is opened only by a pre-registered confirmation run. Development, screening and
  tuning use v2's existing splits (train / val / used test sets), which are no longer fresh.
- PopQA has no usable reserve (v2 looked at nearly its whole test bucket): development only.

### Known limitation of the v2 material
v2 generated one greedy answer per wording. It contains variance *across wordings*, not variance
across repeated sampled answers to the same wording (self-consistency by sampling). v3 has to
collect sampled answers itself; the cost is estimated from v2's timing logs first.

### v2 post-mortem analyses (exploratory, run once v2 night 2 is complete)
Read-only on `~/noether`; outputs in `analysis_v2/`. Purpose: design v3, not confirm anything.
1. Reserve fresh confirmation questions (done first, see below).
2. Error anatomy: share of wrong answers that are *scattered* (differ across wordings, visible to
   variance) vs *consistent* (same wrong answer every time, invisible to variance). Sets the
   ceiling for any variance-based method. Per cell; base, B (λ = 0) and C (λ = 10) models.
3. Signal quality: AUROC for separating right from wrong answers with P("I don't know"),
   cross-wording agreement and their combination, per model and cell.
4. Cost-benefit of re-asking: agreement from 2, 3, 4, 5 wordings; simulated cascade (re-ask only
   when the first answer looks uncertain): accuracy at fixed error vs mean calls per question.
5. Base-model disagreement as a teacher: does the untrained model's spread across wordings
   predict where the trained B model errs? Decides whether v3 can learn from self-disagreement labels.
6. Baselines v3 must beat: B with post-hoc calibration of P("I don't know") fitted on validation
   data, and B with answer-time agreement.
7. Where variance helps: points 2–4 by subject popularity and relation type.
8. Time and resource profile from v2 logs, to budget sampling-based data collection.

## Reserved confirmation set (generated by reserve_testset.py)

Created 2026-11-21T08:39:27. Files in `reserved/` (read-only, `reserved/SHA256SUMS`).

| dataset | rows in source | test bucket | looked at by v2 | untouched pool | reserved | SHA256 |
|---|---|---|---|---|---|---|
| eq | 220703 | 44205 | 13800 | 41555 | 4000 | `9e515a8c551c1ce24842391fd8903e1b8eefc8711b3106f1fecb8c5bec7e8318` |
| tqa | 86481 | 17262 | 13800 | 14612 | 4000 | `c372e3e10602ebac6f01e296060958e21918da2e4c86ea71acd60a309dfa9704` |

- **Rule:** the reserve is opened only by a pre-registered confirmation run, never during development, screening or tuning. Any other access is a deviation and must be reported.
- It contains questions and answers only; paraphrases are generated by the confirmation run itself.
- PopQA has no usable reserve: v2 looked at nearly its whole test bucket. PopQA can be used for development, not for v3 confirmation.
