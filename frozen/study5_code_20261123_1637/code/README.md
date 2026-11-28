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

---

## Results: Study 1 and Study 2 (2026-11-21)

Both studies are confirmatory: pre-registered, code frozen before any result existed, tested on reserved
questions no one had looked at. Accuracy at 2–5 % hallucination rate, percentage points, 95 % percentile
bootstrap over questions unless stated otherwise. Signals (v2's `agreement_analysis.py`, unchanged):
S1 = single wording, S2 = agreement over wordings, S3 = agreement × confidence.

### Study 1 — agreement vs single-pass confidence (`PREREG_study1.md`)

v2's frozen abstention adapters (B, λ = 0), EntityQuestions and TriviaQA reserve questions 1–2,000 with
independent Phi paraphrases.

| Cell | Questions | S1 | S3 | S3 − S1 [95 % CI] |
|---|---|---|---|---|
| Qwen3-1.7B × EntityQuestions | 1,882 | 5.93 | 7.13 | +1.20 [+0.52, +1.93] |
| Qwen3-1.7B × TriviaQA | 1,987 | 9.62 | 10.76 | +1.14 [−0.03, +2.51] |
| EuroLLM-1.7B × EntityQuestions | 1,882 | 8.44 | 9.45 | +1.01 [+0.14, +1.52] |

- **Primary (pooled S3 − S1): +1.12 [+0.52, +1.60]. Pre-registered decision: AGREEMENT HELPS.**
- Secondary, pooled S2 − S1 (agreement alone): +0.92 [+0.34, +1.51].
- The estimate matches v2's exploratory hint (≈ +1.1) almost exactly.
- At the same error rate this is 12–20 % more correct answers. It does not recover what abstention
  training costs on TriviaQA (≈ 10 points greedy).
- Deviations: none.
- Frozen: `frozen/study1_code_*` (code + pre-registration), `frozen/study1_final_*.tar.gz` (results).

### Study 2 — does the gain hold as models get larger? (`PREREG_study2.md`)

Qwen3 0.6B / 1.7B / 4B / 8B (8B in 4-bit), same recipe, EntityQuestions reserve questions 2,001–4,000
(1,875 kept after the meaning check), same questions for every size.

| Size | S1 | S3 | S3 − S1 [95 % CI] | Greedy wrong: base → B | Greedy correct: base → B |
|---|---|---|---|---|---|
| Qwen3-0.6B | 2.65 | 3.56 | +0.91 [+0.38, +1.34] | 9.2 → 6.0 % | 2.2 → 4.3 % |
| Qwen3-1.7B | 6.52 | 7.44 | +0.92 [+0.36, +1.62] | 31.7 → 8.3 % | 9.2 → 9.4 % |
| Qwen3-4B | 7.29 | 7.96 | +0.67 [−0.07, +1.32] | 16.3 → 6.7 % | 9.8 → 10.1 % |
| Qwen3-8B | 8.16 | 9.36 | +1.20 [+0.36, +1.90] | 20.3 → 7.7 % | 12.4 → 12.1 % |

- **P1, trend:** slope +0.14 [−0.74, +0.99] points per tenfold increase in size (97.5 % CI) →
  **NO TREND SHOWN.**
- **P2, largest model:** S3 − S1 at Qwen3-8B = +1.20 [+0.23, +2.03] (97.5 % CI) → **HELPS AT Qwen3-8B.**
- The gain is about one point at every size. The pre-registered expectation (shrinking, from v2's single
  Qwen3-4B-Instruct-2507 × PopQA observation) was not supported; that observation came from a different
  model variant and dataset.
- Descriptive: after abstention training every size lands at 6–8 % wrong answers (greedy), while correct
  answers grow with size. On EntityQuestions abstention training cost no correct answers at any size.
- Limitations: four sizes give a wide slope interval (a moderate trend cannot be ruled out); 8B is
  4-bit, so size and quantisation are confounded at the top; one family, one dataset; the 0.6B base model
  abstains 89 % of the time, so its percentages are fragile.
- Deviation: Qwen3-8B training ran out of memory with the defaults and was rerun with `TRAIN_SPLIT=1`
  (same effective batch), as allowed by the pre-registration.
- Frozen: `frozen/study2_code_20261121_1428`, `frozen/study2_final_20261121_1948.tar.gz`
  (sha256 `4068147fbf0c4c33836c6c116a23f1049348a9898c924291311ab421246c8d66`); copies in
  `<backup folder>` and `<backup folder>` on Proxmox.

### What the two studies establish together

Asking the same question in several independent wordings and abstaining when the answers disagree is a
better abstention signal than the model's single-pass confidence: about one point of accuracy at 2–5 %
error, on fresh questions, in three model × dataset cells and at every Qwen3 size from 0.6B to 8B. Its
price is 3–5 model calls per question. Study 3 asks whether that can be had in one pass.

**Scope note:** all v3 results are for Qwen3/EuroLLM in non-thinking mode (`enable_thinking=False`, as in v2). Whether the agreement signal survives when models reason before answering is untested (candidate Study 4).

### Study 3 — predictability of paraphrase agreement from single-pass hidden representations (`PREREG_study3.md`)

The Study 2 abstention adapters (Qwen3 0.6B / 1.7B / 4B / 8B, seeds 0–1), a second EntityQuestions reserve
drawn with the same procedure (`study3/reserve_more.py`: pool[:4000] verified identical to the first reserve,
then 3,000 probe-training, 500 probe-validation and 2,000 test questions; 2,825 / 479 / 1,875 kept after the
meaning check). A ridge probe on the residual stream at the last prompt token (one pass, before any answer
is generated) predicts paraphrase agreement; layer and α chosen on the validation questions only.
S4 = original wording's answer, confidence = predicted agreement × (1 − P(IDK)).

| Size | Probe layer / α / val R² (seed 0; seed 1) | S1 | S4 (1 pass) | S3 (3–5 passes) | S4 − S1 [95 % CI] | S3 − S1 [95 % CI] |
|---|---|---|---|---|---|---|
| Qwen3-0.6B | L24 / 10³ / 0.41; L20 / 10² / 0.34 | 2.77 | 3.36 | 3.64 | +0.59 [+0.20, +0.98] | +0.86 [+0.40, +1.41] |
| Qwen3-1.7B | L20 / 10³ / 0.24; L20 / 10³ / 0.23 | 6.08 | 6.76 | 7.66 | +0.68 [+0.21, +1.18] | +1.58 [+0.87, +2.42] |
| Qwen3-4B | L33 / 10⁴ / 0.25; L26 / 10⁴ / 0.22 | 6.85 | 7.46 | 8.28 | +0.60 [−0.07, +1.10] | +1.43 [+0.65, +2.22] |
| Qwen3-8B | L34 / 10⁴ / 0.25; L36 / 10⁴ / 0.23 | 8.64 | 8.49 | 9.72 | −0.15 [−0.63, +0.36] | +1.08 [+0.41, +1.82] |

- **Primary (pooled S4 − S1): +0.43 [+0.13, +0.70]; no size significantly below 0.
  Pre-registered decision: ONE PASS HELPS.**
- Secondary: one pass recovers 35 % [11 %, 56 %] of the multi-pass gain; what one pass still misses
  (pooled S3 − S4) is +0.81 [+0.44, +1.27]. The probe alone (S4p, without P(IDK)) is worse than single-pass
  confidence, −0.65 [−1.26, −0.08]: it complements the model's own confidence, it does not replace it.
- Third replication of multi-pass agreement on new questions: pooled S3 − S1 = +1.24 [+0.84, +1.70].
- Probe quality: test R² 0.24–0.38 against measured agreement; chosen layers are mid-to-late (20–36).
- Deviations: none.

Exploratory diagnostics (`analysis_v3/study3_extra.py`, `logs/study3/STUDY3_EXTRA.md`; not alternative endpoints):

- **Per seed:** the one-pass gain is positive in all six 0.6B–4B runs (+0.43 to +0.92) and absent at 8B
  (−0.46 and +0.16). Multi-pass agreement is positive in all eight runs.
- **Subject overlap:** only 24 of 1,875 test questions share a subject with the probe's training or
  validation questions; on test questions with unseen subjects the pooled gain is +0.46 [+0.17, +0.76].
  Entity familiarity does not explain the result.
- **Agreeing not to know:** questions where most wordings abstain but the original answers are rare (0–21
  per run), never answered correctly, and do not change S4 − S1 when forced to abstain; their confidence is
  already too low to matter at 2–5 % error.

Interpretation: paraphrase agreement is partly predictable from a single pass's hidden representation.
A linear probe at the last prompt token recovers about a third of the multi-pass gain, mainly at 0.6B–4B.
At 8B multi-pass agreement still helps but the probe adds nothing beyond the model's own confidence, which
is consistent with larger models already encoding that information in P(IDK) (exploratory, not tested).
This does not show that the model represents an abstract invariance principle: the probe may exploit
correlates of agreement in the residual stream. A null at 8B shows only that the information could not be
used with ridge regression at this feature position, not that it is absent.

Uncertainty: confidence intervals are obtained by bootstrapping test questions and are conditional on the
trained adapters, selected probe layers, regularisation strengths, and fitted probes. They do not capture
variability due to training seeds, probe-training samples, or probe-selection procedures. Two seeds give a
view of reproducibility (above) but do not turn the intervals into intervals over training variation.

Limitations: one model family and one dataset; Qwen3-8B in 4-bit; non-thinking mode; one feature position
and one probe family.

Frozen: `frozen/study3_code_20261121_2020` (code + pre-registration), `frozen/study3_final_20261122_0617.tar.gz` (sha256 `31bb9a247227249bee43ace522a0cf9df8355e8fe9673d5f448c930d5594df9f`; results,
probes, reserve 2; hidden states excluded, their checksums in `logs/study3/feats_SHA256SUMS.txt`).

### Study 4 — does the agreement gain hold in other model families? (`PREREG_study4.md`)

Studies 1–3 rest almost entirely on Qwen3. Study 4 repeats the test in two families built by other teams,
on other data, with other tokenisers: Gemma 4 E2B, E4B and 12B (Google) and OLMo 3 7B Instruct (Ai2), with
Qwen3-4B and 8B retrained as reference. All six models are 4-bit with an identical recipe: B (λ = 0), seeds
0–1, and two changes applied to every model through `study4/s4_launch.py` (v2 code untouched): no fp32 cast
of frozen weights (Gemma's per-layer embedding table did not fit either card as fp32) and LoRA on the
language model only (Gemma loads vision and audio towers). Environment `.venv4` (transformers 5.24.0;
identical Qwen outputs to `.venv` on all 198 test prompts). A third EntityQuestions reserve
(`study4/reserve_third.py`; pool[0:9500] verified against the earlier reserves): 2,000 test questions and
3,000 + 500 probe questions that share no subject with the test questions; 1,856 / 2,816 / 465 kept after
the meaning check. A pre-flight check per model confirmed that the untrained model ends its answers with the
token training appends (16/16 for five models, 15/16 for Qwen3-4B).

| Model | Family | Role | S1 | S3 | S3 − S1 [95 % CI] | S4 − S1 [95 % CI] |
|---|---|---|---|---|---|---|
| Gemma 4 E2B | Gemma | new | 8.74 | 9.54 | +0.80 [+0.05, +1.72] | +0.23 [−0.31, +1.08] |
| Gemma 4 E4B | Gemma | new | 10.40 | 11.56 | +1.16 [+0.34, +1.80] | +0.44 [−0.07, +0.87] |
| Gemma 4 12B | Gemma | new | 10.28 | 11.35 | +1.07 [+0.26, +2.20] | +0.40 [−0.04, +1.20] |
| OLMo 3 7B | OLMo | new | 6.07 | 7.32 | +1.25 [+0.69, +2.16] | +0.38 [+0.05, +0.92] |
| Qwen3-4B | Qwen | reference | 7.04 | 8.59 | +1.55 [+0.92, +2.37] | +0.63 [+0.20, +1.31] |
| Qwen3-8B | Qwen | reference | 8.60 | 9.83 | +1.23 [+0.40, +1.99] | +0.17 [−0.24, +0.89] |

- **Primary (S3 − S1 over the four new-family models): +1.07 [+0.65, +1.62]; no new-family model
  significantly below 0. Pre-registered decision: AGREEMENT GENERALISES.**
- Secondary: Gemma +1.01 [+0.50, +1.61], OLMo +1.25 [+0.69, +2.16]; Qwen reference under the Study 4 recipe
  +1.39 [+0.83, +1.98] (fourth replication).
- One-pass probe (secondary, as Study 3): new families S4 − S1 = +0.36 [+0.13, +0.77], recovering
  34 % [13 %, 70 %] of the multi-pass gain (Study 3: 35 %). The probe alone is again worse than single-pass
  confidence, −1.03 [−1.57, −0.33]. Validation R² 0.21–0.30.
- Qwen3-8B's one-pass gain is again small (+0.17; Study 3: −0.15) while the larger Gemma 4 12B gets +0.40, so
  the 8B result does not look like a plain size limit (exploratory, intervals overlap).
- Abstention training (descriptive, greedy): wrong answers fall 80–87 % for Gemma at a cost of 1–2 points of
  correct answers, as for Qwen. OLMo 3's base model is already cautious (84 % "I don't know", 10 % wrong);
  training halves its wrong answers and raises correct answers from 6.3 % to 8.3 %.
- Deviations: none.

Uncertainty: intervals come from bootstrapping test questions and are conditional on the trained adapters and fitted probes. They do not capture variation from training seeds or probe selection; two seeds per model show reproducibility but do not turn the intervals into intervals over training variation.

Limitations: family and size are confounded (three Gemma sizes, one OLMo size); all models 4-bit, with
unquantised embeddings; one dataset (EntityQuestions, English); non-thinking mode. Not tested because they do
not fit 2 × 12 GB: Gemma 4 26B-A4B and 31B, OLMo 3 32B, Qwen3-32B (postponed until a larger GPU).

Frozen: `frozen/study4_code_*` (code + pre-registration), `frozen/study4_final_20261123_1619.tar.gz`
(sha256 `712325e48aa01e6fd43dd83a44bae468a210f36a2ab76a0e1bbab939d5e6e149`; results, adapters, probes, reserve 3, compatibility tests; hidden states
excluded, their checksums in `logs/study4/feats_SHA256SUMS.txt`); copies in `<backup folder>`
and `<backup folder>` on Proxmox.

### v3 so far

| Study | Question | Answer |
|---|---|---|
| 1 | Is paraphrase agreement a better abstention signal than single-pass confidence? | Yes: +1.1 points at 2–5 % error, three model × dataset cells |
| 2 | Does that hold as models grow? | Yes up to 8B (+1.2); no size trend shown |
| 3 | Can one pass predict the agreement? | Partly: ~35 % of the gain in one pass, mainly at 0.6B–4B, not at 8B |
| 4 | Does it hold in other model families? | Yes: +1.1 in Gemma 4 and OLMo 3; one pass again recovers ~34 % |

Progression: observe paraphrase invariance (v2) → show its value as a signal (Studies 1–2) → compress that
information into a single inference pass (Study 3) → show that both are not a Qwen quirk (Study 4).
