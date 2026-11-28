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

### Study 5 — does the agreement gain replicate on a second dataset? (`PREREG_study5.md`)

Studies 1–4 rest almost entirely on EntityQuestions: short template questions about one entity and one
relation. Study 5 repeats the test on TriviaQA, whose questions are written by trivia enthusiasts, vary in form
and length, and cover open topics. The six Study 4 models (Gemma 4 E2B, E4B, 12B; OLMo 3 7B; Qwen3-4B, 8B) were
trained again on v2's TriviaQA training questions with the unchanged Study 4 recipe (B, λ = 0, 4-bit, seeds 0–1,
`study4/s4_launch.py`), and tested on the unused TriviaQA reserve questions 2,001–4,000 (Study 1 used 1–2,000).
Probe data came from a second TriviaQA reserve (`study5/reserve_tqa2.py`; pool[:4000] verified against the first
reserve). 1,981 test questions kept after the meaning check (99 %). Pre-flight: all six models passed the
end-of-turn check on TriviaQA development questions.

| Model | Family | S1 | S3 | S3 − S1 [95 % CI] | S4 − S1 [95 % CI] |
|---|---|---|---|---|---|
| Gemma 4 E2B | Gemma | 17.58 | 19.69 | +2.10 [+0.50, +3.74] | +0.76 [−0.22, +1.78] |
| Gemma 4 E4B | Gemma | 22.77 | 23.73 | +0.96 [−0.64, +2.93] | +0.72 [−0.22, +1.77] |
| Gemma 4 12B | Gemma | 30.14 | 32.12 | +1.99 [−0.08, +4.07] | +0.69 [−0.93, +1.95] |
| OLMo 3 7B | OLMo | 15.03 | 17.21 | +2.18 [+0.99, +3.50] | −0.26 [−0.85, +0.69] |
| Qwen3-4B | Qwen | 17.27 | 19.06 | +1.78 [+0.21, +3.32] | −0.27 [−1.22, +0.59] |
| Qwen3-8B | Qwen | 24.46 | 25.16 | +0.70 [−1.15, +2.47] | +0.08 [−0.96, +1.39] |

- **Primary (S3 − S1 over all six models): +1.62 [+0.75, +2.46]; no model significantly below 0.
  Pre-registered decision: AGREEMENT REPLICATES ON TRIVIAQA.** Larger than on EntityQuestions (Study 4: +1.07),
  and it confirms Study 1's only interval that touched zero (Qwen3-1.7B × TriviaQA, +1.14 [−0.03, +2.51]).
- Secondary: Gemma +1.68 [+0.45, +2.95], OLMo +2.18 [+0.99, +3.50], Qwen +1.24 [−0.14, +2.42]. Every point
  estimate is positive; three per-model intervals touch zero (TriviaQA is noisier per question).
- **One-pass probe (secondary): not shown on TriviaQA.** S4 − S1 = +0.28 [−0.19, +0.79]; share of the
  multi-pass gain recovered 18 % [−16 %, 54 %] (EntityQuestions: 34–35 %). The Gemma models point the same way
  (+0.7 each), OLMo and Qwen are at zero. Validation R² 0.21–0.36, as on EntityQuestions: the probe predicts
  agreement about as well, but the prediction adds less where single-pass confidence is already stronger
  (accuracy at 2–5 % error 15–30 % here versus 6–11 %; an untested explanation). The probe alone is clearly
  harmful, −4.36 [−5.34, −3.28].
- Qwen3-8B is again the weakest model (+0.70), as for the probe in Studies 3–4 (exploratory, not tested).
- Abstention training (descriptive, greedy): wrong answers fall 70–86 %, but on TriviaQA it costs 6–12 points
  of correct answers (for example Gemma 4 12B 50.7 % → 39.0 %) against 1–2 on EntityQuestions, with 53–74 %
  "I don't know". The models learn to abstain on some questions they know; the same pattern as v2 on TriviaQA.
- Training took about four times as long as on EntityQuestions (1,000 steps per run against 256): with
  `--max_idk_frac 0.5`, the more answers a model knows, the more training data survives.
- Deviations: Gemma 4 E4B ran out of memory in training and in test evaluation. Resumed with the
  pre-registered `TRAIN_GPB1=1` (same effective batch) for Gemma 4 E4B, Qwen3-4B and Gemma 4 E2B, and
  `EVAL_BS=8` for all remaining evaluations; crash logs kept. Models with and without the overrides show the
  same mean S3 − S1 (+1.61 vs +1.62), and S1 and S3 always come from the same adapter and evaluation run.

Uncertainty: intervals come from bootstrapping test questions and are conditional on the trained adapters and
fitted probes. They do not capture variation from training seeds or probe selection.

Limitations: English only, short answers, non-thinking mode; all models 4-bit with unquantised embeddings;
the two datasets are not compared by a test.

Frozen: `frozen/study5_code_*` (code + pre-registration), `frozen/study5_final_20261125_1658.tar.gz`
(sha256 `1e9542a42abe70fdee78e273063f6160e5f824a5a4be43d7e3ba69f215739968`; results, adapters, probes, TriviaQA reserve 2, test data; hidden states excluded,
their checksums in `logs/study5/feats_SHA256SUMS.txt`); copies in `<backup folder>` and
`<backup folder>` on Proxmox.

### Exploratory notes after Study 5 (not pre-registered)

**Grouping answers by meaning (NLI) instead of by text** (`analysis_v3/nli_agreement.py`, logs in `logs/nli/`).
Answers were merged when `microsoft/deberta-large-mnli` judged "<question> <answer A>" and
"<question> <answer B>" to entail each other in both directions; grading unchanged. It did not help:
S3n − S3 = −0.15 [−0.31, −0.04] on Study 4's EntityQuestions test set and −0.32 [−0.62, +0.01] on Study 5's
TriviaQA test set (merges in 6 % and 9 % of questions). The examples show why: besides good merges (USA / United
States, Motown / Motown Records) the judge merged "echo answers" that only repeat the question's subject
("The Patriot" / "The Patriot Ledger") and a few different answers, raising confidence on wrong answers. With
the question as context the judge compares the questions more than the answers. Text grouping stays. A fair
retest would need a different input design (answers on their own) decided in advance.

**Does the majority answer raise correct answers?** Without abstention, comparing the first wording's forced
answer with the majority answer: on EntityQuestions fixes and breaks cancel out (net −0.4 to +0.8 points per
model); on TriviaQA the majority fixes slightly more than it breaks for five of six models (+0.5 to +1.1
points). Agreement works mainly as a filter that decides when to trust an answer, not as a corrector; voting
only adds correct answers where the model already half-knows.

**Echo answers** (the model repeats part of the question instead of answering) look like hidden abstentions.
Treating them as "I don't know" is an untested idea for later.

### Exploratory pilot: does agreement still help when the model thinks? (not pre-registered)

`pilot_thinking/` asks base Qwen3 models (no adapter; the adapters were trained without thinking) each
development question in every wording twice, with thinking off (as in Studies 1–5) and on, and compares S1
(own confidence) and S3 (agreement) at 2–5 % error. Development data only (v2 validation questions), 50–200
questions per run, no confidence intervals. Logs in `logs/pilot_thinking/`.

Pilot v1 (thinking budget 1,024 tokens), original wording:

| Run | Right, off → on | Wrong, off → on | "I don't know", off → on | S1 on | S3 off → on | Out of budget |
|---|---|---|---|---|---|---|
| Step 2, Qwen3-1.7B, EntityQuestions | 12.5 → 12.0 % | 47.5 → 79.5 % | 40.0 → 8.5 % | 0.5 | 3.0 → 4.5 | 0.4 % |
| Step 2, Qwen3-4B, EntityQuestions | 10.0 → 15.0 % | 33.5 → 55.5 % | 56.5 → 29.5 % | 0.0 | 6.0 → 5.2 | 4.4 % |
| Step 2b, Qwen3-1.7B, TriviaQA | 30.5 → 37.0 % | 48.0 → 60.0 % | 21.5 → 3.0 % | 0.0 | 7.0 → 14.0 | 8.0 % |
| Step 2b, Qwen3-4B, TriviaQA | 35.0 → 44.5 % | 43.0 → 48.5 % | 22.0 → 7.0 % | 0.0 | 10.7 → 2.5 | 20.5 % |

Consistent across runs: thinking adds correct answers in three of four runs (most on TriviaQA, whose questions
often combine several clues), always adds wrong answers, mostly by turning "I don't know" into a guess, and
always destroys the model's own confidence as a signal (S1 ≈ 0 with thinking). Long reasoning chains are also
numerically fragile: the same greedy question gave "I don't know" in one run and a different answer in another,
depending only on which questions shared its batch. Not consistent: agreement under thinking (+14 for 1.7B on
TriviaQA, but 2.5 for 4B).

**Why v1 was corrected (pilot v2).** In v1 every chain that ran out of budget was recorded with an empty answer,
and empty answers shared one group, so unfinished wordings "agreed" with each other. A question where three of
five wordings ran out looked like strong agreement on a wrong answer, pushing S3 down. The more chains ran out,
the larger the distortion, which matches the 4B TriviaQA run (20.5 % out of budget) collapsing most. This was a
measurement error in the pilot's design, not a property of the models. v2 fixes it with a rule decided before
seeing new results: an unfinished chain or an empty answer is no answer, gets its own group and never agrees
with anything (it is still scored as wrong); in ties a real answer wins over no answer. The thinking budget is
raised from 1,024 to 2,048 tokens so fewer chains are cut off. Step 2c reruns step 2b's TriviaQA runs with v2;
the v1 results above are kept unchanged.

Step 2c (pilot v2, budget 2,048), TriviaQA, 200 development questions:

| Run | S3 with thinking (v1 → v2) | Best without thinking | S1 with thinking | Right with thinking | Out of budget (v1 → v2) | Minutes, off / on |
|---|---|---|---|---|---|---|
| Qwen3-1.7B | 14.0 → 16.5 | 7.0 (S3) | 1.2 | 39.0 % | 8.0 → 1.7 % | 0.7 / 47.9 |
| Qwen3-4B | 2.5 → 24.0 | 11.3 (S1) | 0.0 | 46.0 % | 20.5 → 10.9 % | 1.7 / 174.0 |

The 4B collapse in v1 was the measurement error described above; the thinking-off rows are identical in v1 and
v2, as they should be. With the fix, both models show the same pattern: thinking adds correct answers but
removes the model's own confidence signal, and agreement over wordings restores it. Thinking plus agreement
roughly doubles accuracy at 2-5 % error compared with the best signal without thinking (16.5 vs 7.0; 24.0 vs
11.3), at about 30-100 times the computation per question. Exploratory: development questions, no intervals,
greedy decoding of numerically fragile chains.

Step 3 (pilot v2, variance), Qwen3-1.7B, the same 200 TriviaQA development questions, thinking on with sampling
(T = 0.6) three times: S3 13.7 / 15.2 / 16.7 (greedy 16.5; thinking off 7.0), S1 4.2 / 1.5 / 1.2, right 40.0 /
37.5 / 35.5 %. The run-to-run spread (about 3 points for S3) is much smaller than the effect (7-10 points over
the best signal without thinking): single chains are fragile, the aggregate is stable. Candidate for a
pre-registered study on fresh TriviaQA questions.

**Pilot v3 and Gemma 4 (steps 4 and 4b).** Gemma 4 wraps its reasoning in `<|channel>thought ... <channel|>`
and, with thinking on, answers some questions directly without any reasoning block (22-39 % of wordings).
Pilot v2 counted those direct answers as cut off, which made Gemma's first step-4 results unusable. v3 decides
"cut" by the token budget instead (0-0.4 % of chains), counts direct answers as answers, scores P(IDK) with
only the needed logits (Gemma's 262k vocabulary ran out of memory before; identical numbers verified on a test
model), and saves every raw output. Step 4b, TriviaQA, 200 development questions:

| Model | Best without thinking | S3 with thinking | Wrong, off → on | "I don't know", off → on | Minutes, off / on |
|---|---|---|---|---|---|
| Gemma 4 E2B | 16.7 (S3) | 19.8 | 61.0 → 39.0 % | 2.0 → 27.5 % | 0.7 / 65.9 |
| Gemma 4 E4B | 21.5 (S3) | 29.0 | 50.5 → 25.0 % | 6.5 → 30.0 % | 1.4 / 99.6 |

Thinking plus agreement beats the best signal without thinking in all four piloted models, but the mechanism
differs by family: Qwen3 thinks itself overconfident ("I don't know" disappears, its own confidence stops
working, agreement does all the work), while Gemma 4 thinks itself cautious (wrong answers halve, "I don't know"
rises, its own confidence partly survives, agreement adds less). In its reasoning, Gemma explicitly refers to
the instruction to answer "I don't know" when unsure. Exploratory: development questions, no intervals.

### Study 6 — does agreement over wordings work better when the model thinks? (`PREREG_study6.md`)

Follows the exploratory thinking pilot above. Four base models (no adapter), both of which switch thinking on and
off inside the same model: Qwen3-1.7B (bf16), Qwen3-4B, Gemma 4 E2B and E4B (4-bit). Each answered every test
question in every wording twice, thinking off and on (greedy, budget 2,048 tokens, fixed thinking batch sizes),
with pilot v3's frozen rules (`study6/thinking_core.py`): the answer follows the reasoning block, answers without a
reasoning block count, a chain is cut only when it uses the whole budget, and no-answer never agrees. Test set:
1,000 fresh TriviaQA questions (`study6/reserve_tqa3.py`, pool[7500:8500], earlier reserves verified), 993 after
the meaning check. Chart: `analysis_v2/study6_thinking.jpg`.

| Model | S1 off | S3 off | S1 on | S3 on | S3 on − S3 off [95 % CI] |
|---|---|---|---|---|---|
| Qwen3-1.7B | 6.31 | 6.31 | 2.99 | 12.25 | +5.94 [+3.36, +8.69] |
| Qwen3-4B | 10.07 | 12.19 | 0.00 | 22.63 | +10.44 [+6.98, +14.60] |
| Gemma 4 E2B | 8.49 | 17.59 | 6.78 | 16.75 | −0.84 [−3.52, +2.58] |
| Gemma 4 E4B | 10.57 | 21.11 | 10.37 | 22.59 | +1.48 [−2.95, +6.95] |

- **Primary (S3 with thinking − S3 without, mean of four models): +4.25 [+2.49, +6.41]; no model significantly
  below 0. Pre-registered decision: THINKING STRENGTHENS AGREEMENT.**
- **The pooled result hides a family difference, and should not be quoted without it.** Qwen3 +8.19
  [+5.92, +10.88]; Gemma 4 +0.32 [−2.17, +3.66], not shown. Thinking strengthens agreement for Qwen3 and does
  nothing measurable for Gemma 4.
- Under thinking, agreement beats the model's own confidence by a wide margin in every model: S3 on − S1 on =
  +13.52 [+11.14, +15.97] (per model +9.3 to +22.6).
- Thinking damages the model's own confidence: S1 on − S1 off = −3.83 [−6.18, −2.52]. Qwen3-4B loses it
  completely (10.07 → 0.00), Qwen3-1.7B about half, Gemma 4 barely changes. The metric ranks answers by
  confidence and is unaffected by any monotone rescaling, so this is a loss of discrimination (confidence no
  longer separates right from wrong answers), not miscalibration.
- Mechanism (descriptive, original wording): Qwen3 thinks itself to more knowledge and less doubt (right answers
  +10 to +13 points, "I don't know" falls by more than half); Gemma 4 thinks itself cautious, not more
  knowledgeable (wrong answers fall from 50–61 % to 30–38 %, "I don't know" rises to about 25 %, right answers
  unchanged, and it answers 27–33 % of wordings without any reasoning block). For Gemma 4, agreement without
  thinking already reaches about the same level at a fraction of the cost.
- Cost: thinking took 60–100 times as long per mode (for example Qwen3-4B 9 vs 865 minutes for 993 questions × 5
  wordings). Qwen3-4B used up the 2,048-token budget on 10.2 % of chains (scored as wrong).
- The pilot overestimated Gemma 4's gains (+3.1 and +7.5 on 200 questions against −0.8 and +1.5 here) and was
  close for Qwen3 (+9.5 and +13.3 against +5.9 and +10.4): a reminder of why pilots are followed by
  pre-registered tests on fresh questions.
- Deviations: none.

Uncertainty: intervals come from bootstrapping test questions and are conditional on the models' greedy outputs;
they do not capture run-to-run variation of thinking chains (about 3 points in the pilot's sampled repeats).
Limitations: base models only (nothing about abstention-trained models in thinking mode); one dataset (TriviaQA,
English); small models; two families, so "family" here means two models each.

Frozen: `frozen/study6_code_*` (code + pre-registration), `frozen/study6_final_20261127_1023.tar.gz`
(sha256 `71b63c4bba1e8560cdf7050d3b8d10b39a9d48fad8966018222ac5c80d85b69e`; results, raw outputs, reserve, test data, and the pilot code and logs); copies in
`<backup folder>` and `<backup folder>` on Proxmox.

### v3 so far (updated)

| Study | Question | Answer |
|---|---|---|
| 1 | Is paraphrase agreement a better abstention signal than single-pass confidence? | Yes: +1.1 points at 2–5 % error, three model × dataset cells |
| 2 | Does that hold as models grow? | Yes up to 8B (+1.2); no size trend shown |
| 3 | Can one pass predict the agreement? | Partly: ~35 % of the gain in one pass, mainly at 0.6B–4B, not at 8B |
| 4 | Does it hold in other model families? | Yes: +1.1 in Gemma 4 and OLMo 3; one pass again recovers ~34 % |
| 5 | Does it hold on a second dataset? | Yes: +1.6 on TriviaQA in all six models; the one-pass probe is not shown there |
| 6 | Does thinking make agreement better? | Yes on average (+4.3), but only for Qwen3 (+8.2); not for Gemma 4 (+0.3) |

With thinking on, a model's own confidence cannot be trusted (Qwen3) and agreement over wordings becomes the
signal that matters; whether thinking is worth its 60–100 times higher cost depends on the model family.

### Exploratory notes after Study 6 (not pre-registered)

**Keeping the gain at lower cost** (`analysis_v3/cost_analysis.py`, `logs/cost/`, saved outputs only, point
estimates). Agreement recomputed on the first k wordings of Studies 4 and 5 (the five-wording rows reproduce the
pre-registered S3 exactly): three wordings keep about 80 % of the gain over S1 (EntityQuestions 80 %, TriviaQA
78 %) at 3 calls instead of 5; two wordings keep 54–67 %. Early stopping ("stop after 2 if both agree, otherwise
ask all five") is worse than a fixed three (55–71 % at 3.2 calls): two agreeing answers give maximal agreement
whether or not the model knows. A cascade in Study 6 (agreement with thinking only on the least confident share of
questions) did not work: for Qwen3-4B, 70 % routed gave 15.8 against 22.6 with thinking on everything; the
confidences of the two modes cannot be mixed in one ranking without calibration.

**Pilot 7: can stricter training labels give one answer the strength of five wordings?** (`pilot_s7/`,
`logs/pilot7/`; Qwen3-1.7B, seed 0, v2 EntityQuestions development data.) v2's knowledge labels train a question as
"known" if the base model is right on at least 60 % of its wordings. Raising that to 80 % (k80) or 100 % (k100)
made the single answer worse, not better: S1 5.92 (standard) → 4.50 and 4.15, both significantly below the
standard model (−1.42 [−2.12, −0.63], −1.77 [−2.40, −0.88]). A size-matched control (standard labels cut to
k100's 386 + 386 rows) scored 5.68, no different from the full standard model (−0.23 [−0.97, +0.57]), so the drop
comes from the labels, not from less data. The stricter models gave fewer wrong answers but lost as many right
ones: they learned to doubt more, not to doubt better. A question answered right on 3–4 of 5 wordings is partly
known, and a binary label throws that gradation away. Untested follow-up: soft labels (train the model's
confidence towards the share of wordings it gets right).

**Where v3 stands for models without thinking.** Abstention training cut wrong answers by 35–91 % in every model
and dataset tested (four families, three datasets), at the cost of more "I don't know" and, on questions the
models often know (TriviaQA), 6–12 points of correct answers. Agreement over wordings then adds about 1.1–1.6
points of accuracy at 2–5 % error in every family and dataset tested; three wordings keep most of that. Neither
the one-pass probe (dataset-dependent) nor stricter labels (pilot 7) has yet moved the agreement gain into a single
answer. Forward work is paused here.

### Exploratory after Study 6: trained model without thinking vs base model with thinking (not pre-registered)

`analysis_v3/trained_vs_thinking.py`, output `logs/compare6/trained_vs_thinking.md`, new results in
`results/s6x_<tag>_B_s<seed>/` (Study 6's own results only read). The Study 5 abstention adapters (TriviaQA,
seeds 0 and 1, mean) were run with thinking off on exactly Study 6's 993 questions and Phi-3.5 wordings and scored
with Study 6's frozen `study6/thinking_core.py`. Paired bootstrap over questions, 2,000 draws. Accuracy at 2–5 % error.

| Model | Base, 1 call | Base, 5 wordings | Trained, 1 call | Trained, 5 wordings | Base + thinking, 1 call | Base + thinking, 5 wordings | Minutes base / trained / thinking |
|---|---|---|---|---|---|---|---|
| Qwen3-4B | 10.07 | 12.19 | 13.58 | 15.01 | 0.00 | 22.63 | 9 / 9 / 865 |
| Gemma 4 E2B | 8.49 | 17.59 | 16.36 | 20.16 | 6.78 | 16.75 | 3 / 5 / 292 |
| Gemma 4 E4B | 10.57 | 21.11 | 22.61 | 25.61 | 10.37 | 22.59 | 6 / 9 / 469 |

| Difference (positive = trained without thinking better) | Qwen3-4B | Gemma 4 E2B | Gemma 4 E4B |
|---|---|---|---|
| Trained 1 call − base 1 call (what training adds) | +3.51 [+0.03, +8.16] | +7.87 [+1.80, +9.75] | +12.03 [+6.53, +16.58] |
| Trained 5 − base 5 | +2.82 [−0.12, +6.19] | +2.57 [+0.20, +5.47] | +4.50 [+0.52, +8.95] |
| Trained 1 call − thinking 5 | −9.05 [−13.58, −4.97] | −0.39 [−4.67, +3.88] | +0.02 [−6.33, +6.09] |
| Trained 5 − thinking 5 | −7.62 [−11.73, −3.71] | +3.41 [−0.20, +7.10] | +3.02 [−2.77, +8.24] |
| Trained 1 call − thinking 1 call | +13.58 [+10.76, +17.14] | +9.58 [+4.67, +12.82] | +12.24 [+7.40, +17.25] |

- **Gemma 4:** one trained answer without thinking matches five thinking answers, at roughly 1–2 minutes against
  292–469 for the whole set (a few hundred times less compute). Five trained wordings are about 3 points better,
  intervals including 0.
- **Qwen3-4B:** thinking with five wordings still wins clearly.
- **Single answer against single answer:** trained beats thinking by 10–14 points in all three models; thinking
  destroys the ranking value of the model's own confidence.
- Caveats: not pre-registered; the adapters were trained on TriviaQA questions from a different reserve than these
  test questions, but the same dataset; training itself costs a few hours once per model. Gemma 4 E4B seed 1 was
  run in a second process after running out of GPU memory when loaded after the other five (no change to settings).
