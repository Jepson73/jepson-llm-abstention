"""EXPLORATORY add-ons to v3 Study 3. Not part of the pre-registered decision; run after STUDY 3 DONE.
Reads only finished results; changes nothing in the frozen study.

A  per size x seed: S4 - S1 and S3 - S1 with 95 % CIs (question bootstrap, conditional on that run's
   adapter and fitted probe), plus the probe's test R^2 against measured agreement.
B  subject overlap: EntityQuestions reuses subjects across relations, so a test question's subject can
   also occur in the probe's training/validation questions. Counts them and repeats the pooled
   S4 - S1 on test questions whose subject the probe never saw.
C  IDK in the target: agreement also counts wordings that all abstain ("agreeing not to know"), which is
   a different kind of invariance from agreeing on an answer. For test questions where the majority of
   wordings abstain but the original wording answers: how often, how often that answer is right, its
   precision vs all other answered questions, and how much these questions move S4 - S1 (diagnostic:
   S4 recomputed with these questions forced to abstain; uses the multi-pass majority, so it is NOT a
   one-pass method and not a candidate replacement for S4).

  cd ~/noetherv3 && python analysis_v3/study3_extra.py | tee logs/study3/STUDY3_EXTRA.md
"""
import json, os, random, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "study3"))
from agreement_analysis import load            # noqa: E402  (v2, unchanged)
from analyze_study3 import per_question, band  # noqa: E402  (frozen Study 3 code, unchanged)

SIZES = [("q06", "Qwen3-0.6B"), ("q17", "Qwen3-1.7B"), ("q4h", "Qwen3-4B"), ("q8", "Qwen3-8B")]
SEEDS, NB = ["0", "1"], 1000
subj = lambda p: {json.loads(l)["id"]: json.loads(l)["subject"] for l in open(p) if l.strip()}
pp = lambda x: f"{x * 100:+.2f}"

def boot(fn, qids, rng):
    v = sorted(fn([qids[rng.randrange(len(qids))] for _ in qids]) for _ in range(NB))
    return v[int(.025 * NB)], v[int(.975 * NB) - 1]

runs = {(t, s): per_question(f"results/s3_{t}_B_s{s}_test", f"probes/s3_{t}_B_s{s}.json") for t, _ in SIZES for s in SEEDS}
qids = sorted(set.intersection(*[set(d) for d in runs.values()]))
rng = random.Random(0)
out = ["# Study 3: exploratory add-ons (not pre-registered)", "",
       "Intervals are over test questions, conditional on each trained adapter and fitted probe; they do not "
       "include variation from training seeds, probe-layer choice or the probe's training sample.", "",
       "## A. Per size and seed", "", "| size | seed | S4 - S1 [95% CI] | S3 - S1 [95% CI] | probe test R2 |", "|---|---|---|---|---|"]
for t, lab in SIZES:
    for s in SEEDS:
        d = runs[(t, s)]
        f41 = lambda q: band(d, q, "S4") - band(d, q, "S1")
        f31 = lambda q: band(d, q, "S3") - band(d, q, "S1")
        a, b = boot(f41, qids, rng); c, e = boot(f31, qids, rng)
        agree = {k: min(v["S2"]["conf"], 1.0) for k, v in load(f"results/s3_{t}_B_s{s}_test").items()}
        pred = json.load(open(f"probes/s3_{t}_B_s{s}.json"))["pred_test"]
        y = np.array([agree[q] for q in qids]); p = np.array([pred[q] for q in qids])
        r2 = 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        out.append(f"| {lab} | {s} | {pp(f41(qids))} [{pp(a)}, {pp(b)}] | {pp(f31(qids))} [{pp(c)}, {pp(e)}] | {r2:.2f} |")

test_s = subj("reserved2/eq_test3.jsonl")
seen = set(subj("reserved2/eq_probe_train.jsonl").values()) | set(subj("reserved2/eq_probe_val.jsonl").values())
fresh = [q for q in qids if test_s.get(q) not in seen]
pooled = lambda q: sum(band(runs[k], q, "S4") - band(runs[k], q, "S1") for k in runs) / len(runs)
a, b = boot(pooled, fresh, rng)
out += ["", "## B. Subject overlap with the probe's training data", "",
        f"- Test questions whose subject also occurs in probe train/val: {len(qids) - len(fresh)} of {len(qids)}",
        f"- Pooled S4 - S1 on all test questions: {pp(pooled(qids))}",
        f"- Pooled S4 - S1 on test questions with unseen subjects only: {pp(pooled(fresh))} [{pp(a)}, {pp(b)}]",
        "- Same question bootstrap as the primary analysis; the conclusion applies to this selected subset only.",
        "", "## C. Majority abstains, original wording answers", "",
        "| size | seed | such questions | original answer correct | precision: these vs other answered | S4 - S1 | S4 - S1 with these abstaining |",
        "|---|---|---|---|---|---|---|"]
for t, lab in SIZES:
    for s in SEEDS:
        d = runs[(t, s)]
        risky = [q for q in qids if d[q]["S3"]["forced_abstain"] and not d[q]["S1"]["forced_abstain"]]
        ok = sum(d[q]["S1"]["correct"] for q in risky)
        rs = set(risky)
        other = [q for q in qids if q not in rs and not d[q]["S1"]["forced_abstain"]]
        prec_o = sum(d[q]["S1"]["correct"] for q in other) / max(len(other), 1)
        dv = {q: (dict(v, S4={"conf": 0.0, "correct": False, "forced_abstain": True}) if q in rs else v) for q, v in d.items()}
        s41 = band(d, qids, "S4") - band(d, qids, "S1")
        s41v = band(dv, qids, "S4") - band(dv, qids, "S1")
        out.append(f"| {lab} | {s} | {len(risky)} | {ok} | {100 * ok / max(len(risky), 1):.0f} % vs {100 * prec_o:.0f} % | "
                   f"{pp(s41)} | {pp(s41v)} |")
out += ["", "Diagnostic analyses only: they help interpret the pre-registered result and are not alternative endpoints."]
print("\n".join(out))
