"""EXPLORATORY: paraphrase agreement as an abstention signal at answer time (no training).

For every test question the model has answered all its wordings (curve_eval's forced answers,
with P("I don't know.") per wording). Three question-level policies are compared:

  S1  single wording   answer = original wording's answer,  confidence = 1 - P(IDK) of that wording
  S2  agreement        answer = majority answer over wordings, confidence = share of wordings giving it
                       (ties broken by mean 1 - P(IDK))
  S3  combined         answer = majority answer,             confidence = agreement x mean(1 - P(IDK))

Each policy gives a question-level risk-coverage curve; the summary is accuracy at 2-5 % error
(acc_band_2_5) and area 0-10 %, as elsewhere. Reported per run, as within-model differences
(S2 - S1, S3 - S1) and as C - B per signal, pooled over matched seeds with a joint question
bootstrap. S2/S3 cost one model call per wording at answer time.

This analysis was designed after seeing the generalisation results: treat it as hypothesis
generation, to be confirmed on untouched data.

Example
  python agreement_analysis.py --pairs results/gen_eq_q17_L0_s0_phi:results/gen_eq_q17_L10_s0_phi \
      results/gen_eq_q17_L0_s1_phi:results/gen_eq_q17_L10_s1_phi --title "EQ x Qwen3-1.7B" --out logs/compare/agree_eq_q17
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import random

from common import normalize, read_jsonl
from curve_eval import acc_at_errors, curve

GRID = [0.10 * i / 200 for i in range(201)]
LEVELS = [0.02, 0.03, 0.05]
SIGNALS = ["S1", "S2", "S3"]


def key(x):
    """Group answers by their own text only (no gold information): answers are 'the same' if
    their first six normalised words match. Correctness is looked up afterwards."""
    if x["forced_abstain"]:
        return "<IDK>"
    return " ".join(normalize(x["forced"]).split()[:6]) or "<EMPTY>"


def question_items(items):
    """items: all wordings of one question (original first). Returns one pseudo-item per signal."""
    p_ans = [1.0 - math.exp(min(x["idk_logp"], 0.0)) for x in items]
    keys = [key(x) for x in items]
    counts = collections.Counter(keys)
    # majority answer: most frequent key; among equal counts prefer the one with higher mean P(answer)
    best = max(counts, key=lambda k: (counts[k], sum(p for p, kk in zip(p_ans, keys) if kk == k) / counts[k]))
    agree = counts[best] / len(items)
    mean_p = sum(p_ans) / len(p_ans)
    out = {}
    o = items[0]
    out["S1"] = {"conf": p_ans[0], "correct": o["correct"], "forced_abstain": o["forced_abstain"]}
    grp = [x for x, k in zip(items, keys) if k == best]
    maj_correct = sum(x["correct"] for x in grp) * 2 > len(grp)   # same text, so almost always unanimous
    maj_abst = best == "<IDK>"
    out["S2"] = {"conf": agree + 1e-3 * mean_p, "correct": maj_correct, "forced_abstain": maj_abst}
    out["S3"] = {"conf": agree * mean_p, "correct": maj_correct, "forced_abstain": maj_abst}
    return out


def load(run_dir):
    by_q = collections.defaultdict(list)
    for x in read_jsonl(os.path.join(run_dir, "curve_items.jsonl")):
        by_q[x["id"]].append(x)
    return {q: question_items(v) for q, v in by_q.items()}


def stats(qmap, qids):
    res = {}
    for s in SIGNALS:
        pts = curve([{"idk_logp": -qmap[q][s]["conf"], "correct": qmap[q][s]["correct"],
                      "forced_abstain": qmap[q][s]["forced_abstain"]} for q in qids])
        vals = acc_at_errors(pts, LEVELS + GRID)
        res[f"{s}_band"] = sum(vals[:3]) / 3
        res[f"{s}_area"] = sum(vals[3:]) / len(GRID)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", nargs="+", required=True, help="B_curve_dir:C_curve_dir per seed")
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--title", default="Agreement analysis")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    pairs = [p.split(":") for p in args.pairs]
    runs = {d: load(d) for pr in pairs for d in pr}
    qids = sorted(set.intersection(*[set(r) for r in runs.values()]))

    def compute(sample):
        st = {d: stats(runs[d], sample) for d in runs}
        out = {}
        for arm, idx in [("B", 0), ("C", 1)]:
            for k in st[pairs[0][0]]:
                out[f"{arm}_{k}"] = sum(st[pr[idx]][k] for pr in pairs) / len(pairs)
        for s in SIGNALS:
            for m in ["band", "area"]:
                out[f"C-B_{s}_{m}"] = out[f"C_{s}_{m}"] - out[f"B_{s}_{m}"]
        for arm in ["B", "C"]:
            for s in ["S2", "S3"]:
                out[f"{arm}:{s}-S1_band"] = out[f"{arm}_{s}_band"] - out[f"{arm}_S1_band"]
        return out

    point = compute(qids)
    rng = random.Random(args.seed)
    draws = collections.defaultdict(list)
    for _ in range(args.n_boot):
        d = compute([qids[rng.randrange(len(qids))] for _ in qids])
        for k, v in d.items():
            draws[k].append(v)

    def ci(k):
        v = sorted(draws[k])
        return v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]

    pp = lambda x: f"{x * 100:+.2f}"
    lines = [f"# {args.title} (EXPLORATORY)", "",
             f"{len(qids)} questions, {len(pairs)} seed pair(s), question-level decisions, "
             f"{args.n_boot} joint bootstrap draws. Percentage points.", "",
             "| signal | B acc@2-5% | C acc@2-5% | C - B [95% CI] | B area | C area |", "|---|---|---|---|---|---|"]
    for s in SIGNALS:
        lo, hi = ci(f"C-B_{s}_band")
        lines.append(f"| {s} | {point[f'B_{s}_band'] * 100:.2f} | {point[f'C_{s}_band'] * 100:.2f} | "
                     f"{pp(point[f'C-B_{s}_band'])} [{pp(lo)}, {pp(hi)}] | {point[f'B_{s}_area'] * 100:.2f} | "
                     f"{point[f'C_{s}_area'] * 100:.2f} |")
    lines += ["", "| within model | gain over S1 at 2-5% error [95% CI] |", "|---|---|"]
    for arm in ["B", "C"]:
        for s in ["S2", "S3"]:
            k = f"{arm}:{s}-S1_band"
            lo, hi = ci(k)
            lines.append(f"| {arm}: {s} - S1 | {pp(point[k])} [{pp(lo)}, {pp(hi)}] |")
    text = "\n".join(lines)
    print(text)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out + ".md", "w") as f:
            f.write(text + "\n")
        with open(args.out + ".json", "w") as f:
            json.dump({"point": point, "ci": {k: ci(k) for k in point}, "n_questions": len(qids)}, f, indent=2)


if __name__ == "__main__":
    main()
