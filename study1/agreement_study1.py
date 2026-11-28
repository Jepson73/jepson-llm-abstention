"""v3 Study 1 (PREREG_study1.md): does paraphrase agreement at answer time beat single-pass confidence?

Confirmatory analysis on the reserved questions. Reuses v2's question-level policies unchanged
(agreement_analysis.question_items / stats, byte-identical to v2's frozen copy):

  S1  single wording   answer = original wording's answer, confidence = 1 - P(IDK)
  S2  agreement        answer = majority over wordings,     confidence = share of wordings giving it
  S3  combined         answer = majority over wordings,     confidence = agreement x mean(1 - P(IDK))

Endpoint per run: accuracy at 2-5 % error (mean of 2, 3, 5 %). Per cell: S3 - S1 averaged over seeds.
Primary: mean of the per-cell effects. CIs: percentile bootstrap over questions; cells that share a
question set (same dataset) are resampled jointly, different datasets independently.

Example
  python study1/agreement_study1.py --cell "Qwen3-1.7B x EQ=eq:results/s1_eq_q17_s0,results/s1_eq_q17_s1" \
      --cell ... --out logs/study1/STUDY1_RESULT
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from agreement_analysis import load, stats  # noqa: E402  (v2 code, unchanged)


def parse_cell(spec):
    label, rest = spec.split("=", 1)
    ds, runs = rest.split(":", 1)
    return {"label": label, "ds": ds, "runs": runs.split(",")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", action="append", required=True, help='"Label=dataset:run_dir,run_dir"')
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True, help="output path without extension (.md and .json)")
    args = ap.parse_args()

    cells = [parse_cell(c) for c in args.cell]
    for c in cells:
        c["data"] = [load(d) for d in c["runs"]]
        c["qids"] = sorted(set.intersection(*[set(r) for r in c["data"]]))
    # one question list per dataset: intersection over every cell on that dataset
    by_ds = collections.defaultdict(list)
    for c in cells:
        by_ds[c["ds"]].append(c)
    qids = {ds: sorted(set.intersection(*[set(c["qids"]) for c in cs])) for ds, cs in by_ds.items()}

    def compute(sample):
        out = {}
        for i, c in enumerate(cells):
            st = [stats(r, sample[c["ds"]]) for r in c["data"]]
            for s in ["S1", "S2", "S3"]:
                out[f"{i}_{s}"] = sum(x[f"{s}_band"] for x in st) / len(st)
            out[f"{i}_S3-S1"] = out[f"{i}_S3"] - out[f"{i}_S1"]
            out[f"{i}_S2-S1"] = out[f"{i}_S2"] - out[f"{i}_S1"]
        for d in ["S3-S1", "S2-S1"]:
            out[f"pooled_{d}"] = sum(out[f"{i}_{d}"] for i in range(len(cells))) / len(cells)
        return out

    point = compute(qids)
    rng = random.Random(args.seed)
    draws = collections.defaultdict(list)
    for _ in range(args.n_boot):
        sample = {ds: [q[rng.randrange(len(q))] for _ in q] for ds, q in qids.items()}
        for k, v in compute(sample).items():
            draws[k].append(v)

    def ci(k):
        v = sorted(draws[k])
        return v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]

    lo, hi = ci("pooled_S3-S1")
    cell_neg = [c["label"] for i, c in enumerate(cells) if ci(f"{i}_S3-S1")[1] < 0]
    if lo > 0 and not cell_neg:
        verdict = "AGREEMENT HELPS"
    elif hi < 0:
        verdict = "AGREEMENT HURTS"
    else:
        verdict = "NOT SHOWN"

    pp = lambda x: f"{x * 100:+.2f}"
    lines = ["# v3 Study 1: paraphrase agreement vs single-pass confidence (CONFIRMATORY)", "",
             "Pre-registration: PREREG_study1.md. Accuracy at 2-5 % error, percentage points, "
             f"95 % percentile bootstrap ({args.n_boot} draws). Models: v2 abstention adapters (B, lambda = 0), "
             "frozen release gen_final_20261121_1308. Test data: reserved questions, Phi paraphrases.", "",
             "| cell | questions | seeds | S1 | S2 | S3 | S3 - S1 [95% CI] | S2 - S1 [95% CI] |",
             "|---|---|---|---|---|---|---|---|"]
    for i, c in enumerate(cells):
        a, b = ci(f"{i}_S3-S1")
        e, f = ci(f"{i}_S2-S1")
        lines.append(f"| {c['label']} | {len(qids[c['ds']])} | {len(c['runs'])} | {point[f'{i}_S1'] * 100:.2f} | "
                     f"{point[f'{i}_S2'] * 100:.2f} | {point[f'{i}_S3'] * 100:.2f} | "
                     f"{pp(point[f'{i}_S3-S1'])} [{pp(a)}, {pp(b)}] | {pp(point[f'{i}_S2-S1'])} [{pp(e)}, {pp(f)}] |")
    e, f = ci("pooled_S2-S1")
    lines += ["", f"**Primary (pooled S3 - S1): {pp(point['pooled_S3-S1'])} [{pp(lo)}, {pp(hi)}]**", "",
              f"Secondary (pooled S2 - S1): {pp(point['pooled_S2-S1'])} [{pp(e)}, {pp(f)}]", "",
              f"Cells with S3 - S1 significantly below 0: {', '.join(cell_neg) or 'none'}", "",
              f"**Pre-registered decision: {verdict}**"]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out + ".md", "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    with open(args.out + ".json", "w", encoding="utf-8") as fh:
        json.dump({"cells": [{k: c[k] for k in ("label", "ds", "runs")} for c in cells],
                   "n_questions": {ds: len(q) for ds, q in qids.items()},
                   "point": point, "ci": {k: ci(k) for k in draws}, "verdict": verdict,
                   "n_boot": args.n_boot, "seed": args.seed}, fh, indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
