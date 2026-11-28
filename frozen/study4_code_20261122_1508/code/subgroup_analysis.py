"""Exploratory subgroup analysis: which question types gain or lose under the Noether loss.

For each subgroup (PopQA relation type, e.g. "occupation", "director", and subject-popularity
bucket) it computes the pooled matched effect mean_s(C_s - B_s) with a joint question
bootstrap inside the subgroup, plus per-question transitions in greedy answers:
  improved  = C has fewer wrong wordings, or more correct ones without more wrong ones
  worsened  = the reverse
counted over all seeds.

EVERYTHING HERE IS EXPLORATORY. Many subgroups x metrics are tested; Holm-adjusted p-values
across subgroups are shown, but subgroup findings should generate hypotheses for a new,
pre-registered test, not be reported as confirmed effects.

Example
  python subgroup_analysis.py --data data_full_q17/test_fresh.jsonl \
      --pairs results/full_q17_B_bal_s0:results/full_q17_C10_bal_s0 \
              results/full_q17_B_bal_s1:results/full_q17_C10_bal_s1 --out logs/compare/subgroups_full_q17
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random

from common import read_jsonl
from evaluate_v2 import pop_bucket
from pooled_analysis import holm, load_run, metrics, p_two_sided

METRICS = [("area_0_10", "higher"), ("acc_band_2_5", "higher"), ("g_error", "lower"), ("g_accuracy", "higher")]


def transitions(runs, pairs, qids):
    imp = wor = 0
    for b, c in pairs:
        gb, gc = runs[b][1], runs[c][1]
        for q in qids:
            if not gb or not gc:
                continue
            db = (gc[q]["n_correct"] - gb[q]["n_correct"], gc[q]["n_wrong"] - gb[q]["n_wrong"])
            if db[1] < 0 or (db[0] > 0 and db[1] <= 0):
                imp += 1
            elif db[1] > 0 or (db[0] < 0 and db[1] >= 0):
                wor += 1
    return imp, wor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="test jsonl with prop / pop fields")
    ap.add_argument("--pairs", nargs="+", required=True)
    ap.add_argument("--greedy_suffix", default="_greedy")
    ap.add_argument("--min_n", type=int, default=30, help="skip subgroups with fewer questions")
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    meta = {r["id"]: r for r in read_jsonl(args.data)}
    pairs = [p.split(":") for p in args.pairs]
    runs = {d: load_run(d, args.greedy_suffix) for pair in pairs for d in pair}
    shared = set.intersection(*[set(c) for c, _ in runs.values()]) & set(meta)
    if all(g for _, g in runs.values()):
        shared &= set.intersection(*[set(g) for _, g in runs.values()])

    groups = collections.defaultdict(list)
    for q in sorted(shared):
        groups[("relation", meta[q].get("prop") or "unknown")].append(q)
        b = pop_bucket(meta[q].get("pop"))
        if b:
            groups[("popularity", b)].append(q)

    rng = random.Random(args.seed)
    results = []
    for (kind, name), qids in sorted(groups.items()):
        if len(qids) < args.min_n:
            continue

        def pooled(sample):
            per_run = {d: metrics(*runs[d], sample) for d in runs}
            return {k: sum(per_run[c][k] - per_run[b][k] for b, c in pairs) / len(pairs) for k, _ in METRICS}, per_run

        point, per_run = pooled(qids)
        draws = collections.defaultdict(list)
        for _ in range(args.n_boot):
            d, _ = pooled([qids[rng.randrange(len(qids))] for _ in qids])
            for k, _ in METRICS:
                draws[k].append(d[k])
        imp, wor = transitions(runs, pairs, qids)
        row = {"kind": kind, "group": name, "n": len(qids), "improved": imp, "worsened": wor}
        for k, _ in METRICS:
            v = sorted(x for x in draws[k] if x == x)
            row[k] = {"B": sum(per_run[b][k] for b, _ in pairs) / len(pairs),
                      "C": sum(per_run[c][k] for _, c in pairs) / len(pairs),
                      "diff": point[k], "ci": (v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]),
                      "p": p_two_sided(draws[k])}
        results.append(row)
        print(f"[subgroups] {kind}={name} (n={len(qids)}) area diff {point['area_0_10']:+.4f}", flush=True)

    for kind in {r["kind"] for r in results}:
        sub = [r for r in results if r["kind"] == kind]
        for k, _ in METRICS:
            adj = holm({r["group"]: r[k]["p"] for r in sub})
            for r in sub:
                r[k]["p_holm"] = adj[r["group"]]

    lines = ["# Subgroup analysis (EXPLORATORY)", "",
             f"{len(shared)} shared test questions, {len(pairs)} matched seed pair(s), subgroups with n >= {args.min_n}. "
             "Pooled diff = mean over seeds of (C - B). Holm adjustment is across subgroups of the same kind.",
             "Subgroup results generate hypotheses; they are not confirmed effects.", ""]
    for kind in ["relation", "popularity"]:
        sub = sorted([r for r in results if r["kind"] == kind], key=lambda r: -r["area_0_10"]["diff"])
        if not sub:
            continue
        lines += [f"## By {kind} (sorted by area gain)", "",
                  "| group | n | area B | area C | area diff [95% CI] | p (Holm) | greedy error diff | "
                  "greedy acc diff | questions improved / worsened |", "|---|---|---|---|---|---|---|---|---|"]
        for r in sub:
            a, e, g = r["area_0_10"], r["g_error"], r["g_accuracy"]
            flag = " ↑" if a["ci"][0] > 0 else (" ↓" if a["ci"][1] < 0 else "")
            lines.append(f"| {r['group']}{flag} | {r['n']} | {a['B']:.3f} | {a['C']:.3f} | {a['diff']:+.4f} "
                         f"[{a['ci'][0]:+.4f}, {a['ci'][1]:+.4f}] | {a['p_holm']:.3f} | {e['diff']:+.4f} | "
                         f"{g['diff']:+.4f} | {r['improved']} / {r['worsened']} |")
        lines.append("")
    lines.append("↑ / ↓ = 95% CI for the area difference excludes zero (unadjusted).")
    text = "\n".join(lines)
    print("\n" + text)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out + ".md", "w") as f:
            f.write(text + "\n")
        with open(args.out + ".json", "w") as f:
            json.dump(results, f, indent=2)
        print(f"-> {args.out}.md, {args.out}.json")


if __name__ == "__main__":
    main()
