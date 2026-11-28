"""Paired comparison of trade-off curves: accuracy at matched hallucination rates.

Resamples *questions* (all wordings of a question move together) and recomputes
both curves each time, so the CI reflects question-level variation.

Example:
  python compare_curves.py results/B_bal results/C10_bal results/C10_bal_s1
"""
from __future__ import annotations

import collections
import random
import sys

from common import read_jsonl
from curve_eval import ERROR_LEVELS, acc_at_errors, area, calibration, curve, mean_js


def load(run_dir):
    by_q = collections.defaultdict(list)
    for x in read_jsonl(f"{run_dir}/curve_items.jsonl"):
        by_q[x["id"]].append(x)
    return by_q


def stats(groups):
    items = [x for g in groups for x in g]
    pts = curve(items)
    brier, ece = calibration(items)
    # mean_js counts each question once; bootstrap duplicates must count too, so average directly
    js = [g[0]["js_q"] for g in groups if "js_q" in g[0]]
    return acc_at_errors(pts, ERROR_LEVELS) + [area(pts), brier, ece,
                                                sum(js) / len(js) if js else float("nan")]


def main(n_boot=1000, seed=0):
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    ref_dir, others = sys.argv[1], sys.argv[2:]
    ref = load(ref_dir)
    names = [f"acc @ {e:.0%} err" for e in ERROR_LEVELS] + ["area 0-10%", "brier (low)",
                                                             "ece (low)", "wording js (low)"]
    for other_dir in others:
        oth = load(other_dir)
        ids = sorted(set(ref) & set(oth))
        ga, gb = [ref[i] for i in ids], [oth[i] for i in ids]
        a, b = stats(ga), stats(gb)
        rng = random.Random(seed)
        diffs = [[] for _ in names]
        for _ in range(n_boot):
            s = [rng.randrange(len(ids)) for _ in ids]
            sa, sb = stats([ga[k] for k in s]), stats([gb[k] for k in s])
            for j in range(len(names)):
                diffs[j].append(sb[j] - sa[j])
        print(f"\n{other_dir}  vs  {ref_dir}   ({len(ids)} shared questions)")
        print(f"  {'metric':16s} {'ref':>7s} {'run':>7s} {'diff':>7s}   95% CI")
        for j, nm in enumerate(names):
            d = sorted(x for x in diffs[j] if x == x)
            if not d:
                print(f"  {nm:16s} {a[j]:7.3f} {b[j]:7.3f}     n/a")
                continue
            lo, hi = d[int(0.025 * len(d))], d[int(0.975 * len(d)) - 1]
            sig = "*" if lo > 0 or hi < 0 else " "
            print(f"  {nm:16s} {a[j]:7.3f} {b[j]:7.3f} {b[j] - a[j]:+7.3f}   [{lo:+.3f}, {hi:+.3f}] {sig}")
        print("  acc/area: higher is better (more correct answers at the same hallucination rate).")
        print("  brier/ece/wording js: lower is better. Old curve runs without js show nan.")


if __name__ == "__main__":
    main()
