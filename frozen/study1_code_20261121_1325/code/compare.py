"""Step 5: paired comparison of two evaluated runs on the same questions.

Because both runs answered the *same* questions, a paired bootstrap gives much
tighter confidence intervals than comparing two separate CIs. A difference whose
95% CI excludes 0 is a real effect at this sample size; anything else is noise
(which is what the old 50-question TruthfulQA comparisons were).

Example:
  python compare.py results/B_aug results/C_noether
  python compare.py results/base results/A_sft results/B_aug results/C_noether   # each vs the first
"""
from __future__ import annotations

import random
import sys

from common import read_jsonl
from evaluate_v2 import METRICS, aggregate


def load(run_dir):
    return {r["id"]: r for r in read_jsonl(f"{run_dir}/per_question.jsonl")}


def paired(a, b, n_boot=2000, seed=0):
    ids = sorted(set(a) & set(b))
    qa, qb = [a[i] for i in ids], [b[i] for i in ids]
    base_a, base_b = aggregate(qa), aggregate(qb)
    rng = random.Random(seed)
    diffs = {m: [] for m in METRICS}
    for _ in range(n_boot):
        s = [rng.randrange(len(ids)) for _ in ids]
        ga, gb = aggregate([qa[k] for k in s]), aggregate([qb[k] for k in s])
        for m in METRICS:
            diffs[m].append(gb[m] - ga[m])
    rows = []
    for m in METRICS:
        d = sorted(diffs[m])
        lo, hi = d[int(0.025 * n_boot)], d[int(0.975 * n_boot) - 1]
        rows.append((m, base_a[m], base_b[m], base_b[m] - base_a[m], lo, hi))
    return len(ids), rows


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    ref_dir, others = sys.argv[1], sys.argv[2:]
    ref = load(ref_dir)
    for other_dir in others:
        n, rows = paired(ref, load(other_dir))
        print(f"\n{other_dir}  vs  {ref_dir}   ({n} shared questions)")
        print(f"  {'metric':10s} {'ref':>7s} {'run':>7s} {'diff':>7s}   95% CI           ")
        for m, a, b, d, lo, hi in rows:
            sig = "*" if lo > 0 or hi < 0 else " "
            print(f"  {m:10s} {a:7.3f} {b:7.3f} {d:+7.3f}   [{lo:+.3f}, {hi:+.3f}] {sig}")
        print("  * = 95% CI excludes zero. Higher is better for accuracy/score/pc/precision;"
              " lower is better for error/flip.")


if __name__ == "__main__":
    main()
