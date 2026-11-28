"""Pooled analysis of matched B/C pairs across seeds, with pre-specified endpoint families.

Design
  * Effect per seed = C_s - B_s (matched: same seed, data order, initial weights, updates).
  * Pooled effect   = mean over seeds of the matched differences. Cross-seed pairs are NOT
    used: they share test questions and models with the matched pairs and add no
    independent information.
  * Uncertainty: one paired bootstrap over test *questions*. Each iteration draws one set of
    questions and applies it to every run at once, so the shared test set is accounted for
    in the pooled effect and in all comparisons jointly. All wordings of a question move
    together.
  * Seed (training) variance is NOT in these intervals. With few seeds it cannot be
    estimated well; the per-seed effects and their spread are reported next to the pool.

Endpoint families
  primary      acc_band_2_5: mean accuracy at <= 2%, 3% and 5% hallucination rate
               (the criterion stated before the full run: "C beats B at 2-5% error").
  secondary    Holm-adjusted together: area 0-10%, greedy error, greedy precision,
               greedy accuracy, ECE, Brier.
  check        wording JS: the quantity the loss trains, so a manipulation check, not evidence.
  exploratory  everything else (single error levels, pc, flip, abstain, score): no correction,
               reported for description only.

Example
  python pooled_analysis.py --pairs results/full_q17_B_bal_s0:results/full_q17_C10_bal_s0 \
      results/full_q17_B_bal_s1:results/full_q17_C10_bal_s1 --out logs/compare/pooled_full_q17
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random

from common import read_jsonl
from curve_eval import acc_at_errors, area, calibration, curve  # noqa: F401 (area kept for reference)
from evaluate_v2 import aggregate

LEVELS = [0.01, 0.02, 0.03, 0.05, 0.10]
LOWER_IS_BETTER = {"brier", "ece", "wording_js", "g_error", "g_flip", "g_abstain"}
PRIMARY = ["acc_band_2_5"]
SECONDARY = ["area_0_10", "g_error", "g_precision", "g_accuracy", "ece", "brier"]
CHECK = ["wording_js"]
EXPLORATORY = [f"acc_at_{int(l * 100)}" for l in LEVELS] + ["g_pc", "g_flip", "g_abstain", "g_score"]


def load_run(curve_dir, greedy_suffix):
    curve_items = collections.defaultdict(list)
    for x in read_jsonl(os.path.join(curve_dir, "curve_items.jsonl")):
        curve_items[x["id"]].append(x)
    greedy = {}
    gpath = os.path.join(curve_dir.rstrip("/") + greedy_suffix, "per_question.jsonl")
    if greedy_suffix and os.path.exists(gpath):
        greedy = {r["id"]: r for r in read_jsonl(gpath)}
    return curve_items, greedy


def metrics(curve_items, greedy, qids):
    items = [x for q in qids for x in curve_items[q]]
    pts = curve(items)
    grid = [0.10 * i / 200 for i in range(201)]          # same grid as curve_eval.area
    vals = acc_at_errors(pts, LEVELS + grid)              # one frontier for both
    accs, area_val = vals[:len(LEVELS)], sum(vals[len(LEVELS):]) / len(grid)
    brier, ece = calibration(items)
    js = [curve_items[q][0].get("js_q") for q in qids]
    js = [v for v in js if v is not None]
    m = {f"acc_at_{int(l * 100)}": a for l, a in zip(LEVELS, accs)}
    m["acc_band_2_5"] = (accs[1] + accs[2] + accs[3]) / 3
    m["area_0_10"] = area_val
    m["brier"], m["ece"] = brier, ece
    m["wording_js"] = sum(js) / len(js) if js else float("nan")
    if greedy:
        g = aggregate([greedy[q] for q in qids])
        for k in ["accuracy", "abstain", "error", "score", "pc", "flip", "precision"]:
            m[f"g_{k}"] = g[k]
    return m


def p_two_sided(draws):
    draws = [d for d in draws if d == d]
    if not draws:
        return float("nan")
    lo = sum(d <= 0 for d in draws) / len(draws)
    hi = sum(d >= 0 for d in draws) / len(draws)
    return max(min(1.0, 2 * min(lo, hi)), 1 / len(draws))


def holm(pvals: dict) -> dict:
    order = sorted(pvals, key=lambda k: pvals[k])
    adj, running = {}, 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (len(order) - i) * pvals[k]))
        adj[k] = running
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", nargs="+", required=True, help="B_curve_dir:C_curve_dir per seed")
    ap.add_argument("--greedy_suffix", default="_greedy")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="path prefix for .md and .json output")
    ap.add_argument("--title", default="Pooled C vs B analysis")
    args = ap.parse_args()

    pairs = [p.split(":") for p in args.pairs]
    runs = {d: load_run(d, args.greedy_suffix) for pair in pairs for d in pair}
    qids = sorted(set.intersection(*[set(c) for c, _ in runs.values()]))
    if all(g for _, g in runs.values()):
        qids = sorted(set(qids).intersection(*[set(g) for _, g in runs.values()]))
    if not qids:
        raise SystemExit("no shared questions across runs")

    def effects(sample):
        per_run = {d: metrics(*runs[d], sample) for d in runs}
        per_seed = [{k: per_run[c][k] - per_run[b][k] for k in per_run[c]} for b, c in pairs]
        pooled = {k: sum(s[k] for s in per_seed) / len(per_seed) for k in per_seed[0]}
        return per_run, per_seed, pooled

    point_runs, point_seed, point_pool = effects(qids)
    keys = list(point_pool)
    rng = random.Random(args.seed)
    boot_pool = collections.defaultdict(list)
    boot_seed = [collections.defaultdict(list) for _ in pairs]
    for it in range(args.n_boot):
        sample = [qids[rng.randrange(len(qids))] for _ in qids]
        _, ps, pp = effects(sample)
        for k in keys:
            boot_pool[k].append(pp[k])
            for s, d in enumerate(ps):
                boot_seed[s][k].append(d[k])
        if (it + 1) % 200 == 0:
            print(f"[pooled] bootstrap {it + 1}/{args.n_boot}", flush=True)

    def ci(draws):
        d = sorted(x for x in draws if x == x)
        return (d[int(0.025 * len(d))], d[int(0.975 * len(d)) - 1]) if d else (float("nan"),) * 2

    p = {k: p_two_sided(boot_pool[k]) for k in keys}
    sec = [k for k in SECONDARY if k in p]
    p_holm = holm({k: p[k] for k in sec})

    rows = []
    for fam, names in [("primary", PRIMARY), ("secondary (Holm)", sec), ("manipulation check", CHECK),
                       ("exploratory", [k for k in EXPLORATORY if k in keys])]:
        for k in names:
            lo, hi = ci(boot_pool[k])
            rows.append({
                "family": fam, "metric": k, "direction": "lower" if k in LOWER_IS_BETTER else "higher",
                "B_mean": sum(point_runs[b][k] for b, _ in pairs) / len(pairs),
                "C_mean": sum(point_runs[c][k] for _, c in pairs) / len(pairs),
                "pooled_diff": point_pool[k], "ci_lo": lo, "ci_hi": hi, "p": p[k],
                "p_holm": p_holm.get(k), "per_seed": [d[k] for d in point_seed],
                "per_seed_ci": [ci(bs[k]) for bs in boot_seed],
            })

    lines = [f"# {args.title}", "",
             f"{len(qids)} shared test questions; {len(pairs)} matched seed pair(s); "
             f"{args.n_boot} joint question-bootstrap draws.", "",
             "Pooled diff = mean over seeds of (C - B). CIs cover test-question sampling only, "
             "not seed-to-seed training variance; see the per-seed columns.", "",
             "| family | metric | better | B | C | pooled diff | 95% CI | p | p (Holm) | per-seed diffs |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        ph = f"{r['p_holm']:.4f}" if r["p_holm"] is not None else ""
        seeds = ", ".join(f"{d:+.4f}" for d in r["per_seed"])
        lines.append(f"| {r['family']} | {r['metric']} | {r['direction']} | {r['B_mean']:.4f} | "
                     f"{r['C_mean']:.4f} | {r['pooled_diff']:+.4f} | [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}] | "
                     f"{r['p']:.4f} | {ph} | {seeds} |")
    prim = rows[0]
    lines += ["", f"**Primary endpoint ({prim['metric']}):** pooled diff {prim['pooled_diff']:+.4f} "
              f"[{prim['ci_lo']:+.4f}, {prim['ci_hi']:+.4f}], p = {prim['p']:.4f}. "
              + ("CI excludes zero." if prim["ci_lo"] > 0 or prim["ci_hi"] < 0 else "CI includes zero.")]
    text = "\n".join(lines)
    print("\n" + text)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out + ".md", "w") as f:
            f.write(text + "\n")
        with open(args.out + ".json", "w") as f:
            json.dump({"n_questions": len(qids), "pairs": pairs, "n_boot": args.n_boot, "rows": rows}, f, indent=2)
        print(f"-> {args.out}.md, {args.out}.json")


if __name__ == "__main__":
    main()
