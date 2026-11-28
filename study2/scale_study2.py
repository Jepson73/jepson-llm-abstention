"""v3 Study 2 (PREREG_study2.md): does the agreement gain hold as models get larger?

Same question set for every size (EntityQuestions reserve, questions 2001-4000, Phi paraphrases), so all
sizes are resampled jointly. Policies S1/S2/S3 and the 2-5 % endpoint come unchanged from v2's
agreement_analysis.py (see study1/agreement_study1.py).

Co-primary endpoints (Bonferroni over two: 97.5 % intervals):
  P1  trend: OLS slope of (S3 - S1) on log10(parameters in billions), over all sizes
  P2  largest model: S3 - S1 at the largest size
Secondary (95 %): S3 - S1 and S2 - S1 per size. Descriptive: greedy wrong / correct / IDK per size,
base model vs abstention-trained model (B).

Result layout (run_study2.sh): results/s2_<tag>_B_s<seed> (curve_eval),
results/s2_<tag>_B_s<seed>_greedy and results/s2_<tag>_base_greedy (evaluate_v2).

Example
  python study2/scale_study2.py --sizes "q06:Qwen3-0.6B:0.6,q17:Qwen3-1.7B:1.7,q4h:Qwen3-4B:4,q8:Qwen3-8B:8" \
      --out logs/study2/STUDY2_RESULT
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from agreement_analysis import load, stats  # noqa: E402  (v2 code, unchanged)


def slope(xs, ys):
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)


def greedy(path):
    try:
        with open(os.path.join(path, "summary.json")) as f:
            return json.load(f)["metrics"]
    except FileNotFoundError:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", required=True, help='"tag:Label:params_in_B,..." smallest first')
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--results", default="results")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    sizes = []
    for spec in args.sizes.split(","):
        tag, label, params = spec.split(":")
        sizes.append({"tag": tag, "label": label, "x": math.log10(float(params)), "params": float(params)})
    seeds = args.seeds.split(",")
    for s in sizes:
        s["data"] = [load(os.path.join(args.results, f"s2_{s['tag']}_B_s{sd}")) for sd in seeds]
    qids = sorted(set.intersection(*[set(r) for s in sizes for r in s["data"]]))

    def compute(sample):
        out = {}
        for i, s in enumerate(sizes):
            st = [stats(r, sample) for r in s["data"]]
            for sig in ["S1", "S2", "S3"]:
                out[f"{i}_{sig}"] = sum(x[f"{sig}_band"] for x in st) / len(st)
            out[f"{i}_S3-S1"] = out[f"{i}_S3"] - out[f"{i}_S1"]
            out[f"{i}_S2-S1"] = out[f"{i}_S2"] - out[f"{i}_S1"]
        out["slope"] = slope([s["x"] for s in sizes], [out[f"{i}_S3-S1"] for i in range(len(sizes))])
        out["largest"] = out[f"{len(sizes) - 1}_S3-S1"]
        return out

    point = compute(qids)
    rng = random.Random(args.seed)
    draws = collections.defaultdict(list)
    for _ in range(args.n_boot):
        for k, v in compute([qids[rng.randrange(len(qids))] for _ in qids]).items():
            draws[k].append(v)

    def ci(k, level=0.95):
        v, a = sorted(draws[k]), (1 - level) / 2
        return v[int(a * len(v))], v[int((1 - a) * len(v)) - 1]

    s_lo, s_hi = ci("slope", 0.975)
    l_lo, l_hi = ci("largest", 0.975)
    big = sizes[-1]["label"]
    p1 = "SHRINKS WITH SIZE" if s_hi < 0 else ("GROWS WITH SIZE" if s_lo > 0 else "NO TREND SHOWN")
    p2 = (f"HELPS AT {big}" if l_lo > 0 else (f"HURTS AT {big}" if l_hi < 0 else f"NOT SHOWN AT {big}"))

    pp = lambda x: f"{x * 100:+.2f}"
    lines = ["# v3 Study 2: agreement gain across model size (CONFIRMATORY)", "",
             "Pre-registration: PREREG_study2.md. Qwen3 family, abstention-trained (B, lambda = 0), EntityQuestions "
             f"reserve questions 2001-4000 with Phi paraphrases. {len(qids)} questions, seeds {args.seeds}, "
             f"{args.n_boot} joint bootstrap draws. Accuracy at 2-5 % error, percentage points.", "",
             "| size | params (B) | S1 | S2 | S3 | S3 - S1 [95% CI] | S2 - S1 [95% CI] |", "|---|---|---|---|---|---|---|"]
    for i, s in enumerate(sizes):
        a, b = ci(f"{i}_S3-S1")
        c, d = ci(f"{i}_S2-S1")
        lines.append(f"| {s['label']} | {s['params']:g} | {point[f'{i}_S1'] * 100:.2f} | {point[f'{i}_S2'] * 100:.2f} | "
                     f"{point[f'{i}_S3'] * 100:.2f} | {pp(point[f'{i}_S3-S1'])} [{pp(a)}, {pp(b)}] | "
                     f"{pp(point[f'{i}_S2-S1'])} [{pp(c)}, {pp(d)}] |")
    lines += ["", "## Co-primary endpoints (97.5 % intervals, Bonferroni over two)", "",
              f"- **P1, trend:** slope of S3 - S1 per tenfold increase in parameters: "
              f"{pp(point['slope'])} [{pp(s_lo)}, {pp(s_hi)}] -> **{p1}**",
              f"- **P2, largest model ({big}):** S3 - S1 = {pp(point['largest'])} [{pp(l_lo)}, {pp(l_hi)}] -> **{p2}**",
              "", "## Abstention training across size (descriptive, greedy, share of all answers)", "",
              "| size | wrong: base -> B | correct: base -> B | I don't know: base -> B |", "|---|---|---|---|"]
    for s in sizes:
        base = greedy(os.path.join(args.results, f"s2_{s['tag']}_base_greedy"))
        bs = [m for m in (greedy(os.path.join(args.results, f"s2_{s['tag']}_B_s{sd}_greedy")) for sd in seeds) if m]
        if not base or not bs:
            lines.append(f"| {s['label']} | (missing) | | |")
            continue
        b = {k: sum(m[k] for m in bs) / len(bs) for k in ("error", "accuracy", "abstain")}
        drop = 100 * (base["error"] - b["error"]) / base["error"] if base["error"] else float("nan")
        lines.append(f"| {s['label']} | {base['error'] * 100:.1f} -> {b['error'] * 100:.1f} % ({-drop:+.0f} %) | "
                     f"{base['accuracy'] * 100:.1f} -> {b['accuracy'] * 100:.1f} % | "
                     f"{base['abstain'] * 100:.1f} -> {b['abstain'] * 100:.1f} % |")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out + ".md", "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    with open(args.out + ".json", "w", encoding="utf-8") as fh:
        json.dump({"sizes": [{k: s[k] for k in ("tag", "label", "params")} for s in sizes], "n_questions": len(qids),
                   "point": point, "ci95": {k: ci(k) for k in draws}, "ci975": {k: ci(k, 0.975) for k in ("slope", "largest")},
                   "P1": p1, "P2": p2, "n_boot": args.n_boot, "seed": args.seed}, fh, indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
