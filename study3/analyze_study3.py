"""v3 Study 3 (PREREG_study3.md): can one pass recover the agreement gain?

Per test question (EntityQuestions reserve 2, eq_test3, same questions for every size):
  S1  single wording   answer = original wording's answer, confidence = 1 - P(IDK)            (1 pass)
  S3  combined         majority answer over wordings, confidence = agreement x mean(1 - P(IDK)) (3-5 passes)
  S4  probe combined   original wording's answer, confidence = probe-predicted agreement x (1 - P(IDK))  (1 pass)
  S4p probe alone      original wording's answer, confidence = probe-predicted agreement      (1 pass)
S1/S3 come unchanged from v2's agreement_analysis.question_items. Metric: accuracy at 2-5 % error.

Primary: S4 - S1, averaged over seeds within size, then over the four sizes (95 % CI).
Secondary: S3 - S4 pooled (what one pass still misses), share recovered (S4-S1)/(S3-S1) pooled,
S4 - S1 per size, S4p - S1 pooled, S3 - S1 per size (third replication of Studies 1-2).
Bootstrap: 2,000 joint draws over questions (all sizes answer the same questions).
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from agreement_analysis import LEVELS, load  # noqa: E402  (v2 code, unchanged)
from curve_eval import acc_at_errors, curve  # noqa: E402  (v2 code, unchanged)

SIGS = ["S1", "S3", "S4", "S4p"]


def per_question(curve_dir, probe_json):
    q = load(curve_dir)
    with open(probe_json) as f:
        pred = json.load(f)["pred_test"]
    out = {}
    for k, v in q.items():
        if k not in pred:
            continue
        a = min(max(pred[k], 0.0), 1.0)
        s1 = v["S1"]
        out[k] = {"S1": s1, "S3": v["S3"],
                  "S4": {"conf": a * s1["conf"], "correct": s1["correct"], "forced_abstain": s1["forced_abstain"]},
                  "S4p": {"conf": a + 1e-3 * s1["conf"], "correct": s1["correct"], "forced_abstain": s1["forced_abstain"]}}
    return out


def band(qmap, qids, s):
    pts = curve([{"idk_logp": -qmap[q][s]["conf"], "correct": qmap[q][s]["correct"],
                  "forced_abstain": qmap[q][s]["forced_abstain"]} for q in qids])
    return sum(acc_at_errors(pts, LEVELS)) / len(LEVELS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", required=True, help='"tag:Label,..." smallest first')
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    sizes = [dict(zip(("tag", "label"), s.split(":"))) for s in args.sizes.split(",")]
    seeds = args.seeds.split(",")
    for s in sizes:
        s["data"] = [per_question(f"results/s3_{s['tag']}_B_s{sd}_test", f"probes/s3_{s['tag']}_B_s{sd}.json")
                     for sd in seeds]
        s["probe"] = []
        for sd in seeds:
            with open(f"probes/s3_{s['tag']}_B_s{sd}.json") as f:
                p = json.load(f)
            s["probe"].append((p["chosen"]["layer"], p["chosen"]["alpha"], p["chosen"]["val_r2"]))
    qids = sorted(set.intersection(*[set(d) for s in sizes for d in s["data"]]))

    def compute(sample):
        out = {}
        for i, s in enumerate(sizes):
            for g in SIGS:
                out[f"{i}_{g}"] = sum(band(d, sample, g) for d in s["data"]) / len(s["data"])
            for a, b in [("S4", "S1"), ("S3", "S1"), ("S3", "S4"), ("S4p", "S1")]:
                out[f"{i}_{a}-{b}"] = out[f"{i}_{a}"] - out[f"{i}_{b}"]
        for d in ["S4-S1", "S3-S1", "S3-S4", "S4p-S1"]:
            out[f"pooled_{d}"] = sum(out[f"{i}_{d}"] for i in range(len(sizes))) / len(sizes)
        out["recovered"] = out["pooled_S4-S1"] / out["pooled_S3-S1"] if out["pooled_S3-S1"] else float("nan")
        return out

    point = compute(qids)
    rng = random.Random(args.seed)
    draws = collections.defaultdict(list)
    for _ in range(args.n_boot):
        for k, v in compute([qids[rng.randrange(len(qids))] for _ in qids]).items():
            draws[k].append(v)

    def ci(k):
        v = sorted(x for x in draws[k] if x == x)
        return v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]

    lo, hi = ci("pooled_S4-S1")
    neg = [s["label"] for i, s in enumerate(sizes) if ci(f"{i}_S4-S1")[1] < 0]
    verdict = ("ONE PASS HELPS" if lo > 0 and not neg else "ONE PASS HURTS" if hi < 0 else "NOT SHOWN")
    pp = lambda x: f"{x * 100:+.2f}"
    cs = lambda k: f"{pp(point[k])} [{pp(ci(k)[0])}, {pp(ci(k)[1])}]"
    lines = ["# v3 Study 3: one-pass agreement probe vs single-pass confidence (CONFIRMATORY)", "",
             "Pre-registration: PREREG_study3.md. Qwen3 abstention adapters (B) from Studies 1-2, EntityQuestions reserve 2 "
             f"(eq_test3) with Phi paraphrases. {len(qids)} questions, seeds {args.seeds}, {args.n_boot} joint bootstrap draws. "
             "Accuracy at 2-5 % error, percentage points.", "",
             "| size | probe layer / alpha / val R2 (per seed) | S1 | S4 (1 pass) | S3 (3-5 passes) | S4 - S1 [95% CI] | S3 - S1 [95% CI] |",
             "|---|---|---|---|---|---|---|"]
    for i, s in enumerate(sizes):
        pr = "; ".join(f"L{l} / {a:g} / {r:.2f}" for l, a, r in s["probe"])
        lines.append(f"| {s['label']} | {pr} | {point[f'{i}_S1'] * 100:.2f} | {point[f'{i}_S4'] * 100:.2f} | "
                     f"{point[f'{i}_S3'] * 100:.2f} | {cs(f'{i}_S4-S1')} | {cs(f'{i}_S3-S1')} |")
    rl, rh = ci("recovered")
    lines += ["", f"**Primary (pooled S4 - S1): {cs('pooled_S4-S1')}**", "",
              f"Sizes with S4 - S1 significantly below 0: {', '.join(neg) or 'none'}", "",
              f"**Pre-registered decision: {verdict}**", "", "Secondary:", "",
              f"- What one pass still misses (pooled S3 - S4): {cs('pooled_S3-S4')}",
              f"- Share of the multi-pass gain recovered in one pass: {point['recovered'] * 100:.0f} % "
              f"[{rl * 100:.0f} %, {rh * 100:.0f} %]",
              f"- Probe alone (pooled S4p - S1): {cs('pooled_S4p-S1')}",
              f"- Multi-pass agreement again (pooled S3 - S1, third replication): {cs('pooled_S3-S1')}"]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out + ".md", "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    with open(args.out + ".json", "w", encoding="utf-8") as fh:
        json.dump({"sizes": [{k: s[k] for k in ("tag", "label", "probe")} for s in sizes], "n_questions": len(qids),
                   "point": point, "ci95": {k: ci(k) for k in draws}, "verdict": verdict,
                   "n_boot": args.n_boot, "seed": args.seed}, fh, indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
