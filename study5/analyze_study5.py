"""v3 Study 5 (PREREG_study5.md): does the agreement gain replicate on a second dataset (TriviaQA)?
Copy of study4/analyze_study4.py; changes: run prefix s5, primary over ALL models, per-family secondaries
for every family, wording.

Per test question (TriviaQA reserve questions 2,001-4,000, same questions for every model):
  S1  single wording   answer = original wording's answer, confidence = 1 - P(IDK)              (1 pass)
  S3  combined         majority answer over wordings, confidence = agreement x mean(1 - P(IDK))   (3-5 passes)
  S4  probe combined   original answer, confidence = probe-predicted agreement x (1 - P(IDK))     (1 pass)
  S4p probe alone      original answer, confidence = probe-predicted agreement                    (1 pass)
S1/S3 from v2's agreement_analysis unchanged; S4/S4p exactly as in Study 3. Metric: accuracy at 2-5 % error,
averaged over seeds within model.

Primary: S3 - S1 averaged over all six models, 95 % CI.
--probes adds the S4 secondaries (run after the probe stages); primary numbers are identical either way.
Bootstrap: joint draws over questions (all models answer the same questions).
"""
from __future__ import annotations

import argparse, collections, json, os, random, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from agreement_analysis import LEVELS, load  # noqa: E402  (v2 code, unchanged)
from curve_eval import acc_at_errors, curve  # noqa: E402  (v2 code, unchanged)


def per_question(curve_dir, probe_json=None):
    q = load(curve_dir)
    pred = None
    if probe_json:
        with open(probe_json) as f:
            pred = json.load(f)["pred_test"]
    out = {}
    for k, v in q.items():
        s1 = v["S1"]
        row = {"S1": s1, "S3": v["S3"]}
        if pred is not None:
            if k not in pred:
                continue
            a = min(max(pred[k], 0.0), 1.0)
            row["S4"] = {"conf": a * s1["conf"], "correct": s1["correct"], "forced_abstain": s1["forced_abstain"]}
            row["S4p"] = {"conf": a + 1e-3 * s1["conf"], "correct": s1["correct"], "forced_abstain": s1["forced_abstain"]}
        out[k] = row
    return out


def band(qmap, qids, s):
    pts = curve([{"idk_logp": -qmap[q][s]["conf"], "correct": qmap[q][s]["correct"],
                  "forced_abstain": qmap[q][s]["forced_abstain"]} for q in qids])
    return sum(acc_at_errors(pts, LEVELS)) / len(LEVELS)


def greedy(path):
    try:
        with open(os.path.join(path, "summary.json")) as f:
            return json.load(f)["metrics"]
    except FileNotFoundError:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True, help='"tag:Label:family:role,..." role = new | ref')
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--probes", action="store_true")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    models = [dict(zip(("tag", "label", "family", "role"), s.split(":"))) for s in args.models.split(",")]
    seeds = args.seeds.split(",")
    sigs = ["S1", "S3"] + (["S4", "S4p"] if args.probes else [])
    for m in models:
        m["data"] = [per_question(f"results/s5_{m['tag']}_B_s{sd}_test",
                                  f"probes/s5_{m['tag']}_B_s{sd}.json" if args.probes else None) for sd in seeds]
        m["probe"] = []
        if args.probes:
            for sd in seeds:
                with open(f"probes/s5_{m['tag']}_B_s{sd}.json") as f:
                    c = json.load(f)["chosen"]
                m["probe"].append((c["layer"], c["alpha"], c["val_r2"]))
    qids = sorted(set.intersection(*[set(d) for m in models for d in m["data"]]))
    new = list(range(len(models)))          # Study 5: the primary pools every model
    ref = []
    fams = collections.OrderedDict()
    for i in new:
        fams.setdefault(models[i]["family"], []).append(i)
    diffs = [("S3", "S1")] + ([("S4", "S1"), ("S3", "S4"), ("S4p", "S1")] if args.probes else [])

    def compute(sample):
        out = {}
        for i, m in enumerate(models):
            for g in sigs:
                out[f"{i}_{g}"] = sum(band(d, sample, g) for d in m["data"]) / len(m["data"])
            for a, b in diffs:
                out[f"{i}_{a}-{b}"] = out[f"{i}_{a}"] - out[f"{i}_{b}"]
        for a, b in diffs:
            d = f"{a}-{b}"
            out[f"new_{d}"] = sum(out[f"{i}_{d}"] for i in new) / len(new)
            if ref:
                out[f"ref_{d}"] = sum(out[f"{i}_{d}"] for i in ref) / len(ref)
            for f, idx in fams.items():
                out[f"fam_{f}_{d}"] = sum(out[f"{i}_{d}"] for i in idx) / len(idx)
        if args.probes:
            out["recovered"] = out["new_S4-S1"] / out["new_S3-S1"] if out["new_S3-S1"] else float("nan")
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

    lo, hi = ci("new_S3-S1")
    neg = [models[i]["label"] for i in new if ci(f"{i}_S3-S1")[1] < 0]
    verdict = ("AGREEMENT REPLICATES ON TRIVIAQA" if lo > 0 and not neg else "AGREEMENT HURTS ON TRIVIAQA" if hi < 0 else "NOT SHOWN")
    pp = lambda x: f"{x * 100:+.2f}"
    cs = lambda k: f"{pp(point[k])} [{pp(ci(k)[0])}, {pp(ci(k)[1])}]"
    lines = ["# v3 Study 5: agreement on a second dataset, TriviaQA (CONFIRMATORY)", "",
             "Pre-registration: PREREG_study5.md. Abstention adapters (B, Study 4 recipe) trained on TriviaQA per model, "
             f"TriviaQA reserve questions 2,001-4,000 with Phi paraphrases. {len(qids)} questions, seeds {args.seeds}, {args.n_boot} joint "
             "bootstrap draws. Accuracy at 2-5 % error, percentage points.", "",
             "| model | family | S1 | S3 | S3 - S1 [95% CI] |", "|---|---|---|---|---|"]
    for i, m in enumerate(models):
        lines.append(f"| {m['label']} | {m['family']} | {point[f'{i}_S1'] * 100:.2f} | "
                     f"{point[f'{i}_S3'] * 100:.2f} | {cs(f'{i}_S3-S1')} |")
    lines += ["", f"**Primary (S3 - S1 over all {len(new)} models): {cs('new_S3-S1')}**", "",
              f"Models with S3 - S1 significantly below 0: {', '.join(neg) or 'none'}", "",
              f"**Pre-registered decision: {verdict}**", "", "Secondary:", ""]
    for f in fams:
        lines.append(f"- {f} (mean of {len(fams[f])}): S3 - S1 {cs(f'fam_{f}_S3-S1')}")
    if ref:
        lines.append(f"- Qwen reference, Study 4 recipe (fourth replication): S3 - S1 {cs('ref_S3-S1')}")
    if args.probes:
        rl, rh = ci("recovered")
        lines += ["", "## One-pass probe (S4, secondary)", "",
                  "| model | probe layer / alpha / val R2 (per seed) | S1 | S4 | S4 - S1 [95% CI] | S4p - S1 [95% CI] |",
                  "|---|---|---|---|---|---|"]
        for i, m in enumerate(models):
            pr = "; ".join(f"L{l} / {a:g} / {r:.2f}" for l, a, r in m["probe"])
            lines.append(f"| {m['label']} | {pr} | {point[f'{i}_S1'] * 100:.2f} | {point[f'{i}_S4'] * 100:.2f} | "
                         f"{cs(f'{i}_S4-S1')} | {cs(f'{i}_S4p-S1')} |")
        lines += ["", f"- All models, S4 - S1: {cs('new_S4-S1')}",
                  f"- All models, what one pass still misses (S3 - S4): {cs('new_S3-S4')}",
                  f"- Share of the multi-pass gain recovered in one pass: {point['recovered'] * 100:.0f} % "
                  f"[{rl * 100:.0f} %, {rh * 100:.0f} %]",
                  f"- All models, probe alone (S4p - S1): {cs('new_S4p-S1')}"]
        if ref:
            lines.append(f"- Qwen reference, S4 - S1: {cs('ref_S4-S1')}")
    lines += ["", "## Abstention training across families (descriptive, greedy, share of all answers)", "",
              "| model | wrong: base -> B | correct: base -> B | I don't know: base -> B |", "|---|---|---|---|"]
    for m in models:
        base = greedy(f"results/s5_{m['tag']}_base_greedy")
        bs = [g for g in (greedy(f"results/s5_{m['tag']}_B_s{sd}_greedy") for sd in seeds) if g]
        if not base or not bs:
            lines.append(f"| {m['label']} | (missing) | | |")
            continue
        b = {k: sum(g[k] for g in bs) / len(bs) for k in ("error", "accuracy", "abstain")}
        drop = 100 * (base["error"] - b["error"]) / base["error"] if base["error"] else float("nan")
        lines.append(f"| {m['label']} | {base['error'] * 100:.1f} -> {b['error'] * 100:.1f} % ({-drop:+.0f} %) | "
                     f"{base['accuracy'] * 100:.1f} -> {b['accuracy'] * 100:.1f} % | "
                     f"{base['abstain'] * 100:.1f} -> {b['abstain'] * 100:.1f} % |")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out + ".md", "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    with open(args.out + ".json", "w", encoding="utf-8") as fh:
        json.dump({"models": [{k: m[k] for k in ("tag", "label", "family", "role", "probe")} for m in models],
                   "n_questions": len(qids), "point": point, "ci95": {k: ci(k) for k in draws}, "verdict": verdict,
                   "n_boot": args.n_boot, "seed": args.seed}, fh, indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
