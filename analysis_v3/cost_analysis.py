"""EXPLORATORY (not pre-registered): how much of the agreement gain can be kept at lower cost?
Uses saved outputs only; no model is run.

A. Fewer wordings (Studies 4 and 5, abstention-trained adapters, thinking off). For each question, v2's S3 is
   recomputed on the first k wordings (original first), k = 1..5, and with early stopping: ask m wordings, stop
   if they all give the same answer (same text group), otherwise ask all five. Reported: accuracy at 2-5 % error,
   the share of the five-wording gain over S1 that is kept, and the mean number of model calls per question.
B. Cascade (Study 6, base models): answer every question with agreement and thinking off; send only the share r
   of questions with the lowest thinking-off S3 confidence to agreement with thinking on, and use that result for
   them. Reported per r: accuracy at 2-5 % error and cost relative to thinking off only (measured minutes).
   Confidences of the two modes are on the same scale (agreement x mean(1 - P(IDK))) but were not calibrated
   against each other; the cascade is a first look, not a tuned system.

  cd ~/noetherv3 && python analysis_v3/cost_analysis.py --out logs/cost/cost_analysis
"""
from __future__ import annotations

import argparse, collections, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from agreement_analysis import LEVELS, key, question_items  # noqa: E402  (v2 code, unchanged)
from common import read_jsonl  # noqa: E402
from curve_eval import acc_at_errors, curve  # noqa: E402

MODELS = ["g2", "g4", "g12", "o7", "q4", "q8"]
S6 = [("q17", "Qwen3-1.7B"), ("q4", "Qwen3-4B"), ("g2", "Gemma 4 E2B"), ("g4", "Gemma 4 E4B")]


def band(pseudo):
    pts = curve([{"idk_logp": -p["conf"], "correct": p["correct"], "forced_abstain": p["forced_abstain"]} for p in pseudo])
    return 100 * sum(acc_at_errors(pts, LEVELS)) / len(LEVELS)


def part_a(study):
    """-> {variant: (mean accuracy over models, mean calls)}; per-model values averaged over seeds."""
    acc, calls = collections.defaultdict(list), collections.defaultdict(list)
    for m in MODELS:
        per = collections.defaultdict(list); pc = collections.defaultdict(list)
        for sd in (0, 1):
            by_q = collections.defaultdict(list)
            for x in read_jsonl(f"results/s{study}_{m}_B_s{sd}_test/curve_items.jsonl"):
                by_q[x["id"]].append(x)
            qs = list(by_q.values())        # all questions; some have fewer than five wordings after the meaning check
            variants = {"S1": ([question_items(v[:1])["S1"] for v in qs], 1.0)}
            for k in range(2, 6):           # "first 5" reproduces the pre-registered S3 exactly (sanity check)
                variants[f"first {k}"] = ([question_items(v[:k])["S3"] for v in qs], sum(len(v[:k]) for v in qs) / len(qs))
            for mstop in (2, 3):
                pseudo, n = [], 0
                for v in qs:
                    agree = len({key(x) for x in v[:mstop]}) == 1
                    use = v[:mstop] if agree else v
                    pseudo.append(question_items(use)["S3"]); n += len(use)
                variants[f"stop after {mstop} if unanimous"] = (pseudo, n / len(qs))
            for name, (pseudo, c) in variants.items():
                per[name].append(band(pseudo)); pc[name].append(c)
        for name in per:
            acc[name].append(sum(per[name]) / len(per[name])); calls[name].append(sum(pc[name]) / len(pc[name]))
    return {n: (sum(acc[n]) / len(acc[n]), sum(calls[n]) / len(calls[n])) for n in acc}


def part_b(tag):
    sig = json.load(open(f"results/s6_{tag}/signals.json"))
    mins = json.load(open(f"results/s6_{tag}/summary.json"))["modes"]
    off_min, on_min = mins["off"]["minutes"], mins["on"]["minutes"]
    qids = sorted(sig, key=lambda q: sig[q]["off"]["S3"]["conf"])          # least confident first
    rows = []
    for r in [0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]:
        n_think = round(r * len(qids))
        pseudo = [sig[q]["on"]["S3"] if i < n_think else sig[q]["off"]["S3"] for i, q in enumerate(qids)]
        cost = (off_min + r * on_min) / off_min
        rows.append((r, band(pseudo), cost))
    best_off = max(band([sig[q]["off"]["S1"] for q in qids]), band([sig[q]["off"]["S3"] for q in qids]))
    return rows, best_off, on_min / off_min


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    L = ["# EXPLORATORY: keeping the agreement gain at lower cost", "", "Saved outputs only; point estimates, no "
         "intervals; accuracy at 2-5 % error in percentage points. Not pre-registered: hypothesis generation only.", ""]
    for study, ds in ((4, "EntityQuestions"), (5, "TriviaQA")):
        res = part_a(study)
        s1, s5 = res["S1"][0], res["first 5"][0]
        L += [f"## A. Fewer wordings, Study {study} ({ds}), mean of six abstention-trained models", "",
              "| variant | model calls per question | accuracy | gain over S1 | share of the five-wording gain kept |",
              "|---|---|---|---|---|"]
        for name, (acc, c) in res.items():
            share = "" if name == "S1" else f"{100 * (acc - s1) / (s5 - s1):.0f} %" if s5 != s1 else "n/a"
            L.append(f"| {name} | {c:.2f} | {acc:.2f} | {acc - s1:+.2f} | {share} |")
        L.append("")
    L += ["## B. Cascade, Study 6 (TriviaQA, base models): think only on the least confident questions", "",
          "Cost is relative to agreement with thinking off on every question (five calls without thinking = 1x).", ""]
    for tag, label in S6:
        rows, best_off, full = part_b(tag)
        L += [f"**{label}** (best without thinking {best_off:.2f}; thinking on everything costs {full:.0f}x)", "",
              "| share sent to thinking | accuracy | cost |", "|---|---|---|"]
        L += [f"| {100 * r:.0f} % | {acc:.2f} | {cost:.1f}x |" for r, acc, cost in rows] + [""]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    open(a.out + ".md", "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
