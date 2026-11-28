"""v3 Study 6 (PREREG_study6.md): does agreement over wordings work better when the model thinks?

Per model, from results/s6_<tag>/signals.json (thinking off and on, same questions and wordings):
  accuracy at 2-5 % error (mean of 2, 3, 5 %) for S1 (own confidence) and S3 (agreement), per mode.
Primary: S3(on) - S3(off), mean over the four models. Joint percentile bootstrap over questions (all models and
both modes answer the same questions), 2,000 draws, seed 0, 95 % intervals.
"""
from __future__ import annotations

import argparse, collections, json, os, random, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from curve_eval import acc_at_errors, curve  # noqa: E402  (v2 code, unchanged)

LEVELS = [0.02, 0.03, 0.05]
SIG = [("off", "S1"), ("off", "S3"), ("on", "S1"), ("on", "S3")]
DIFFS = {"S3on-S3off": (("on", "S3"), ("off", "S3")),        # primary
         "S3on-S1on": (("on", "S3"), ("on", "S1")),          # agreement under thinking
         "S1on-S1off": (("on", "S1"), ("off", "S1")),        # own confidence, thinking vs not
         "S3on-bestoff": None}                               # against the better signal without thinking


def band(sig, qids, mode, s):
    pts = curve([{"idk_logp": -sig[q][mode][s]["conf"], "correct": sig[q][mode][s]["correct"],
                  "forced_abstain": sig[q][mode][s]["forced_abstain"]} for q in qids])
    return 100 * sum(acc_at_errors(pts, LEVELS)) / len(LEVELS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True, help='"tag:Label:family,..."')
    ap.add_argument("--n_boot", type=int, default=2000); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    models = [dict(zip(("tag", "label", "family"), s.split(":"))) for s in a.models.split(",")]
    for m in models:
        with open(f"results/s6_{m['tag']}/signals.json") as f:
            m["sig"] = json.load(f)
        with open(f"results/s6_{m['tag']}/summary.json") as f:
            m["summary"] = json.load(f)["modes"]
    qids = sorted(set.intersection(*[set(m["sig"]) for m in models]))
    fams = collections.OrderedDict()
    for i, m in enumerate(models):
        fams.setdefault(m["family"], []).append(i)

    def compute(sample):
        out = {}
        for i, m in enumerate(models):
            for mode, s in SIG:
                out[f"{i}_{mode}_{s}"] = band(m["sig"], sample, mode, s)
            for d, pair in DIFFS.items():
                if pair is None:
                    best = max(out[f"{i}_off_S1"], out[f"{i}_off_S3"])
                    out[f"{i}_{d}"] = out[f"{i}_on_S3"] - best
                else:
                    (ma, sa), (mb, sb) = pair
                    out[f"{i}_{d}"] = out[f"{i}_{ma}_{sa}"] - out[f"{i}_{mb}_{sb}"]
        for d in DIFFS:
            out[f"all_{d}"] = sum(out[f"{i}_{d}"] for i in range(len(models))) / len(models)
            for f, idx in fams.items():
                out[f"fam_{f}_{d}"] = sum(out[f"{i}_{d}"] for i in idx) / len(idx)
        return out

    point, rng, draws = compute(qids), random.Random(a.seed), collections.defaultdict(list)
    for _ in range(a.n_boot):
        for k, v in compute([qids[rng.randrange(len(qids))] for _ in qids]).items():
            draws[k].append(v)

    def ci(k):
        v = sorted(draws[k])
        return v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]
    cs = lambda k: f"{point[k]:+.2f} [{ci(k)[0]:+.2f}, {ci(k)[1]:+.2f}]"
    lo, hi = ci("all_S3on-S3off")
    neg = [m["label"] for i, m in enumerate(models) if ci(f"{i}_S3on-S3off")[1] < 0]
    verdict = ("THINKING STRENGTHENS AGREEMENT" if lo > 0 and not neg
               else "THINKING WEAKENS AGREEMENT" if hi < 0 else "NOT SHOWN")
    L = ["# v3 Study 6: agreement with and without thinking (CONFIRMATORY)", "",
         f"Pre-registration: PREREG_study6.md. Base models, TriviaQA reserve 3 (tqa_test6) with Phi paraphrases, "
         f"{len(qids)} questions, {a.n_boot} joint bootstrap draws. Accuracy at 2-5 % error, percentage points.", "",
         "| model | family | S1 off | S3 off | S1 on | S3 on | S3 on - S3 off [95% CI] |", "|---|---|---|---|---|---|---|"]
    for i, m in enumerate(models):
        L.append(f"| {m['label']} | {m['family']} | {point[f'{i}_off_S1']:.2f} | {point[f'{i}_off_S3']:.2f} | "
                 f"{point[f'{i}_on_S1']:.2f} | {point[f'{i}_on_S3']:.2f} | {cs(f'{i}_S3on-S3off')} |")
    L += ["", f"**Primary (S3 with thinking - S3 without, mean of {len(models)} models): {cs('all_S3on-S3off')}**", "",
          f"Models with the difference significantly below 0: {', '.join(neg) or 'none'}", "",
          f"**Pre-registered decision: {verdict}**", "", "Secondary:", ""]
    for f in fams:
        L.append(f"- {f} (mean of {len(fams[f])}): S3 on - S3 off {cs(f'fam_{f}_S3on-S3off')}")
    L += [f"- Agreement under thinking, S3 on - S1 on: {cs('all_S3on-S1on')}",
          f"- Own confidence, S1 on - S1 off: {cs('all_S1on-S1off')}",
          f"- S3 on against the better signal without thinking: {cs('all_S3on-bestoff')}", ""]
    for i, m in enumerate(models):
        L.append(f"- {m['label']}: S3 on - S1 on {cs(f'{i}_S3on-S1on')}; S1 on - S1 off {cs(f'{i}_S1on-S1off')}; "
                 f"S3 on - best off {cs(f'{i}_S3on-bestoff')}")
    L += ["", "## Descriptive (original wording, share of questions; answer status over all wordings)", "",
          "| model | right off → on | wrong off → on | I don't know off → on | cut by budget | answered without reasoning | reasoning tokens | minutes off / on |",
          "|---|---|---|---|---|---|---|---|"]
    for m in models:
        o, n = m["summary"]["off"], m["summary"]["on"]
        L.append(f"| {m['label']} | {o['right']:.1f} → {n['right']:.1f} % | {o['wrong']:.1f} → {n['wrong']:.1f} % | "
                 f"{o['idk']:.1f} → {n['idk']:.1f} % | {n['unfinished']:.1f} % | {n['direct']:.1f} % | "
                 f"{n['think_tokens']:.0f} | {o['minutes']:.0f} / {n['minutes']:.0f} |")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out + ".md", "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    with open(a.out + ".json", "w") as f:
        json.dump({"point": point, "ci95": {k: ci(k) for k in draws}, "verdict": verdict, "n_questions": len(qids),
                   "n_boot": a.n_boot, "seed": a.seed}, f, indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
