"""Report for pilot 7 (exploratory): single-answer confidence (S1) after stricter knowledge labels, compared with
the standard model's single answer and with its five-wording agreement (S3). Paired question bootstrap, 1,000 draws."""
import argparse, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from agreement_analysis import LEVELS, load  # noqa: E402  (v2 code, unchanged)
from curve_eval import acc_at_errors, curve  # noqa: E402

V = ["std", "k80", "k100", "std_small"]


def band(q, ids, s):
    pts = curve([{"idk_logp": -q[i][s]["conf"], "correct": q[i][s]["correct"], "forced_abstain": q[i][s]["forced_abstain"]} for i in ids])
    return 100 * sum(acc_at_errors(pts, LEVELS)) / len(LEVELS)


ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
data = {v: load(f"results/p7_{v}_test") for v in V if os.path.exists(f"results/p7_{v}_test/curve_items.jsonl")}
ids = sorted(set.intersection(*[set(d) for d in data.values()]))
point = {f"{v}_{s}": band(data[v], ids, s) for v in data for s in ("S1", "S3")}
rng, draws = random.Random(0), {}
for _ in range(1000):
    smp = [ids[rng.randrange(len(ids))] for _ in ids]
    b = {f"{v}_{s}": band(data[v], smp, s) for v in data for s in ("S1", "S3")}
    for v in data:
        if v == "std":
            continue
        for k, val in ((f"{v}_S1-std_S1", b[f"{v}_S1"] - b["std_S1"]), (f"{v}_S1-std_S3", b[f"{v}_S1"] - b["std_S3"])):
            draws.setdefault(k, []).append(val)
ci = lambda k: (sorted(draws[k])[25], sorted(draws[k])[974])
L = ["# PILOT 7: stricter knowledge labels, can one answer do what five wordings did?", "",
     f"Exploratory. Qwen3-1.7B, abstention training B, seed 0; v2 EntityQuestions test questions ({len(ids)}). "
     "Accuracy at 2-5 % error.", "", "| variant | S1 (one call) | S3 (five calls) | wrong / right / I don't know (greedy) | training rows |",
     "|---|---|---|---|---|"]
for v in data:
    g = json.load(open(f"results/p7_{v}_greedy/summary.json"))["metrics"] if os.path.exists(f"results/p7_{v}_greedy/summary.json") else None
    gs = f"{g['error'] * 100:.1f} / {g['accuracy'] * 100:.1f} / {g['abstain'] * 100:.1f} %" if g else "n/a"
    log = f"logs/pilot7/train_{v}.log"
    bal = next((l.strip() for l in open(log) if "balanced" in l), "") if os.path.exists(log) else ""
    L.append(f"| {v} | {point[f'{v}_S1']:.2f} | {point[f'{v}_S3']:.2f} | {gs} | {bal.replace('[train] balanced: ', '')} |")
L += ["", "Differences (95 % paired bootstrap):", ""]
for k in draws:
    L.append(f"- {k.replace('-', ' minus ')}: {point[k.split('-')[0]] - point[k.split('-')[1]]:+.2f} [{ci(k)[0]:+.2f}, {ci(k)[1]:+.2f}]")
L += ["", "Reading: a stricter label helps if S1 rises above std's S1; it replaces agreement if it reaches std's S3."]
open(args_out := a.out + ".md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
