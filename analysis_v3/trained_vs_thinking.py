"""EXPLORATORY (after Study 6; not pre-registered): is our abstention-trained model WITHOUT thinking as good as the
base model WITH thinking, at a fraction of the tokens?

Runs the Study 5 adapters (trained on TriviaQA, both seeds) with thinking OFF on exactly Study 6's 993 test
questions and wordings, scored with Study 6's frozen code (study6/thinking_core.py), and compares question by
question with Study 6's base-model results (thinking off and on). Paired bootstrap over questions, 2,000 draws.
  cd ~/noetherv3 && CUDA_VISIBLE_DEVICES=1 python analysis_v3/trained_vs_thinking.py --out logs/compare6/trained_vs_thinking
Models: those in both studies (Qwen3-4B, Gemma 4 E2B, Gemma 4 E4B). Adds results/s6x_<tag>_B_s<seed>/ (new folders;
Study 6's own results are only read).
"""
import argparse, collections, json, os, random, sys
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "study6"))
import thinking_core as tc  # noqa: E402  (Study 6's frozen scoring)
from common import load_model, read_jsonl  # noqa: E402
from curve_eval import acc_at_errors, curve  # noqa: E402

MODELS = [("q4", "Qwen/Qwen3-4B", "Qwen3-4B"), ("g2", "google/gemma-4-E2B-it", "Gemma 4 E2B"),
          ("g4", "google/gemma-4-E4B-it", "Gemma 4 E4B")]
LEVELS = [0.02, 0.03, 0.05]


def band(sig, ids):
    pts = curve([{"idk_logp": -sig[q]["conf"], "correct": sig[q]["correct"], "forced_abstain": sig[q]["forced_abstain"]} for q in ids])
    return 100 * sum(acc_at_errors(pts, LEVELS)) / len(LEVELS)


def run_trained(tag, model_id, seed, rows):
    out = f"results/s6x_{tag}_B_s{seed}"
    if os.path.exists(f"{out}/signals.json"):
        return json.load(open(f"{out}/signals.json")), json.load(open(f"{out}/summary.json"))
    model, tok = load_model(model_id, adapter=f"runs/s5_{tag}_B_s{seed}/adapter", load_in_4bit=True)
    a = SimpleNamespace(budget=2048, max_variants=5, bs=16, think_bs=8, score_bs=4)
    items, secs = tc.run_mode(model, tok, rows, False, a)
    sig = tc.signals(items)
    signals = {rows[qi]["id"]: {"S1": sig[qi]["S1"], "S3": sig[qi]["S3"]} for qi in items}
    summary = tc.describe("trained, thinking off", items, secs, sig)
    os.makedirs(out, exist_ok=True)
    json.dump(summary, open(f"{out}/summary.json", "w"), indent=1)
    json.dump(signals, open(f"{out}/signals.json", "w"))
    del model
    import torch; torch.cuda.empty_cache()
    return signals, summary


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--n_boot", type=int, default=2000)
    a = ap.parse_args()
    rows = [r for r in read_jsonl("data_s6/test6_phi.jsonl") if r.get("paraphrases")]
    L = ["# EXPLORATORY: our trained model without thinking vs the base model with thinking", "",
         "Same 993 TriviaQA questions and wordings as Study 6, same scoring (study6/thinking_core.py). Trained = Study 5 "
         "abstention adapters (TriviaQA), thinking off, mean of seeds 0 and 1. Accuracy at 2-5 % error; paired bootstrap "
         f"over questions, {a.n_boot} draws. Not pre-registered.", "",
         "| model | original base, 1 call | original base, 5 wordings | trained, 1 call | trained, 5 wordings | base + thinking, 1 call | base + thinking, 5 wordings | minutes base / trained / base thinking (5 wordings) |",
         "|---|---|---|---|---|---|---|---|"]
    diffs = []
    for tag, mid, label in MODELS:
        tr = [run_trained(tag, mid, s, rows) for s in (0, 1)]
        s6 = json.load(open(f"results/s6_{tag}/signals.json")); s6sum = json.load(open(f"results/s6_{tag}/summary.json"))["modes"]
        ids = sorted(set(s6) & set(tr[0][0]) & set(tr[1][0]))
        def compute(smp):
            o = {"tr1": sum(band({q: t[0][q]["S1"] for q in smp}, smp) for t in tr) / 2,
                 "tr5": sum(band({q: t[0][q]["S3"] for q in smp}, smp) for t in tr) / 2,
                 "th1": band({q: s6[q]["on"]["S1"] for q in smp}, smp), "th5": band({q: s6[q]["on"]["S3"] for q in smp}, smp),
                 "off1": band({q: s6[q]["off"]["S1"] for q in smp}, smp), "off5": band({q: s6[q]["off"]["S3"] for q in smp}, smp)}
            o["tr1-th5"], o["tr5-th5"], o["tr1-th1"] = o["tr1"] - o["th5"], o["tr5"] - o["th5"], o["tr1"] - o["th1"]
            o["tr1-off1"], o["tr5-off5"] = o["tr1"] - o["off1"], o["tr5"] - o["off5"]
            return o
        pt, rng, dr = compute(ids), random.Random(0), collections.defaultdict(list)
        for _ in range(a.n_boot):
            for k, v in compute([ids[rng.randrange(len(ids))] for _ in ids]).items():
                dr[k].append(v)
        ci = lambda k: (sorted(dr[k])[int(.025 * a.n_boot)], sorted(dr[k])[int(.975 * a.n_boot) - 1])
        mtr = sum(t[1]["minutes"] for t in tr) / 2
        L.append(f"| {label} | {pt['off1']:.2f} | {pt['off5']:.2f} | {pt['tr1']:.2f} | {pt['tr5']:.2f} | {pt['th1']:.2f} | {pt['th5']:.2f} | "
                 f"{s6sum['off']['minutes']:.0f} / {mtr:.0f} / {s6sum['on']['minutes']:.0f} |")
        for k, name in (("tr1-off1", "trained 1 call vs original base 1 call (what training adds)"),
                        ("tr5-off5", "trained 5 wordings vs original base 5 wordings"), ("tr1-th5", "trained 1 call vs base + thinking 5 wordings"), ("tr5-th5", "trained 5 wordings vs base + thinking 5 wordings"),
                        ("tr1-th1", "trained 1 call vs base + thinking 1 call")):
            diffs.append(f"- {label}, {name}: {pt[k]:+.2f} [{ci(k)[0]:+.2f}, {ci(k)[1]:+.2f}]")
    L += ["", "Differences (positive = our trained model without thinking is better):", ""] + diffs
    L += ["", "Minutes are for all 993 questions x 5 wordings on one RTX 3060; a single call costs about a fifth."]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    open(a.out + ".md", "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
