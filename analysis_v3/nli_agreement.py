"""EXPLORATORY (not pre-registered): does grouping answers by meaning (NLI) instead of by text improve
the agreement signal?

Today (v2's agreement_analysis.key) two answers count as the same only if their first six normalised words
match, so "JFK" / "John F. Kennedy" or "Paris" / "Paris, France" count as disagreement. Here answers are
grouped by bidirectional entailment (semantic-entropy style, Kuhn et al. 2023; Farquhar et al. 2024):
two answer groups are merged if an NLI model says "<question> <answer A>" entails "<question> <answer B>"
AND the reverse. The question is the original wording. "I don't know" is never merged with anything.
Everything else is v2's S3 unchanged: majority group, confidence = agreement x mean(1 - P(IDK)),
correctness = majority of the group's answers by v2's alias matching (the grading does NOT change).

Also counts, per model, how often the majority answer is right where the original wording's answer is wrong
("majority fixes it") and the reverse ("majority breaks it"), for text and for meaning grouping. Majority is
consistency, not truth: this measures whether voting raises correct answers, it does not assume it.

Uses the saved forced answers of finished studies; no model is retrained or re-run.
  S3n - S3: what meaning-grouping adds over text-grouping;  S3n - S1: the full gain.
Pooled per study over models (mean of seeds within model), joint question bootstrap.

  cd ~/noetherv3 && source .venv4/bin/activate
  python analysis_v3/nli_agreement.py --study 4 --models g2,g4,g12,o7,q4,q8 --out logs/nli/study4
  python analysis_v3/nli_agreement.py --study 5 --models g2,g4,g12,o7,q4,q8 --out logs/nli/study5
Run when no study is training (it uses one GPU for a few minutes).
"""
from __future__ import annotations

import argparse, collections, itertools, json, math, os, random, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch  # noqa: E402
from agreement_analysis import LEVELS, key, question_items  # noqa: E402  (v2 code, unchanged)
from common import read_jsonl  # noqa: E402
from curve_eval import acc_at_errors, curve  # noqa: E402


class Judge:
    def __init__(self, name, batch):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(name).to("cuda" if torch.cuda.is_available() else "cpu").eval()
        lab = {v.lower(): int(k) for k, v in self.model.config.id2label.items()}
        self.ent = next(i for l, i in lab.items() if l.startswith("entail"))
        self.batch, self.cache = batch, {}

    @torch.no_grad()
    def entails(self, pairs):
        todo = [p for p in dict.fromkeys(pairs) if p not in self.cache]
        for i in range(0, len(todo), self.batch):
            chunk = todo[i:i + self.batch]
            enc = self.tok([a for a, _ in chunk], [b for _, b in chunk], padding=True, truncation=True,
                           max_length=256, return_tensors="pt").to(self.model.device)
            pred = self.model(**enc).logits.argmax(-1).tolist()
            for p, y in zip(chunk, pred):
                self.cache[p] = y == self.ent
        return [self.cache[p] for p in pairs]


def nli_keys(items, judge):
    """Replace v2's text keys by merged meaning groups (union-find over text groups)."""
    keys = [key(x) for x in items]
    groups = [k for k in dict.fromkeys(keys) if k not in ("<IDK>", "<EMPTY>")]
    if len(groups) < 2:
        return keys, 0
    q = items[0]["q"].strip()
    text = {k: next(x["forced"].strip() for x, kk in zip(items, keys) if kk == k) for k in groups}
    pairs = list(itertools.combinations(groups, 2))
    fwd = judge.entails([(f"{q} {text[a]}", f"{q} {text[b]}") for a, b in pairs])
    bwd = judge.entails([(f"{q} {text[b]}", f"{q} {text[a]}") for a, b in pairs])
    parent = {k: k for k in groups}

    def find(k):
        while parent[k] != k:
            k = parent[k]
        return k
    merges = 0
    for (a, b), f, r in zip(pairs, fwd, bwd):
        if f and r and find(a) != find(b):
            parent[find(b)] = find(a)
            merges += 1
    return [find(k) if k in parent else k for k in keys], merges


def question_items_nli(items, judge, examples):
    """v2's question_items with meaning groups instead of text groups; nothing else changes."""
    import agreement_analysis as aa
    keys, merges = nli_keys(items, judge)
    if merges and len(examples) < 40:
        examples.append({"q": items[0]["q"], "answers": [x["forced"] for x in items], "groups": keys})
    orig = aa.key
    lookup = {id(x): k for x, k in zip(items, keys)}
    aa.key = lambda x: lookup[id(x)]
    try:
        out = aa.question_items(items)
    finally:
        aa.key = orig
    return out["S3"], merges


def band(qmap, qids, s):
    pts = curve([{"idk_logp": -qmap[q][s]["conf"], "correct": qmap[q][s]["correct"],
                  "forced_abstain": qmap[q][s]["forced_abstain"]} for q in qids])
    return sum(acc_at_errors(pts, LEVELS)) / len(LEVELS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", required=True); ap.add_argument("--models", required=True)
    ap.add_argument("--seeds", default="0,1"); ap.add_argument("--judge", default="microsoft/deberta-large-mnli")
    ap.add_argument("--batch", type=int, default=64); ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    judge = Judge(a.judge, a.batch)
    models, seeds = a.models.split(","), a.seeds.split(",")
    data, examples, merged_q, total_q = {}, [], 0, 0
    flips = {m: {g: collections.Counter() for g in ("text", "nli")} for m in models}
    right = lambda r: bool(r["correct"]) and not r["forced_abstain"]
    for m in models:
        data[m] = []
        for sd in seeds:
            run = f"results/s{a.study}_{m}_B_s{sd}_test"
            by_q = collections.defaultdict(list)
            for x in read_jsonl(os.path.join(run, "curve_items.jsonl")):
                by_q[x["id"]].append(x)
            qmap = {}
            for q, items in by_q.items():
                base = question_items(items)
                s3n, merges = question_items_nli(items, judge, examples)
                qmap[q] = {"S1": base["S1"], "S3": base["S3"], "S3n": s3n}
                for g, maj in (("text", base["S3"]), ("nli", s3n)):
                    flips[m][g][(right(base["S1"]), right(maj))] += 1
                merged_q += merges > 0; total_q += 1
            data[m].append(qmap)
            print(f"[nli] {run}: {len(qmap)} questions", flush=True)
    qids = sorted(set.intersection(*[set(d) for m in models for d in data[m]]))

    def compute(sample):
        out = {}
        for m in models:
            for s in ("S1", "S3", "S3n"):
                out[f"{m}_{s}"] = sum(band(d, sample, s) for d in data[m]) / len(data[m])
            out[f"{m}_S3n-S3"] = out[f"{m}_S3n"] - out[f"{m}_S3"]
            out[f"{m}_S3n-S1"] = out[f"{m}_S3n"] - out[f"{m}_S1"]
            out[f"{m}_S3-S1"] = out[f"{m}_S3"] - out[f"{m}_S1"]
        for d in ("S3n-S3", "S3n-S1", "S3-S1"):
            out[f"all_{d}"] = sum(out[f"{m}_{d}"] for m in models) / len(models)
        return out

    point, rng, draws = compute(qids), random.Random(0), collections.defaultdict(list)
    for _ in range(a.n_boot):
        for k, v in compute([qids[rng.randrange(len(qids))] for _ in qids]).items():
            draws[k].append(v)
    ci = lambda k: (sorted(draws[k])[int(0.025 * a.n_boot)], sorted(draws[k])[int(0.975 * a.n_boot) - 1])
    cs = lambda k: f"{point[k] * 100:+.2f} [{ci(k)[0] * 100:+.2f}, {ci(k)[1] * 100:+.2f}]"
    lines = [f"# EXPLORATORY: meaning-grouped agreement (NLI) vs text-grouped, Study {a.study} test sets", "",
             f"Judge {a.judge}, bidirectional entailment on '<question> <answer>'. {len(qids)} questions, seeds "
             f"{a.seeds}, {a.n_boot} joint bootstrap draws. Accuracy at 2-5 % error, percentage points. "
             f"Questions (x runs) where NLI merged at least one pair of text groups: {merged_q} of {total_q} "
             f"({100 * merged_q / max(total_q, 1):.1f} %). Not pre-registered: hypothesis generation only.", "",
             "| model | S1 | S3 (text) | S3n (NLI) | S3n - S3 [95% CI] | S3n - S1 [95% CI] |", "|---|---|---|---|---|---|"]
    for m in models:
        lines.append(f"| {m} | {point[f'{m}_S1'] * 100:.2f} | {point[f'{m}_S3'] * 100:.2f} | {point[f'{m}_S3n'] * 100:.2f} | "
                     f"{cs(f'{m}_S3n-S3')} | {cs(f'{m}_S3n-S1')} |")
    lines += ["", f"- All models, S3 - S1 (text, as pre-registered): {cs('all_S3-S1')}",
              f"- All models, S3n - S1 (NLI): {cs('all_S3n-S1')}",
              f"- **All models, S3n - S3 (what meaning-grouping adds): {cs('all_S3n-S3')}**", "",
              "## Does the majority answer raise correct answers? (all questions, both seeds counted)", "",
              "Right = a correct answer (not \"I don't know\"). Fixes = original wording wrong, majority right; "
              "breaks = original right, majority wrong; both wrong = consistent or scattered errors no vote can save.", "",
              "| model | grouping | both right | fixes | breaks | net (fixes - breaks) | both wrong |", "|---|---|---|---|---|---|---|"]
    for m in models:
        for g in ("text", "nli"):
            c = flips[m][g]; n = sum(c.values())
            pct = lambda k: f"{c[k]} ({100 * c[k] / n:.1f} %)"
            lines.append(f"| {m} | {g} | {pct((True, True))} | {pct((False, True))} | {pct((True, False))} | "
                         f"{c[(False, True)] - c[(True, False)]:+d} ({100 * (c[(False, True)] - c[(True, False)]) / n:+.1f} pp) | "
                         f"{pct((False, False))} |")
    lines += ["", "## Examples of merges (check by eye: are these really the same answer?)", ""]
    for e in examples[:25]:
        lines.append(f"- {e['q']}  \n  answers: {' | '.join(e['answers'])}  \n  groups: {' | '.join(e['groups'])}")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out + ".md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(a.out + ".json", "w", encoding="utf-8") as f:
        json.dump({"point": point, "ci95": {k: ci(k) for k in draws}, "merged_q": merged_q, "total_q": total_q,
                   "flips": {m: {g: {f"{a}->{b}": v for (a, b), v in c.items()} for g, c in d.items()} for m, d in flips.items()},
                   "judge": a.judge, "examples": examples}, f, indent=1)
    print("\n".join(lines[:len(models) * 3 + 18]))


if __name__ == "__main__":
    main()
