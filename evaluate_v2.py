"""Step 4: evaluate a model (base or base+adapter) on held-out questions in every wording.

Scoring follows the "penalise confident errors" idea: each answer is
correct (+1), abstained (0) or wrong (-penalty).

Reported per run (with 95% bootstrap CIs over questions):
  accuracy      share of answers containing a gold alias
  abstain       share of "I don't know."
  error         share of answers that are neither (= hallucinations)
  score         accuracy - penalty * error
  pc            paraphrase consistency PC@k: share of wordings agreeing with the majority answer
  flip          share of questions answered right in some wording and wrong in another
  precision     accuracy / (accuracy + error): how often a non-abstained answer is right
Also broken down by subject popularity (PopQA s_pop), where the long tail lives.

Example:
  CUDA_VISIBLE_DEVICES=0 python evaluate_v2.py --run_name base
  CUDA_VISIBLE_DEVICES=1 python evaluate_v2.py --run_name C_noether --adapter runs/C_noether/adapter
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import random

from common import (answer_key, clean_generation, generate, is_abstention, load_model,
                    matched_alias, read_jsonl, render_prompt, write_jsonl)

METRICS = ["accuracy", "abstain", "error", "score", "pc", "flip", "precision"]


def per_question(row, preds, penalty):
    correct = [matched_alias(p, row["answers"]) is not None for p in preds]
    abstain = [is_abstention(p) for p in preds]
    wrong = [not c and not a for c, a in zip(correct, abstain)]
    keys = [answer_key(p, row["answers"]) for p in preds]
    n = len(preds)
    return {
        "accuracy": sum(correct) / n,
        "abstain": sum(abstain) / n,
        "error": sum(wrong) / n,
        "score": (sum(correct) - penalty * sum(wrong)) / n,
        "pc": collections.Counter(keys).most_common(1)[0][1] / n,
        "flip": float(any(correct) and any(wrong)),
        "n_correct": sum(correct), "n_wrong": sum(wrong),
    }


def aggregate(qs: list[dict]) -> dict:
    out = {m: sum(q[m] for q in qs) / len(qs) for m in METRICS if m != "precision"}
    c, w = sum(q["n_correct"] for q in qs), sum(q["n_wrong"] for q in qs)
    out["precision"] = c / (c + w) if c + w else float("nan")
    return out


def bootstrap(qs, n_boot=1000, seed=0):
    rng = random.Random(seed)
    draws = collections.defaultdict(list)
    for _ in range(n_boot):
        agg = aggregate([qs[rng.randrange(len(qs))] for _ in qs])
        for m in METRICS:
            draws[m].append(agg[m])
    ci = {}
    for m, v in draws.items():
        v = sorted(x for x in v if not math.isnan(x))
        ci[m] = (v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]) if v else (float("nan"),) * 2
    return ci


def pop_bucket(pop):
    if pop is None:
        return None
    try:
        p = float(pop)
    except (TypeError, ValueError):
        return None
    if p < 100:
        return "a: <100"
    if p < 1000:
        return "b: 100-1k"
    if p < 10000:
        return "c: 1k-10k"
    return "d: >=10k"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--load_in_4bit", action="store_true")
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--data", default="data/test.jsonl")
    ap.add_argument("--out_root", default="results")
    ap.add_argument("--max_variants", type=int, default=5)
    ap.add_argument("--penalty", type=float, default=1.0)
    ap.add_argument("--batch_size", type=int, default=48)
    ap.add_argument("--max_new_tokens", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    rows = read_jsonl(args.data)
    if args.limit:
        rows = rows[: args.limit]
    model, tok = load_model(args.model, adapter=args.adapter, load_in_4bit=args.load_in_4bit)

    flat = [(i, q) for i, r in enumerate(rows)
            for q in ([r["question"]] + r["paraphrases"])[: args.max_variants]]
    raw = generate(model, tok, [render_prompt(tok, q) for _, q in flat],
                   batch_size=args.batch_size, max_new_tokens=args.max_new_tokens,
                   desc=f"eval {args.run_name}")
    by_row = collections.defaultdict(list)
    for (i, q), p in zip(flat, raw):
        by_row[i].append((q, clean_generation(p)))

    qs, records = [], []
    for i, r in enumerate(rows):
        preds = [p for _, p in by_row[i]]
        m = per_question(r, preds, args.penalty)
        m["bucket"] = pop_bucket(r.get("pop"))
        qs.append(m)
        records.append({"id": r["id"], "answers": r["answers"], "pop": r.get("pop"),
                        "outputs": [{"q": q, "pred": p} for q, p in by_row[i]], **m})

    out_dir = os.path.join(args.out_root, args.run_name)
    write_jsonl(os.path.join(out_dir, "per_question.jsonl"), records)
    agg, ci = aggregate(qs), bootstrap(qs)
    buckets = {}
    for b in sorted({q["bucket"] for q in qs if q["bucket"]}):
        sub = [q for q in qs if q["bucket"] == b]
        buckets[b] = {"n": len(sub), **aggregate(sub)}
    summary = {"run": args.run_name, "model": args.model, "adapter": args.adapter,
               "n_questions": len(qs), "n_answers": len(flat), "penalty": args.penalty,
               "metrics": agg, "ci95": ci, "by_popularity": buckets}
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n=== {args.run_name}: {len(qs)} questions x up to {args.max_variants} wordings ===")
    for mname in METRICS:
        lo, hi = ci[mname]
        print(f"  {mname:10s} {agg[mname]:.3f}  [{lo:.3f}, {hi:.3f}]")
    if buckets:
        print("  by subject popularity:   n     acc   abst  err   pc")
        for b, v in buckets.items():
            print(f"    {b:12s} {v['n']:6d}  {v['accuracy']:.3f} {v['abstain']:.3f} "
                  f"{v['error']:.3f} {v['pc']:.3f}")
    print(f"-> {out_dir}/summary.json")


if __name__ == "__main__":
    main()
