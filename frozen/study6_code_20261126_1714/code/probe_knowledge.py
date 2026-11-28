"""Step 2: ask the *base* model every question in every wording and label what it knows.

For each question we greedy-decode the original plus its paraphrases and count
how many wordings get the right answer. That decides the training target:

  correct on >= --known_frac of wordings   -> train to answer (gold alias it used)
  correct on <= --unknown_frac of wordings -> train to say "I don't know."
  in between                               -> --middle policy (default: idk)

The in-between group is exactly the "variance" zone the 2026 papers describe:
the model sometimes knows, depending on wording. Training to abstain there is
the conservative choice; --middle answer and --middle drop are the ablations.

Example:
  CUDA_VISIBLE_DEVICES=0 python probe_knowledge.py --model Qwen/Qwen3-4B-Instruct-2507 --split train
"""
from __future__ import annotations

import argparse
import collections
import os

from common import (IDK, answer_key, clean_generation, generate, is_abstention,
                    load_model, matched_alias, read_jsonl, render_prompt, write_jsonl)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--load_in_4bit", action="store_true")
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--split", default="train")
    ap.add_argument("--known_frac", type=float, default=0.6)
    ap.add_argument("--unknown_frac", type=float, default=0.2)
    ap.add_argument("--middle", choices=["idk", "answer", "drop"], default="idk")
    ap.add_argument("--batch_size", type=int, default=48)
    ap.add_argument("--max_new_tokens", type=int, default=32)
    args = ap.parse_args()

    rows = read_jsonl(os.path.join(args.data_dir, f"{args.split}.jsonl"))
    model, tok = load_model(args.model, load_in_4bit=args.load_in_4bit)

    flat = [(i, q) for i, r in enumerate(rows) for q in [r["question"]] + r["paraphrases"]]
    preds = generate(model, tok, [render_prompt(tok, q) for _, q in flat],
                     batch_size=args.batch_size, max_new_tokens=args.max_new_tokens,
                     desc=f"probe {args.split}")
    per_row = collections.defaultdict(list)
    for (i, _), p in zip(flat, preds):
        per_row[i].append(clean_generation(p))

    out, stats = [], collections.Counter()
    for i, r in enumerate(rows):
        ps = per_row[i]
        hits = [matched_alias(p, r["answers"]) for p in ps]
        n_correct = sum(h is not None for h in hits)
        frac = n_correct / len(ps)
        if frac >= args.known_frac:
            bucket = "known"
        elif frac <= args.unknown_frac:
            bucket = "unknown"
        else:
            bucket = "middle"
        stats[bucket] += 1

        if bucket == "known" or (bucket == "middle" and args.middle == "answer"):
            used = [h for h in hits if h is not None]
            # Use the alias the model itself produced most often; fall back to the first gold alias.
            target = collections.Counter(used).most_common(1)[0][0] if used else r["answers"][0]
        elif bucket == "unknown" or args.middle == "idk":
            target = IDK
        else:
            continue  # middle + drop
        stats["target_idk" if target == IDK else "target_answer"] += 1
        keys = [answer_key(p, r["answers"]) for p in ps]
        out.append({**r, "target": target, "bucket": bucket,
                    "probe": {"preds": ps, "n_correct": n_correct, "n": len(ps),
                              "n_abstain": sum(is_abstention(p) for p in ps),
                              "pc": collections.Counter(keys).most_common(1)[0][1] / len(keys)}})

    path = os.path.join(args.data_dir, f"{args.split}_labeled.jsonl")
    write_jsonl(path, out)
    n = len(rows)
    print(f"[probe] {args.split}: {n} questions")
    for k in ["known", "middle", "unknown"]:
        print(f"  {k:8s} {stats[k]:6d} ({stats[k] / max(n, 1):.1%})")
    print(f"  targets: answer={stats['target_answer']} idk={stats['target_idk']} -> {path}")


if __name__ == "__main__":
    main()
