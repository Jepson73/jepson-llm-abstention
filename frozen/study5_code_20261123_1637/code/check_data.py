"""Validate a prepared data folder before spending GPU hours on it.

Checks: every line parses; required fields present and non-empty; ids unique within each
split; no id or subject shared between splits; at least --min_paraphrases per question;
row counts at least --min_frac of the targets. Exits 1 on any failure.

Example:
  python check_data.py data_full --targets train=8000,val=500,test=2000
"""
from __future__ import annotations

import argparse
import json
import os
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir")
    ap.add_argument("--targets", default="train=8000,val=500,test=2000")
    ap.add_argument("--min_frac", type=float, default=0.95)
    ap.add_argument("--min_paraphrases", type=int, default=2)
    args = ap.parse_args()

    targets = {k: int(v) for k, v in (t.split("=") for t in args.targets.split(","))}
    errors, ids, subjects = [], {}, {}
    for split, target in targets.items():
        path = os.path.join(args.data_dir, f"{split}.jsonl")
        if not os.path.exists(path):
            errors.append(f"{split}: missing {path}")
            continue
        seen, subj = set(), set()
        with open(path, encoding="utf-8") as f:
            for n, line in enumerate(f, 1):
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    errors.append(f"{split}: line {n} is not valid JSON (partial write?)")
                    continue
                rid = r.get("id")
                if not rid or not str(r.get("question", "")).strip():
                    errors.append(f"{split}: line {n} has empty id or question")
                if not [a for a in r.get("answers", []) if str(a).strip()]:
                    errors.append(f"{split}: id {rid} has no answers")
                paras = [p for p in r.get("paraphrases", []) if str(p).strip()]
                if len(paras) < args.min_paraphrases:
                    errors.append(f"{split}: id {rid} has {len(paras)} paraphrases")
                if rid in seen:
                    errors.append(f"{split}: duplicate id {rid}")
                seen.add(rid)
                if r.get("subject"):
                    subj.add(r["subject"])
        ids[split], subjects[split] = seen, subj
        ok = len(seen) >= args.min_frac * target
        print(f"[check] {split}: {len(seen)} questions (target {target}) {'ok' if ok else 'TOO FEW'}")
        if not ok:
            errors.append(f"{split}: only {len(seen)} of {target} questions")

    splits = list(ids)
    for i, a in enumerate(splits):
        for b in splits[i + 1:]:
            if ids[a] & ids[b]:
                errors.append(f"{len(ids[a] & ids[b])} ids shared between {a} and {b}")
            if subjects[a] & subjects[b]:
                errors.append(f"{len(subjects[a] & subjects[b])} subjects shared between {a} and {b}")

    if errors:
        print(f"[check] FAILED with {len(errors)} problem(s); first ones:")
        for e in errors[:15]:
            print("   ", e)
        sys.exit(1)
    print("[check] all data checks passed")


if __name__ == "__main__":
    main()
