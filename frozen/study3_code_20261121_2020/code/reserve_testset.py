"""Reserve fresh confirmation questions for v3, untouched by v2 and by v3 development.

For each dataset it reconstructs every question v2's prepare_data.py *looked at* (all candidates,
including ones its filters rejected), checks that every question in v2's data files is among
them, and then draws a reserve from the remaining questions of the TEST bucket only (same
subject-hash split as v2), so no subject in the reserve appears in v2's train or val data
(EntityQuestions; TriviaQA has no subject field and is split by question id).

Output (read-only): reserved/<ds>_reserved.jsonl + reserved/MANIFEST.md + reserved/SHA256SUMS,
and a generated section appended to README.md.

Rule: the reserve is opened only for a pre-registered confirmation run, never for development.

Example (in ~/noetherv3, v3 environment)
  python reserve_testset.py --n 4000
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import tempfile
import zipfile
from datetime import datetime

from prepare_data import load_entityquestions, load_triviaqa, split_of

V2 = os.path.expanduser("~/noether")
# v2 settings (prepare_data defaults and the caps used in the full / generalisation runs)
SEED, TEST_PCT, VAL_PCT = 0, 20, 5
CAPS = {"train": 8000, "val": 500, "test": 2000}


def v2_candidates(rows):
    """Exactly the candidate lists v2's prepare_data.main built (shuffle, split, oversample cap)."""
    rows = list(rows)
    random.Random(SEED).shuffle(rows)
    by_split = {"train": [], "val": [], "test": []}
    for r in rows:
        if r["answers"]:
            by_split[split_of(r["subject"] or r["id"], TEST_PCT, VAL_PCT)].append(r)
    cand = set()
    for s in by_split:
        cand |= {r["id"] for r in by_split[s][: int(CAPS[s] * 1.3) + 50]}
    return by_split, cand


def ids_in(path):
    with open(path, encoding="utf-8") as f:
        return {json.loads(l)["id"] for l in f if l.strip()}


def reserve(name, rows, v2_dir, n, out_dir, rng_seed):
    by_split, cand = v2_candidates(rows)
    used = set()
    for s in ["train", "val", "test"]:
        p = os.path.join(v2_dir, f"{s}.jsonl")
        if os.path.exists(p):
            used |= ids_in(p)
    missing = used - cand
    if missing:
        raise SystemExit(f"[reserve] {name}: {len(missing)} v2 questions are not among the reconstructed "
                         f"candidates - reconstruction does not match v2, refusing to reserve")
    pool = [r for r in by_split["test"] if r["id"] not in cand]
    train_val_subjects = {r["subject"] for s in ("train", "val") for r in by_split[s] if r["subject"]}
    leak = [r for r in pool if r["subject"] and r["subject"] in train_val_subjects]
    if leak:
        raise SystemExit(f"[reserve] {name}: {len(leak)} pool questions share a subject with train/val")
    random.Random(rng_seed).shuffle(pool)
    chosen = pool[:n]
    path = os.path.join(out_dir, f"{name}_reserved.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for r in chosen:
            f.write(json.dumps({k: r.get(k) for k in ("id", "question", "answers", "subject", "prop", "pop")},
                               ensure_ascii=False) + "\n")
    assert not ({r["id"] for r in chosen} & (cand | used))
    return {"dataset": name, "total_rows": len(rows), "test_bucket": len(by_split["test"]),
            "v2_candidates": len(cand), "v2_used": len(used), "pool_after_exclusion": len(pool),
            "reserved": len(chosen), "file": path}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4000, help="questions to reserve per dataset")
    ap.add_argument("--datasets", default="eq,tqa")
    ap.add_argument("--eq_zip", default="data/sources/entityquestions/dataset.zip")
    ap.add_argument("--v2", default=V2)
    ap.add_argument("--out", default="reserved")
    ap.add_argument("--rng_seed", type=int, default=2026)
    ap.add_argument("--readme", default="README.md")
    args = ap.parse_args()

    if os.path.exists(args.out):
        raise SystemExit(f"[reserve] {args.out}/ exists; a reserve is made once and never redrawn")
    final_out = args.out
    args.out = final_out + ".tmp"               # written here, renamed only when everything succeeded
    if os.path.exists(args.out):
        import shutil
        shutil.rmtree(args.out)
    os.makedirs(args.out)
    stats = []
    for ds in args.datasets.split(","):
        if ds == "eq":
            with tempfile.TemporaryDirectory() as tmp:
                zipfile.ZipFile(args.eq_zip).extractall(tmp)
                rows = load_entityquestions(os.path.join(tmp, "dataset"))
            stats.append(reserve("eq", rows, os.path.join(args.v2, "data_eq"), args.n, args.out, args.rng_seed))
        elif ds == "tqa":
            stats.append(reserve("tqa", load_triviaqa(), os.path.join(args.v2, "data_tqa"), args.n, args.out,
                                 args.rng_seed))
        else:
            raise SystemExit(f"unknown dataset {ds}")
        s = stats[-1]
        print(f"[reserve] {s['dataset']}: {s['reserved']} reserved from {s['pool_after_exclusion']} untouched "
              f"test-bucket questions (v2 looked at {s['v2_candidates']}, used {s['v2_used']})")

    sums = []
    for s in stats:
        h = hashlib.sha256(open(s["file"], "rb").read()).hexdigest()
        s["sha256"] = h
        sums.append(f"{h}  {os.path.basename(s['file'])}")
    with open(os.path.join(args.out, "SHA256SUMS"), "w") as f:
        f.write("\n".join(sums) + "\n")
    when = datetime.now().isoformat(timespec="seconds")
    table = ["| dataset | rows in source | test bucket | looked at by v2 | untouched pool | reserved | SHA256 |",
             "|---|---|---|---|---|---|---|"]
    for s in stats:
        table.append(f"| {s['dataset']} | {s['total_rows']} | {s['test_bucket']} | {s['v2_candidates']} | "
                     f"{s['pool_after_exclusion']} | {s['reserved']} | `{s['sha256']}` |")
    manifest = [f"# Reserved confirmation questions (created {when})", "",
                f"Method: `reserve_testset.py` (seed {args.rng_seed}). v2's candidate selection "
                f"(seed {SEED}, test {TEST_PCT} % / val {VAL_PCT} %, caps {CAPS}, x1.3 + 50 oversampling) was "
                "reconstructed and checked to contain every question in v2's data files; everything v2 looked "
                "at is excluded. Reserve drawn from the test bucket only (no subject shared with v2 train/val "
                "for EntityQuestions).", ""] + table
    with open(os.path.join(args.out, "MANIFEST.md"), "w") as f:
        f.write("\n".join(manifest) + "\n")
    for f in os.listdir(args.out):
        os.chmod(os.path.join(args.out, f), 0o444)
    os.rename(args.out, final_out)
    os.chmod(final_out, 0o555)
    for s in stats:
        s["file"] = s["file"].replace(args.out, final_out, 1)

    section = ["", "## Reserved confirmation set (generated by reserve_testset.py)", "",
               f"Created {when}. Files in `{final_out}/` (read-only, `reserved/SHA256SUMS`).", ""] + table + [
               "", "- **Rule:** the reserve is opened only by a pre-registered confirmation run, never during "
               "development, screening or tuning. Any other access is a deviation and must be reported.",
               "- It contains questions and answers only; paraphrases are generated by the confirmation run itself.",
               "- PopQA has no usable reserve: v2 looked at nearly its whole test bucket. PopQA can be used for "
               "development, not for v3 confirmation.", ""]
    with open(args.readme, "a", encoding="utf-8") as f:
        f.write("\n".join(section))
    print(f"[reserve] wrote {final_out}/ and appended the reserve section to {args.readme}")


if __name__ == "__main__":
    main()
