"""Draw a second EntityQuestions reserve for v3 Study 3, disjoint from everything used so far.

Reconstructs exactly the pool reserve_testset.py drew from (v2's candidate selection excluded, test
bucket only, shuffled with the same seed), verifies that the first 4,000 questions of that pool are
reserved/eq_reserved.jsonl in the same order, and takes the NEXT questions of the same pool:

  reserved2/eq_probe_train.jsonl  3,000   (probe fitting: development data)
  reserved2/eq_probe_val.jsonl      500   (probe layer / ridge choice: development data)
  reserved2/eq_test3.jsonl        2,000   (confirmatory test, opened once)

Written atomically and read-only, with SHA256SUMS and MANIFEST.md. Never redrawn.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import sys
import tempfile
import zipfile
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from prepare_data import load_entityquestions  # noqa: E402  (v2 code, unchanged)
from reserve_testset import V2, v2_candidates, ids_in  # noqa: E402  (v3 reserve code, unchanged)

SEED = 2026                      # reserve_testset.py's --rng_seed default
FIRST = 4000                     # size of the first reserve
PARTS = [("eq_probe_train", 3000), ("eq_probe_val", 500), ("eq_test3", 2000)]
OUT = "reserved2"


def main():
    if os.path.exists(OUT):
        raise SystemExit(f"[reserve2] {OUT}/ exists; a reserve is made once and never redrawn")
    with tempfile.TemporaryDirectory() as tmp:
        zipfile.ZipFile("data/sources/entityquestions/dataset.zip").extractall(tmp)
        rows = load_entityquestions(os.path.join(tmp, "dataset"))
    by_split, cand = v2_candidates(rows)
    used = set()
    for s in ["train", "val", "test"]:
        p = os.path.join(V2, "data_eq", f"{s}.jsonl")
        if os.path.exists(p):
            used |= ids_in(p)
    if used - cand:
        raise SystemExit("[reserve2] reconstruction does not contain all v2 questions, refusing")
    pool = [r for r in by_split["test"] if r["id"] not in cand]
    random.Random(SEED).shuffle(pool)

    with open("reserved/eq_reserved.jsonl", encoding="utf-8") as f:
        first = [json.loads(l)["id"] for l in f if l.strip()]
    if [r["id"] for r in pool[:FIRST]] != first:
        raise SystemExit("[reserve2] pool[:4000] does not reproduce reserved/eq_reserved.jsonl, refusing")
    need = sum(n for _, n in PARTS)
    if len(pool) < FIRST + need:
        raise SystemExit(f"[reserve2] pool has {len(pool)} questions, need {FIRST + need}")
    train_val_subjects = {r["subject"] for s in ("train", "val") for r in by_split[s] if r["subject"]}

    tmp_out = OUT + ".tmp"
    shutil.rmtree(tmp_out, ignore_errors=True)
    os.makedirs(tmp_out)
    start, sums, table = FIRST, [], []
    taken = set(first) | cand | used
    for name, n in PARTS:
        chunk = pool[start:start + n]
        start += n
        assert not ({r["id"] for r in chunk} & taken), "overlap with earlier questions"
        assert not [r for r in chunk if r["subject"] in train_val_subjects], "subject shared with v2 train/val"
        taken |= {r["id"] for r in chunk}
        path = os.path.join(tmp_out, f"{name}.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for r in chunk:
                f.write(json.dumps({k: r.get(k) for k in ("id", "question", "answers", "subject", "prop", "pop")},
                                   ensure_ascii=False) + "\n")
        h = hashlib.sha256(open(path, "rb").read()).hexdigest()
        sums.append(f"{h}  {name}.jsonl")
        table.append(f"| {name} | {n} | pool[{start - n}:{start}] | `{h}` |")
    with open(os.path.join(tmp_out, "SHA256SUMS"), "w") as f:
        f.write("\n".join(sums) + "\n")
    with open(os.path.join(tmp_out, "MANIFEST.md"), "w") as f:
        f.write("\n".join([
            f"# Second EntityQuestions reserve (created {datetime.now().isoformat(timespec='seconds')})", "",
            f"Same pool and order as reserve_testset.py (seed {SEED}); pool[:{FIRST}] verified identical to "
            "reserved/eq_reserved.jsonl. No overlap with v2's candidates or the first reserve; no subject shared "
            f"with v2 train/val. Untouched pool size: {len(pool)}.", "",
            "| file | questions | source | SHA256 |", "|---|---|---|---|"] + table) + "\n")
    for fn in os.listdir(tmp_out):
        os.chmod(os.path.join(tmp_out, fn), 0o444)
    os.rename(tmp_out, OUT)
    print(f"[reserve2] wrote {OUT}/: " + ", ".join(f"{n} {k}" for k, n in PARTS) + f" (pool {len(pool)})")


if __name__ == "__main__":
    main()
