"""Draw a third TriviaQA reserve for v3 Study 6 (test questions), disjoint from everything used so far.

Reconstructs the TriviaQA pool reserve_testset.py drew from (v2's candidates excluded, test bucket only,
split by question id, shuffled with the same seed), verifies that pool[:4000] is reserved/tqa_reserved.jsonl
and pool[4000:7500] is reserved_tqa2/ (tqa_probe_train5, tqa_probe_val5), both in the same order, and takes:

  reserved_tqa3/tqa_test6.jsonl  1,000  pool[7500:8500]  (Study 6 confirmatory test, opened once)

TriviaQA has no subject field; questions are independent, split by id as in v2.
Written atomically and read-only, with SHA256SUMS and MANIFEST.md. Never redrawn.
"""
from __future__ import annotations

import hashlib, json, os, random, shutil, sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from prepare_data import load_triviaqa  # noqa: E402  (v2 code, unchanged)
from reserve_testset import V2, v2_candidates, ids_in  # noqa: E402  (v3 reserve code, unchanged)

SEED, FIRST = 2026, 7500
PARTS = [("tqa_test6", 1000)]
OUT = "reserved_tqa3"
EARLIER = [("reserved/tqa_reserved.jsonl", 0, 4000), ("reserved_tqa2/tqa_probe_train5.jsonl", 4000, 7000),
           ("reserved_tqa2/tqa_probe_val5.jsonl", 7000, 7500)]


def main():
    if os.path.exists(OUT):
        raise SystemExit(f"[reserve_tqa3] {OUT}/ exists; a reserve is made once and never redrawn")
    rows = load_triviaqa()
    by_split, cand = v2_candidates(rows)
    used = set()
    for s in ["train", "val", "test"]:
        p = os.path.join(V2, "data_tqa", f"{s}.jsonl")
        if os.path.exists(p):
            used |= ids_in(p)
    if used - cand:
        raise SystemExit("[reserve_tqa3] reconstruction does not contain all v2 questions, refusing")
    pool = [r for r in by_split["test"] if r["id"] not in cand]
    random.Random(SEED).shuffle(pool)
    first = []
    for path, a, b in EARLIER:
        with open(path, encoding="utf-8") as f:
            ids = [json.loads(l)["id"] for l in f if l.strip()]
        if [r["id"] for r in pool[a:b]] != ids:
            raise SystemExit(f"[reserve_tqa3] pool[{a}:{b}] does not reproduce {path}, refusing")
        first += ids
    need = sum(n for _, n in PARTS)
    if len(pool) < FIRST + need:
        raise SystemExit(f"[reserve_tqa3] pool has {len(pool)} questions, need {FIRST + need}")

    tmp_out = OUT + ".tmp"
    shutil.rmtree(tmp_out, ignore_errors=True)
    os.makedirs(tmp_out)
    start, sums, table = FIRST, [], []
    taken = set(first) | cand | used
    for name, n in PARTS:
        chunk = pool[start:start + n]
        start += n
        assert not ({r["id"] for r in chunk} & taken), "overlap with earlier questions"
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
            f"# Third TriviaQA reserve (created {datetime.now().isoformat(timespec='seconds')})", "",
            f"Same pool and order as reserve_testset.py (seed {SEED}); pool[:{FIRST}] verified identical to "
            "reserved/tqa_reserved.jsonl and reserved_tqa2/. No overlap with v2's candidates or earlier reserves. "
            f"Untouched pool size: {len(pool)}.", "",
            "| file | questions | source | SHA256 |", "|---|---|---|---|"] + table) + "\n")
    for fn in os.listdir(tmp_out):
        os.chmod(os.path.join(tmp_out, fn), 0o444)
    os.rename(tmp_out, OUT)
    print(f"[reserve_tqa3] wrote {OUT}/: " + ", ".join(f"{n} {k}" for k, n in PARTS) + f" (pool {len(pool)})")


if __name__ == "__main__":
    main()
