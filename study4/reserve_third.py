"""Draw a third EntityQuestions reserve for v3 Study 4, disjoint from everything used so far.

Reconstructs the pool reserve_testset.py drew from (same seed) and verifies that pool[:4000] is
reserved/eq_reserved.jsonl and pool[4000:9500] is reserved2/ (probe_train, probe_val, test3) in order.
Then, from pool[9500:]:

  reserved3/eq_test4.jsonl         2,000   next 2,000 questions in pool order (confirmatory test)
  reserved3/eq_probe_train4.jsonl  3,000   following questions whose subject is NOT among the test subjects
  reserved3/eq_probe_val4.jsonl      500   likewise (probe development data)

New compared with Study 3: probe questions never share a subject with test questions (review point).
Written atomically and read-only, with SHA256SUMS and MANIFEST.md. Never redrawn.
"""
from __future__ import annotations

import hashlib, json, os, random, shutil, sys, tempfile, zipfile
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from prepare_data import load_entityquestions  # noqa: E402  (v2 code, unchanged)
from reserve_testset import V2, v2_candidates, ids_in  # noqa: E402  (v3 reserve code, unchanged)

SEED = 2026
EARLIER = [("reserved/eq_reserved.jsonl", 0, 4000), ("reserved2/eq_probe_train.jsonl", 4000, 7000),
           ("reserved2/eq_probe_val.jsonl", 7000, 7500), ("reserved2/eq_test3.jsonl", 7500, 9500)]
START = 9500
N_TEST, N_TRAIN, N_VAL = 2000, 3000, 500
OUT = "reserved3"


def ids_of(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l)["id"] for l in f if l.strip()]


def main():
    if os.path.exists(OUT):
        raise SystemExit(f"[reserve3] {OUT}/ exists; a reserve is made once and never redrawn")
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
        raise SystemExit("[reserve3] reconstruction does not contain all v2 questions, refusing")
    pool = [r for r in by_split["test"] if r["id"] not in cand]
    random.Random(SEED).shuffle(pool)
    taken = set(cand) | used
    for path, a, b in EARLIER:
        if [r["id"] for r in pool[a:b]] != ids_of(path):
            raise SystemExit(f"[reserve3] pool[{a}:{b}] does not reproduce {path}, refusing")
        taken |= set(ids_of(path))
    train_val_subjects = {r["subject"] for s in ("train", "val") for r in by_split[s] if r["subject"]}

    test = pool[START:START + N_TEST]
    test_subjects = {r["subject"] for r in test}
    rest = [r for r in pool[START + N_TEST:] if r["subject"] not in test_subjects]
    if len(rest) < N_TRAIN + N_VAL:
        raise SystemExit(f"[reserve3] only {len(rest)} subject-disjoint questions left, need {N_TRAIN + N_VAL}")
    parts = [("eq_test4", test), ("eq_probe_train4", rest[:N_TRAIN]), ("eq_probe_val4", rest[N_TRAIN:N_TRAIN + N_VAL])]
    last = pool.index(parts[-1][1][-1])

    tmp_out = OUT + ".tmp"
    shutil.rmtree(tmp_out, ignore_errors=True)
    os.makedirs(tmp_out)
    sums, table = [], []
    for name, chunk in parts:
        ids = {r["id"] for r in chunk}
        assert len(ids) == len(chunk) and not (ids & taken), "overlap with earlier questions"
        assert not [r for r in chunk if r["subject"] in train_val_subjects], "subject shared with v2 train/val"
        taken |= ids
        path = os.path.join(tmp_out, f"{name}.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for r in chunk:
                f.write(json.dumps({k: r.get(k) for k in ("id", "question", "answers", "subject", "prop", "pop")},
                                   ensure_ascii=False) + "\n")
        h = hashlib.sha256(open(path, "rb").read()).hexdigest()
        sums.append(f"{h}  {name}.jsonl")
        table.append(f"| {name} | {len(chunk)} | {len({r['subject'] for r in chunk})} | `{h}` |")
    shared = {r["subject"] for r in parts[0][1]} & {r["subject"] for _, c in parts[1:] for r in c}
    assert not shared, "probe questions share a subject with test questions"
    with open(os.path.join(tmp_out, "SHA256SUMS"), "w") as f:
        f.write("\n".join(sums) + "\n")
    with open(os.path.join(tmp_out, "MANIFEST.md"), "w") as f:
        f.write("\n".join([
            f"# Third EntityQuestions reserve (created {datetime.now().isoformat(timespec='seconds')})", "",
            f"Same pool and order as reserve_testset.py (seed {SEED}); pool[:9500] verified identical to reserved/ "
            f"and reserved2/. Test = pool[{START}:{START + N_TEST}]; probe splits = following questions whose subject is "
            f"not a test subject (pool up to index {last}). No overlap with v2 or earlier reserves; no subject shared "
            f"with v2 train/val or between test and probe splits. Pool size: {len(pool)}.", "",
            "| file | questions | subjects | SHA256 |", "|---|---|---|---|"] + table) + "\n")
    for fn in os.listdir(tmp_out):
        os.chmod(os.path.join(tmp_out, fn), 0o444)
    os.rename(tmp_out, OUT)
    print(f"[reserve3] wrote {OUT}/: " + ", ".join(f"{len(c)} {n}" for n, c in parts) + f" (pool {len(pool)}, used up to {last})")


if __name__ == "__main__":
    main()
