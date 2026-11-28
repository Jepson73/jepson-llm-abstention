"""Find real examples for the LinkedIn cover (read-only, saved outputs only).

Looks through Study 6 raw outputs (thinking off) for questions where the model answered all
five wordings, gave at least 4 different answers, and got none right: a model guessing.
Also lists a few "knows it" questions (all five agree and correct) for contrast.

Usage:  python analysis_v3/find_cover_examples.py [--top 12]
Writes: logs/cover/cover_examples.md
"""
import argparse, glob, json, os, re
from collections import defaultdict

ap = argparse.ArgumentParser()
ap.add_argument("--top", type=int, default=12)
ap.add_argument("--data", default="data_s6/test6_phi.jsonl")
ap.add_argument("--max_answer_len", type=int, default=30)
ap.add_argument("--max_wording_len", type=int, default=75)
a = ap.parse_args()

qs = {}
with open(a.data, encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        if r.get("paraphrases"):
            qs[r["id"]] = r

IDK = re.compile(r"(don'?t know|do not know|not sure|unknown|cannot|can't)", re.I)

def norm(s):
    return re.sub(r"[^a-z0-9 ]", "", (s or "").lower()).strip()

out = ["# Cover examples (Study 6, thinking off, saved outputs)\n"]
for d in sorted(glob.glob("results/s6_*/raw.jsonl")):
    tag = d.split("/")[1]
    by = defaultdict(dict)
    with open(d, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["mode"] == "off":
                by[r["id"]][r["wording"]] = r
    guess, known = [], []
    for qid, w in by.items():
        if qid not in qs or len(w) < 5:
            continue
        its = [w[j] for j in range(5) if j in w]
        if len(its) < 5:
            continue
        q = qs[qid]
        wordings = ([q["question"]] + q["paraphrases"])[:5]
        ans = [(x["answer"] or "").strip() for x in its]
        if any(not s or IDK.search(s) or len(s) > a.max_answer_len for s in ans):
            continue
        if any(len(t) > a.max_wording_len for t in wordings):
            continue
        n_distinct = len({norm(s) for s in ans})
        n_right = sum(bool(x["correct"]) for x in its)
        score = sum(len(t) for t in wordings)  # prefer short wordings
        if n_distinct >= 4 and n_right == 0:
            guess.append((-n_distinct, score, qid, wordings, ans, q["answers"][0]))
        elif n_distinct == 1 and n_right == 5:
            known.append((score, qid, wordings, ans, q["answers"][0]))
    guess.sort(); known.sort()
    out.append(f"\n## {tag}  ({len(guess)} guessing, {len(known)} known)\n")
    for _, _, qid, ws, ans, gold in guess[: a.top]:
        out.append(f"\n**{qid}**  gold: {gold!r}\n")
        for t, s in zip(ws, ans):
            out.append(f"- {t}  ->  {s}")
    out.append("\n### Known (all five agree, correct)\n")
    for _, qid, ws, ans, gold in known[:3]:
        out.append(f"\n**{qid}**  gold: {gold!r}\n")
        for t, s in zip(ws, ans):
            out.append(f"- {t}  ->  {s}")

os.makedirs("logs/cover", exist_ok=True)
with open("logs/cover/cover_examples.md", "w", encoding="utf-8") as f:
    f.write("\n".join(out) + "\n")
print("\n".join(out))
