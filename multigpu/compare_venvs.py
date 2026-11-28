"""Does the new library stack reproduce the old one? Compares two curve_eval runs of the same model on the
same questions (one per venv). Prints agreement of forced answers and correctness, and the largest
difference in log P(IDK). Small numeric drift is expected; changed answers on many questions are not."""
import json, sys
a, b = (dict(((r["id"], r["q"]), r) for r in map(json.loads, open(p))) for p in sys.argv[1:3])
keys = sorted(set(a) & set(b))
same = sum(a[k]["forced"] == b[k]["forced"] for k in keys)
corr = sum(a[k]["correct"] == b[k]["correct"] for k in keys)
dl = max(abs(a[k]["idk_logp"] - b[k]["idk_logp"]) for k in keys)
print(f"[compare] {len(keys)} prompts: identical answers {same}/{len(keys)}, same correctness {corr}/{len(keys)}, "
      f"max |delta log P(IDK)| {dl:.3f}")
for k in [k for k in keys if a[k]["forced"] != b[k]["forced"]][:5]:
    print(f"  differs: {k[1][:60]!r}: old {a[k]['forced']!r} new {b[k]['forced']!r}")
ok = same >= 0.95 * len(keys) and dl < 0.5
print("[compare] " + ("OK: the new stack reproduces the old one closely enough for Qwen to serve as reference"
                       if ok else "CHECK: noticeable differences; Qwen must be re-run in the new stack, not reused"))
