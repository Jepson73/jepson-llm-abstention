"""Compare two short training runs of the same model and seed: v2 recipe vs the no-fp32-cast recipe.
Reads each run's metrics.jsonl. Small differences are expected (bf16 vs fp32 norms/embeddings)."""
import json, sys
def load(p):
    rows = [json.loads(l) for l in open(p) if l.strip()]
    return [r for r in rows if "val_ce" in r], [r for r in rows if "ce" in r]
(va, ta), (vb, tb) = load(sys.argv[1]), load(sys.argv[2])
print(f"[recipe] val CE before training: v2 {va[0]['val_ce']:.4f} | no-cast {vb[0]['val_ce']:.4f}")
print(f"[recipe] val CE after  training: v2 {va[-1]['val_ce']:.4f} | no-cast {vb[-1]['val_ce']:.4f}")
for x, y in zip(ta, tb):
    print(f"  step {x['step']}: train CE v2 {x['ce']:.4f} | no-cast {y['ce']:.4f}")
d0 = abs(va[0]["val_ce"] - vb[0]["val_ce"]); d1 = abs(va[-1]["val_ce"] - vb[-1]["val_ce"])
drop_a = va[0]["val_ce"] - va[-1]["val_ce"]; drop_b = vb[0]["val_ce"] - vb[-1]["val_ce"]
print(f"[recipe] |diff| before {d0:.4f}, after {d1:.4f}; improvement v2 {drop_a:.4f} vs no-cast {drop_b:.4f}")
ok = d1 < 0.05 * max(va[-1]["val_ce"], 1e-6) and (drop_b > 0) == (drop_a > 0)
print("[recipe] " + ("OK: the recipes train essentially alike (still: same recipe for every model in Study 4)"
                     if ok else "CHECK: the recipes differ noticeably; Qwen reference must be retrained with the new recipe"))
