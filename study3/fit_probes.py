"""Fit an agreement probe: ridge regression from one pass's hidden state to paraphrase agreement.

Target per question: agreement over its wordings (share of wordings giving the majority answer, as
v2's agreement_analysis S2 confidence), measured with curve_eval on the probe-training questions.
Features: extract_features.py output, standardised with training means and SDs.

Pre-registered selection (PREREG_study3.md): every layer x alpha in {1e1, 1e2, 1e3, 1e4, 1e5};
the pair with the highest R^2 on the probe-validation questions is used, unchanged, on the test set.
Ridge is solved in dual form via one eigendecomposition of the Gram matrix per layer.

Output: <out>.json with the selection table, the chosen layer/alpha, and predictions for val and test.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from agreement_analysis import load  # noqa: E402  (v2 code, unchanged)

ALPHAS = [1e1, 1e2, 1e3, 1e4, 1e5]


def features(prefix):
    H = np.load(prefix + ".npy", mmap_mode="r")
    with open(prefix + ".ids.json") as f:
        ids = json.load(f)
    return H, ids


def targets(curve_dir):
    q = load(curve_dir)
    return {k: min(v["S2"]["conf"], 1.0) for k, v in q.items()}


def r2(y, p):
    return 1.0 - float(((y - p) ** 2).sum()) / float(((y - y.mean()) ** 2).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat", required=True, help="feature prefix for train/val/test: uses <feat>_{train,val,test}")
    ap.add_argument("--curve", required=True, help="curve_eval dir prefix: uses <curve>_{train,val}")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    Htr, idtr = features(args.feat + "_train")
    Hva, idva = features(args.feat + "_val")
    Hte, idte = features(args.feat + "_test")
    ytr_map, yva_map = targets(args.curve + "_train"), targets(args.curve + "_val")
    itr = [i for i, q in enumerate(idtr) if q in ytr_map]
    iva = [i for i, q in enumerate(idva) if q in yva_map]
    ytr = np.array([ytr_map[idtr[i]] for i in itr])
    yva = np.array([yva_map[idva[i]] for i in iva])
    ymean = ytr.mean()

    table, best = [], None
    for l in range(Htr.shape[0]):
        Xtr = Htr[l, itr].astype(np.float64)
        mu, sd = Xtr.mean(0), Xtr.std(0)
        sd[sd == 0] = 1.0
        Xtr = (Xtr - mu) / sd
        Xva = (Hva[l, iva].astype(np.float64) - mu) / sd
        lam, U = np.linalg.eigh(Xtr @ Xtr.T)
        Uy = U.T @ (ytr - ymean)
        Kva = Xva @ Xtr.T
        for a in ALPHAS:
            c = U @ (Uy / (lam + a))          # dual coefficients (K + aI)^-1 (y - mean)
            pva = Kva @ c + ymean
            s = r2(yva, pva)
            table.append({"layer": l, "alpha": a, "val_r2": s})
            if best is None or s > best["val_r2"]:
                best = {"layer": l, "alpha": a, "val_r2": s}
        print(f"[probe] layer {l:2d}: best val R2 so far {best['val_r2']:.3f} (layer {best['layer']}, alpha {best['alpha']:g})",
              flush=True)

    # refit the chosen pair (train only) and predict val + test
    l, a = best["layer"], best["alpha"]
    Xtr = Htr[l, itr].astype(np.float64)
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd == 0] = 1.0
    Xtr = (Xtr - mu) / sd
    w = Xtr.T @ np.linalg.solve(Xtr @ Xtr.T + a * np.eye(len(itr)), ytr - ymean)
    pred = lambda H, idx: ((H[l, idx].astype(np.float64) - mu) / sd) @ w + ymean
    pva = pred(Hva, iva)
    pte = pred(Hte, list(range(len(idte))))
    out = {"chosen": best, "n_train": len(itr), "n_val": len(iva), "n_test": len(idte),
           "val_r2_refit": r2(yva, pva), "selection": table,
           "pred_val": {idva[i]: float(p) for i, p in zip(iva, pva)},
           "pred_test": {q: float(p) for q, p in zip(idte, pte)}}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    tmp = args.out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f)
    os.replace(tmp, args.out + ".json")
    print(f"[probe] chosen layer {l}, alpha {a:g}, val R2 {best['val_r2']:.3f} -> {args.out}.json")


if __name__ == "__main__":
    main()
