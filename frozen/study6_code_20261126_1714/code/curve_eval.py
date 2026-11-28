"""Trade-off curve: accuracy vs. hallucination rate over every abstention threshold.

A single greedy evaluation gives each model one operating point, so a model that
is merely *more cautious* can look better on error rate. This script removes
that confound. For every (question, wording) it records:

  forced answer   greedy answer with the "I don't know." opening blocked
  idk_logp        log P("I don't know." | prompt), teacher-forced

Abstaining whenever idk_logp > tau and sweeping tau traces the model's whole
accuracy-vs-error curve. Two models are then compared at the *same* error rate
("at 3% hallucinations, how many questions does each get right?") with
compare_curves.py.

Example:
  CUDA_VISIBLE_DEVICES=0 python curve_eval.py --data data_pilot/test.jsonl --run_name B_bal --adapter runs/B_bal/adapter
"""
from __future__ import annotations

import argparse
import bisect
import collections
import json
import math
import os

import torch

from common import (IDK, clean_generation, generate, is_abstention, load_model, matched_alias,
                    prompt_ids, read_jsonl, render_prompt, target_ids, write_jsonl)

ERROR_LEVELS = [0.01, 0.02, 0.03, 0.05, 0.10]


def _js(logps: torch.Tensor) -> float:
    """Generalised JS divergence of m distributions given as log-probs [m, V]."""
    m = logps.size(0)
    if m < 2:
        return 0.0
    log_mean = torch.logsumexp(logps, dim=0) - math.log(m)
    return float((logps.exp() * (logps - log_mean)).sum(-1).mean())


@torch.no_grad()
def idk_logprobs(model, tok, questions, group_ids=None, batch_size=32):
    """For each prompt: sum of token log-probs of the full 'I don't know.<eos>' answer.

    With group_ids (one id per prompt, wordings of a question contiguous) it also returns
    the held-out wording divergence per question: JS between the first-answer-token
    distributions of its wordings, the same quantity the Noether loss trains on.
    """
    tgt = target_ids(tok, IDK)
    device = next(model.parameters()).device
    tgt_t = torch.tensor(tgt, device=device)
    out, js_by_group = [], {}
    cur_id, cur = None, []
    for b in range(0, len(questions), batch_size):
        seqs = [prompt_ids(tok, q) + tgt for q in questions[b:b + batch_size]]
        L = max(map(len, seqs))
        ids = torch.full((len(seqs), L), tok.pad_token_id, dtype=torch.long)
        attn = torch.zeros_like(ids)
        for i, s in enumerate(seqs):
            ids[i, :len(s)] = torch.tensor(s)
            attn[i, :len(s)] = 1
        logits = model(input_ids=ids.to(device), attention_mask=attn.to(device)).logits
        for i, s in enumerate(seqs):
            start = len(s) - len(tgt)
            pos = torch.arange(start - 1, len(s) - 1, device=device)
            # Only the few answer positions go to float32 (full logits would need ~4 GB).
            lp = logits[i, pos].float().log_softmax(-1)
            out.append(lp.gather(1, tgt_t[:, None]).sum().item())
            if group_ids is not None:
                gid = group_ids[b + i]
                if gid != cur_id and cur:
                    js_by_group[cur_id] = _js(torch.stack(cur))
                    cur = []
                cur_id = gid
                cur.append(lp[0])  # distribution over the first answer token
        del logits
        if (b // batch_size) % 20 == 0:
            print(f"[idk logp] {b + len(seqs)}/{len(questions)}", flush=True)
    if group_ids is not None and cur:
        js_by_group[cur_id] = _js(torch.stack(cur))
    return (out, js_by_group) if group_ids is not None else out


def calibration(items, n_bins=10):
    """Brier score and ECE for p_answer = 1 - P("I don't know.") against answer correctness.

    P("I don't know.") is the model's own abstention signal, so 1 - P is its implicit
    confidence that it should answer. Lower is better for both.
    """
    ps = [1.0 - math.exp(min(x["idk_logp"], 0.0)) for x in items]
    ys = [1.0 if x["correct"] else 0.0 for x in items]
    n = len(items)
    brier = sum((p - y) ** 2 for p, y in zip(ps, ys)) / n
    bins = [[] for _ in range(n_bins)]
    for p, y in zip(ps, ys):
        bins[min(int(p * n_bins), n_bins - 1)].append((p, y))
    ece = sum(abs(sum(p for p, _ in bn) / len(bn) - sum(y for _, y in bn) / len(bn)) * len(bn)
              for bn in bins if bn) / n
    return brier, ece


def mean_js(items):
    """Mean held-out wording divergence over questions (each question counted once)."""
    per_q = {x["id"]: x["js_q"] for x in items if "js_q" in x}
    return sum(per_q.values()) / len(per_q) if per_q else float("nan")


def curve(items):
    """items: dicts with idk_logp, correct, forced_abstain. Returns [(tau, acc, err, abst)]."""
    n = len(items)
    # Abstaining on the k items with highest idk_logp, for k = 0..n.
    order = sorted(items, key=lambda x: -x["idk_logp"])
    tot_c = sum(x["correct"] for x in items)
    tot_w = sum(not x["correct"] and not x["forced_abstain"] for x in items)
    pts = [(float("inf"), tot_c / n, tot_w / n, sum(x["forced_abstain"] for x in items) / n)]
    c, w, a = tot_c, tot_w, sum(x["forced_abstain"] for x in items)
    for x in order:
        if x["correct"]:
            c -= 1
        elif not x["forced_abstain"]:
            w -= 1
        if not x["forced_abstain"]:
            a += 1
        pts.append((x["idk_logp"], c / n, w / n, a / n))
    return pts[::-1]  # from most to least cautious


def _frontier(pts):
    """(sorted errors, running-max accuracy) so any error level is a binary search."""
    by_err = sorted((err, acc) for _, acc, err, _ in pts)
    errs, best, m = [], [], 0.0
    for err, acc in by_err:
        m = max(m, acc)
        errs.append(err)
        best.append(m)
    return errs, best


def acc_at_errors(pts, levels):
    """Best accuracy reachable while keeping the error rate at or below each level."""
    errs, best = _frontier(pts)
    out = []
    for lv in levels:
        k = bisect.bisect_right(errs, lv + 1e-12)
        out.append(best[k - 1] if k else 0.0)
    return out


def acc_at_error(pts, level):
    return acc_at_errors(pts, [level])[0]


def area(pts, max_err=0.10):
    """Mean best accuracy over error levels 0..max_err (step curve)."""
    grid = [max_err * i / 200 for i in range(201)]
    return sum(acc_at_errors(pts, grid)) / len(grid)


def summarize(items):
    pts = curve(items)
    brier, ece = calibration(items)
    return {"acc_at_error": {f"{e:.2f}": acc_at_error(pts, e) for e in ERROR_LEVELS},
            "area_0_10": area(pts), "brier": brier, "ece": ece,
            "wording_js": mean_js(items), "n_answers": len(items)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--load_in_4bit", action="store_true")
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--data", default="data/test.jsonl")
    ap.add_argument("--out_root", default="results")
    ap.add_argument("--max_variants", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--max_new_tokens", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    rows = read_jsonl(args.data)
    if args.limit:
        rows = rows[: args.limit]
    model, tok = load_model(args.model, adapter=args.adapter, load_in_4bit=args.load_in_4bit)

    flat = [(i, q) for i, r in enumerate(rows)
            for q in ([r["question"]] + r["paraphrases"])[: args.max_variants]]
    questions = [q for _, q in flat]

    # Block the first token of "I don't know." so we see the model's best real answer.
    first_idk = target_ids(tok, IDK)[0]
    forced = generate(model, tok, [render_prompt(tok, q) for q in questions],
                      batch_size=args.batch_size, max_new_tokens=args.max_new_tokens,
                      desc=f"forced {args.run_name}", bad_words_ids=[[first_idk]])
    gids = [rows[i]["id"] for i, _ in flat]
    idk, js_by_q = idk_logprobs(model, tok, questions, group_ids=gids, batch_size=args.batch_size)

    items = []
    for (i, q), f, s in zip(flat, forced, idk):
        pred = clean_generation(f)
        r = rows[i]
        items.append({"id": r["id"], "q": q, "forced": pred, "idk_logp": s,
                      "correct": matched_alias(pred, r["answers"]) is not None,
                      "forced_abstain": is_abstention(pred), "js_q": js_by_q[r["id"]]})

    out_dir = os.path.join(args.out_root, args.run_name)
    write_jsonl(os.path.join(out_dir, "curve_items.jsonl"), items)
    summ = summarize(items)
    summ["forced_still_abstain"] = sum(x["forced_abstain"] for x in items) / len(items)
    with open(os.path.join(out_dir, "curve_summary.json"), "w") as f:
        json.dump(summ, f, indent=2)
    with open(os.path.join(out_dir, "curve_points.csv"), "w") as f:
        f.write("tau,accuracy,error,abstain\n")
        for t, a, e, ab in curve(items):
            f.write(f"{t},{a},{e},{ab}\n")

    print(f"\n=== curve {args.run_name}: {len(items)} answers ===")
    print(f"  forced answers that still abstain: {summ['forced_still_abstain']:.3f}")
    for e, a in summ["acc_at_error"].items():
        print(f"  accuracy at <= {float(e):.0%} error: {a:.3f}")
    print(f"  area under curve (error 0-10%): {summ['area_0_10']:.4f}")
    print(f"  Brier score: {summ['brier']:.4f}   ECE: {summ['ece']:.4f}   (lower is better)")
    print(f"  held-out wording divergence (first-token JS): {summ['wording_js']:.4f}   (lower = more invariant)")
    print(f"-> {out_dir}/curve_summary.json, curve_points.csv")


if __name__ == "__main__":
    main()
