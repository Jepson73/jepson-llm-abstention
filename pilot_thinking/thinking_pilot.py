"""PILOT v3 (exploratory, development data only): does paraphrase agreement still help when the model thinks?

For each question and each wording (original + paraphrases), the model answers twice:
  off  thinking disabled (as in Studies 1-5)
  on   thinking enabled, budget --budget new tokens for reasoning + answer
Per answer: the free answer (an "I don't know" counts as abstaining), and P(IDK) scored at the answer
position (after the reasoning for "on"). Then, per mode:
  S1  original wording: answer, confidence 1 - P(IDK)
  S3  majority answer over wordings (v2 text grouping), confidence agreement x mean(1 - P(IDK))
Reported: accuracy at 2-5 % error for S1/S3 in both modes; plain shares right / wrong / "I don't know";
how often thinking ran out of budget (scored as wrong, as v2 does); mean reasoning length; time; and a fix/break table between modes
(thinking-induced corrections and errors). Base model, no adapter (the adapters were trained without thinking).

Qwen3 and Gemma 4 (thinking switched by enable_thinking; reasoning closed by </think> or <channel|>). Development data: v2 validation questions.
--sample T --reps K repeats the "on" run with sampling to show run-to-run variance (greedy is deterministic).
"""
from __future__ import annotations

import argparse, collections, json, math, os, random, sys, time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch  # noqa: E402
from common import (IDK, SYSTEM_PROMPT, end_of_turn_id, is_abstention, load_model, matched_alias, normalize,  # noqa: E402
                    read_jsonl, target_ids)
from curve_eval import acc_at_errors, curve  # noqa: E402

LEVELS = [0.02, 0.03, 0.05]


def render(tok, q, think):
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": q}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=think)


@torch.no_grad()
def gen(model, tok, prompts, max_new, bs, sample=None, seed=0):
    tok.padding_side = "left"
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    out, dev = [None] * len(prompts), next(model.parameters()).device
    kw = dict(do_sample=False) if sample is None else dict(do_sample=True, temperature=sample, top_p=0.95)
    torch.manual_seed(seed)
    for b in range(0, len(order), bs):
        idx = order[b:b + bs]
        enc = tok([prompts[i] for i in idx], add_special_tokens=False, padding=True, return_tensors="pt").to(dev)
        g = model.generate(**enc, max_new_tokens=max_new, pad_token_id=tok.pad_token_id, **kw)
        drop = {t for t in (tok.pad_token, tok.eos_token, tok.convert_ids_to_tokens(end_of_turn_id(tok))) if t}
        for i, s in zip(idx, g[:, enc["input_ids"].shape[1]:]):
            text = tok.decode(s, skip_special_tokens=False)   # keep <think>/</think> even if marked special
            for t in drop:
                text = text.replace(t, "")
            n_new = int((s != tok.pad_token_id).sum())
            out[i] = (text, n_new >= max_new)               # (text, hit the token budget)
        print(f"[gen] {min(b + bs, len(order))}/{len(order)}", flush=True)
    return out


END_MARKERS = ("</think>", "<channel|>")          # Qwen3, Gemma 4
START_MARKERS = ("<think>", "<|channel>thought")


def end_of_reasoning(raw):
    """-> (index just after the end-of-reasoning marker, marker) or (None, None) if the chain never closed."""
    hits = [(raw.find(m), m) for m in END_MARKERS if m in raw]
    if not hits:
        return None, None
    i, m = min(hits)
    return i + len(m), m


def split(raw, think, hit_budget=False):
    """-> (reasoning, answer line, status) with status "ok", "cut" (ran out of budget before answering) or
    "direct" (thinking on, but the model answered without a reasoning block). Pilot v3: "cut" is decided by the
    token budget, not by a missing end marker (v2 counted direct answers as cut)."""
    end, _ = end_of_reasoning(raw)
    if think and end is None:
        if hit_budget:
            return raw, "", "cut"
        if not any(m in raw for m in START_MARKERS):
            line = next((l.strip() for l in raw.strip().splitlines() if l.strip()), "")
            return "", line, "direct"
        return raw, "", "cut"                     # reasoning opened, never closed, model stopped: no answer
    reasoning, rest = (raw[:end], raw[end:]) if end is not None else ("", raw)
    if not think:
        reasoning = ""
    for m in START_MARKERS + END_MARKERS:
        reasoning = reasoning.replace(m, "")
    line = next((l.strip() for l in rest.strip().splitlines() if l.strip()), "")
    return reasoning.strip(), line, "ok"


@torch.no_grad()
def idk_logp(model, tok, prefixes, bs):
    """log P('I don't know.<eot>') right after each prefix (prompt [+ reasoning + end marker]).
    Left padding, and only the last len(target)+1 positions' logits are computed (logits_to_keep): Gemma's
    262k-token vocabulary makes full-sequence logits for long reasoning chains too large for a 12 GB card."""
    tgt, dev, out = target_ids(tok, IDK), next(model.parameters()).device, []
    t, k = torch.tensor(tgt, device=dev), len(tgt) + 1
    for b in range(0, len(prefixes), bs):
        seqs = [tok(p, add_special_tokens=False)["input_ids"] + tgt for p in prefixes[b:b + bs]]
        L = max(map(len, seqs))
        ids = torch.full((len(seqs), L), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros_like(ids)
        for i, s in enumerate(seqs):                      # left padding: every target ends at position L-1
            ids[i, L - len(s):] = torch.tensor(s); att[i, L - len(s):] = 1
        logits = model(input_ids=ids.to(dev), attention_mask=att.to(dev), logits_to_keep=k).logits
        lp = logits[:, -k:-1].float().log_softmax(-1)      # positions predicting each target token
        out += lp.gather(2, t[None, :, None].expand(len(seqs), -1, 1)).squeeze(-1).sum(-1).tolist()
        del logits, lp
    return out


def run_mode(model, tok, rows, think, a, sample=None, seed=0):
    prompts, owner = [], []
    for qi, r in enumerate(rows):
        for w in ([r["question"]] + r.get("paraphrases", []))[: a.max_variants]:
            prompts.append(render(tok, w, think)); owner.append(qi)
    t0 = time.time()
    gens = gen(model, tok, prompts, a.budget if think else 32, a.bs if not think else a.think_bs, sample, seed)
    raws = [x for x, _ in gens]
    parts = [split(x, think, hit) for x, hit in gens]
    def prefix(p, x, status):
        if not (think and status == "ok"):
            return p
        end, m = end_of_reasoning(x)
        return p + x[:end] + ("\n\n" if m == "</think>" else "")   # Qwen puts a blank line before the answer
    prefixes = [prefix(p, x, st) for p, x, (_, _, st) in zip(prompts, raws, parts)]
    lps = idk_logp(model, tok, prefixes, a.score_bs)
    secs = time.time() - t0
    items = collections.defaultdict(list)
    for qi, (reasoning, line, st), lp, raw in zip(owner, parts, lps, raws):
        r = rows[qi]
        abst = bool(line) and is_abstention(line)   # cut / empty = wrong, as v2 scores it
        items[qi].append({"answer": line, "abstain": abst, "finished": st != "cut", "status": st, "raw": raw,
                          "p_ans": 1 - math.exp(min(lp, 0.0)),
                          "correct": (not abst) and matched_alias(line, r["answers"]) is not None,
                          "think_tokens": len(tok(reasoning)["input_ids"]) if reasoning else 0})
    return items, secs


def signals(items):
    out = {}
    for qi, its in items.items():
        # Pilot v2: an unfinished chain (out of budget) or an empty answer is no answer, so it can never agree
        # with anything: each gets its own group. In v1 they all shared the empty key and "agreed" with each other.
        keys = [f"<NO-ANSWER-{j}>" if not (x["finished"] and x["answer"].strip()) else
                ("<IDK>" if x["abstain"] else " ".join(normalize(x["answer"]).split()[:6]) or f"<NO-ANSWER-{j}>")
                for j, x in enumerate(its)]
        c = collections.Counter(keys)
        best = max(c, key=lambda k: (c[k], not k.startswith("<NO-ANSWER"),   # ties: a real answer beats no answer
                                     sum(x["p_ans"] for x, kk in zip(its, keys) if kk == k) / c[k]))
        grp = [x for x, k in zip(its, keys) if k == best]
        mean_p = sum(x["p_ans"] for x in its) / len(its)
        o = its[0]
        out[qi] = {"S1": {"conf": o["p_ans"], "correct": o["correct"], "forced_abstain": o["abstain"]},
                   "S3": {"conf": c[best] / len(its) * mean_p, "correct": sum(x["correct"] for x in grp) * 2 > len(grp),
                          "forced_abstain": best == "<IDK>"}}
    return out


def band(sig, s):
    pts = curve([{"idk_logp": -v[s]["conf"], "correct": v[s]["correct"], "forced_abstain": v[s]["forced_abstain"]}
                 for v in sig.values()])
    return 100 * sum(acc_at_errors(pts, LEVELS)) / 3


def describe(name, items, secs, sig):
    o = [its[0] for its in items.values()]
    n = len(o); allx = [x for its in items.values() for x in its]
    return {"mode": name, "questions": n, "S1": band(sig, "S1"), "S3": band(sig, "S3"),
            "right": 100 * sum(x["correct"] for x in o) / n, "idk": 100 * sum(x["abstain"] for x in o) / n,
            "wrong": 100 * sum((not x["correct"]) and not x["abstain"] for x in o) / n,
            "unfinished": 100 * sum(not x["finished"] for x in allx) / len(allx),
            "direct": 100 * sum(x.get("status") == "direct" for x in allx) / len(allx),
            "empty": 100 * sum(x["finished"] and not x["answer"].strip() for x in allx) / len(allx),
            "think_tokens": sum(x["think_tokens"] for x in allx) / len(allx), "minutes": secs / 60}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--data", required=True)
    ap.add_argument("--n", type=int, default=50); ap.add_argument("--max_variants", type=int, default=5)
    ap.add_argument("--budget", type=int, default=2048); ap.add_argument("--load_in_4bit", action="store_true")
    ap.add_argument("--bs", type=int, default=32); ap.add_argument("--think_bs", type=int, default=16)
    ap.add_argument("--score_bs", type=int, default=4)
    ap.add_argument("--sample", type=float, default=None); ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = [r for r in read_jsonl(a.data) if r.get("paraphrases")][: a.n]
    model, tok = load_model(a.model, load_in_4bit=a.load_in_4bit)
    off, s_off = run_mode(model, tok, rows, False, a)
    res = [describe("off (greedy)", off, s_off, signals(off))]
    ons = []
    for rep in range(a.reps):
        on, s_on = run_mode(model, tok, rows, True, a, a.sample, seed=rep)
        ons.append(on)
        res.append(describe(f"on ({'greedy' if a.sample is None else f'T={a.sample} seed {rep}'})", on, s_on, signals(on)))
    flip = collections.Counter()
    for qi in off:
        x, y = off[qi][0], ons[0][qi][0]
        st = lambda z: "right" if z["correct"] else ("idk" if z["abstain"] else "wrong")
        flip[(st(x), st(y))] += 1
    lines = [f"# PILOT v3: thinking on vs off, {a.model}, {len(rows)} development questions, budget {a.budget}", "",
             "v3: cut = ran out of token budget (direct answers without reasoning are answers); v2 rule kept: no-answer never agrees.", "",
             "Exploratory; v2 validation questions; base model. Accuracy at 2-5 % error (S1, S3) and plain shares "
             "for the original wording, in %.", "",
             "| mode | S1 | S3 | S3 - S1 | right | wrong | I don't know | out of budget | reasoning tokens | minutes |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in res:
        lines.append(f"| {r['mode']} | {r['S1']:.1f} | {r['S3']:.1f} | {r['S3'] - r['S1']:+.1f} | {r['right']:.1f} | "
                     f"{r['wrong']:.1f} | {r['idk']:.1f} | {r['unfinished']:.1f} | {r['think_tokens']:.0f} | {r['minutes']:.1f} |")
    lines += ["", "Answer status (all wordings), in %: " + "; ".join(
        f"{r['mode']}: cut by budget {r['unfinished']:.1f}, answered without reasoning {r['direct']:.1f}, "
        f"empty answer {r['empty']:.1f}" for r in res)]
    if a.reps > 1:
        for k in ("S1", "S3", "right", "wrong"):
            v = [r[k] for r in res[1:]]
            lines.append(f"- spread over {a.reps} sampled runs, {k}: min {min(v):.1f}, max {max(v):.1f}")
    lines += ["", "Original wording, off -> on (first 'on' run):", "", "| off \\ on | right | wrong | I don't know |",
              "|---|---|---|---|"]
    for s in ("right", "wrong", "idk"):
        lines.append(f"| {s} | {flip[(s, 'right')]} | {flip[(s, 'wrong')]} | {flip[(s, 'idk')]} |")
    lines += ["", "Examples (original wording):", ""]
    for qi in list(off)[:8]:
        lines.append(f"- {rows[qi]['question']}  gold: {rows[qi]['answers'][0]!r}  off: {off[qi][0]['answer']!r}  "
                     f"on: {ons[0][qi][0]['answer']!r} ({ons[0][qi][0]['think_tokens']} reasoning tokens)")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    open(a.out + ".md", "w").write("\n".join(lines) + "\n")
    with open(a.out + "_raw.jsonl", "w") as f:   # every raw output, to inspect odd cases by eye
        for mode, its_by_q in [("off", off)] + [(f"on{i}", o) for i, o in enumerate(ons)]:
            for qi, its in its_by_q.items():
                for j, x in enumerate(its):
                    f.write(json.dumps({"mode": mode, "q": rows[qi]["question"], "wording": j, "status": x["status"],
                                        "answer": x["answer"], "raw": x["raw"]}, ensure_ascii=False) + "\n")
    json.dump({"results": res, "flip": {f"{x}->{y}": v for (x, y), v in flip.items()}}, open(a.out + ".json", "w"), indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
