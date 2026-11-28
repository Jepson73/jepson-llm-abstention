"""Build an independent-paraphraser test set: same questions, paraphrases from another model family.

The training paraphrases (and the first test paraphrases) come from Qwen3-4B. A model trained
to be invariant across *Qwen's* rewordings might partly learn Qwen's paraphrasing style. This
script re-paraphrases the existing test questions with a different model (default: Microsoft
Phi-3.5-mini), using the same prompt, filters and meaning check, so the evaluation measures
invariance to rewordings the training never saw. The original question, answers and metadata
are kept; only the paraphrases change.

Example
  CUDA_VISIBLE_DEVICES=0 python repara_test.py --data data_full_q17/test_fresh.jsonl \
      --out data_full_q17/test_fresh_phi.jsonl --verify
"""
from __future__ import annotations

import argparse

from common import generate, load_model, read_jsonl, write_jsonl
from prepare_data import PARA_PROMPT, VERIFY_PROMPT, chat, parse_paraphrases


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--paraphrase_model", default="microsoft/Phi-3.5-mini-instruct")
    ap.add_argument("--load_in_4bit", action="store_true")
    ap.add_argument("--n_paraphrases", type=int, default=4)
    ap.add_argument("--min_paraphrases", type=int, default=2)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--batch_size", type=int, default=24)
    args = ap.parse_args()

    rows = read_jsonl(args.data)
    model, tok = load_model(args.paraphrase_model, load_in_4bit=args.load_in_4bit)
    n_ask = args.n_paraphrases + 2
    prompts = [chat(tok, PARA_PROMPT.format(n=n_ask, subj=r.get("subject") or "", q=r["question"])) for r in rows]
    outs = generate(model, tok, prompts, batch_size=args.batch_size, max_new_tokens=40 * n_ask,
                    desc="independent paraphrase")
    cands = [parse_paraphrases(o, r, n_ask) for o, r in zip(outs, rows)]

    if args.verify:
        pairs = [(i, p) for i, ps in enumerate(cands) for p in ps]
        verdicts = generate(model, tok, [chat(tok, VERIFY_PROMPT.format(a=rows[i]["question"], b=p)) for i, p in pairs],
                            batch_size=args.batch_size * 2, max_new_tokens=3, desc="independent verify")
        ok = {(i, p) for (i, p), v in zip(pairs, verdicts) if v.strip().lower().startswith("yes")}
        cands = [[p for p in ps if (i, p) in ok] for i, ps in enumerate(cands)]

    kept = []
    for r, ps in zip(rows, cands):
        if len(ps) >= args.min_paraphrases:
            kept.append({**r, "paraphrases": ps[: args.n_paraphrases], "paraphraser": args.paraphrase_model,
                         "orig_paraphrases": r.get("paraphrases", [])})
    write_jsonl(args.out, kept)
    print(f"[repara] kept {len(kept)}/{len(rows)} questions with >= {args.min_paraphrases} "
          f"paraphrases from {args.paraphrase_model} -> {args.out}")


if __name__ == "__main__":
    main()
