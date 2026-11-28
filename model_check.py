"""Pre-flight check for a model before any GPU-hours are spent on it.

Prints the rendered prompt, the end-of-turn token the training targets will end with, the
stop tokens used for generation, and a handful of greedy answers. Fails (exit 1) if:
  * the end-of-turn token is not a special token (targets would end with plain text),
  * more than a quarter of the answers are empty after cleaning,
  * any answer still contains a reasoning block (thinking mode not switched off),
  * generation never stops before max_new_tokens on most questions (stop token wrong).
Writes checks/<tag>.json on success.

Example
  CUDA_VISIBLE_DEVICES=0 python model_check.py --model utter-project/EuroLLM-1.7B-Instruct --tag euro17 \
      --data data_full/val.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch

from common import (IDK, clean_generation, end_of_turn_id, is_abstention, load_model, matched_alias,
                    read_jsonl, render_prompt, target_ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--max_new_tokens", type=int, default=32)
    ap.add_argument("--load_in_4bit", action="store_true")
    args = ap.parse_args()

    rows = read_jsonl(args.data)[: args.n]
    model, tok = load_model(args.model, load_in_4bit=args.load_in_4bit)
    problems = []

    eot = end_of_turn_id(tok)
    eot_tok = tok.convert_ids_to_tokens(eot)
    tgt = target_ids(tok, IDK)
    print(f"[check] model {args.model}")
    print(f"[check] tokenizer eos: {tok.eos_token!r} (id {tok.eos_token_id}); chat end-of-turn: {eot_tok!r} (id {eot})")
    print(f"[check] training target for IDK ends with: {tok.convert_ids_to_tokens(tgt[-1])!r}")
    if eot not in set(tok.all_special_ids) | set(getattr(tok, "added_tokens_decoder", {}) or {}):
        problems.append(f"end-of-turn token {eot_tok!r} is not a special token")
    print("[check] rendered prompt:\n" + "-" * 60 + "\n" + render_prompt(tok, rows[0]["question"]) + "\n" + "-" * 60)

    # Generate one by one with the same stop logic as common.generate, but keep raw text and length.
    from common import generate
    raw = generate(model, tok, [render_prompt(tok, r["question"]) for r in rows], batch_size=8,
                   max_new_tokens=args.max_new_tokens, desc="check")
    n_empty = n_think = n_long = n_abst = n_right = 0
    for r, out in zip(rows, raw):
        ans = clean_generation(out)
        n_empty += not ans
        n_think += "<think>" in ans or "</think>" in ans
        n_long += len(tok(out, add_special_tokens=False)["input_ids"]) >= args.max_new_tokens - 1
        n_abst += is_abstention(ans)
        n_right += matched_alias(ans, r["answers"]) is not None
        print(f"  Q: {r['question'][:70]:70s} -> {ans[:50]!r}  (gold: {r['answers'][0][:25]!r})")
    n = len(rows)
    print(f"[check] {n} answers: {n_right} correct, {n_abst} abstain, {n_empty} empty, {n_long} hit max length")
    if n_empty > n / 4:
        problems.append(f"{n_empty}/{n} empty answers")
    if n_think:
        problems.append(f"{n_think} answers still contain reasoning tags")
    if n_long > n / 2:
        problems.append(f"{n_long}/{n} generations never stopped (stop token likely wrong)")

    if problems:
        print("[check] FAILED:\n  - " + "\n  - ".join(problems))
        sys.exit(1)
    os.makedirs("checks", exist_ok=True)
    with open(f"checks/{args.tag}.json", "w") as f:
        json.dump({"model": args.model, "eos": tok.eos_token, "end_of_turn": eot_tok, "n": n, "correct": n_right,
                   "abstain": n_abst, "empty": n_empty, "hit_max": n_long,
                   "cuda": torch.cuda.is_available()}, f, indent=2)
    print(f"[check] OK -> checks/{args.tag}.json")


if __name__ == "__main__":
    main()
