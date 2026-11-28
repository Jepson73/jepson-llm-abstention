"""Study 4 copy of study3/extract_features.py. Only change: layer count and width are read from the
text config (model.config.get_text_config()), because Gemma 4 has a composite multimodal config.

Hidden states of one forward pass, at the last prompt token (before any answer is generated).

For every question in --data (original wording only) and every layer (embeddings + each block), saves
the residual-stream vector at the final prompt token. Prompt construction is v2's common.prompt_ids,
the same as curve_eval and evaluate_v2, so the probe sees exactly the pass that would answer.

Output: <out>.npy (float16, shape [layers, questions, hidden]) + <out>.ids.json, written atomically.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import load_model, prompt_ids, read_jsonl  # noqa: E402  (v2 code, unchanged)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--load_in_4bit", action="store_true")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True, help="path without extension")
    ap.add_argument("--batch_size", type=int, default=16)
    args = ap.parse_args()

    model, tok = load_model(args.model, args.adapter, args.load_in_4bit)
    rows = read_jsonl(args.data)
    ids = [r["id"] for r in rows]
    seqs = [prompt_ids(tok, r["question"]) for r in rows]
    cfg = model.config.get_text_config()
    n_layers = cfg.num_hidden_layers + 1
    hid = cfg.hidden_size
    pad = tok.pad_token_id
    dev = next(model.parameters()).device

    tmp = args.out + ".tmp.npy"
    H = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(n_layers, len(rows), hid))
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))       # similar lengths per batch
    for b in range(0, len(order), args.batch_size):
        idx = order[b:b + args.batch_size]
        L = max(len(seqs[i]) for i in idx)
        inp = torch.tensor([[pad] * (L - len(seqs[i])) + seqs[i] for i in idx], device=dev)   # left padding
        att = torch.tensor([[0] * (L - len(seqs[i])) + [1] * len(seqs[i]) for i in idx], device=dev)
        out = model(input_ids=inp, attention_mask=att, output_hidden_states=True, use_cache=False)
        for l, h in enumerate(out.hidden_states):
            v = h[:, -1, :].float().clamp(-65000, 65000).cpu().numpy().astype(np.float16)
            H[l, idx] = v
        if b // args.batch_size % 20 == 0:
            print(f"[features] {min(b + args.batch_size, len(order))}/{len(order)}", flush=True)
    H.flush()
    del H
    with open(args.out + ".ids.json", "w") as f:
        json.dump(ids, f)
    os.replace(tmp, args.out + ".npy")
    print(f"[features] {len(rows)} questions x {n_layers} layers x {hid} -> {args.out}.npy")


if __name__ == "__main__":
    main()
