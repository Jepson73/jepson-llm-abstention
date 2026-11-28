"""Step 1: build train/val/test splits from PopQA and generate filtered paraphrases.

Output rows (data/{split}.jsonl):
  {"id", "question", "paraphrases": [...], "answers": [...], "subject", "pop"}

Splits are made by *subject* so no entity appears in two splits.
Paraphrases are kept only if they
  - keep the subject name verbatim,
  - do not leak any gold answer,
  - are a single question that differs from the original,
  - (with --verify) are judged by the LLM to ask for the same fact.
The script is resumable: rerun it and finished ids are skipped.

Example:
  CUDA_VISIBLE_DEVICES=0 python prepare_data.py --paraphrase_model Qwen/Qwen3-4B-Instruct-2507 --verify
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re

from common import (generate, load_model, normalize, read_jsonl, write_jsonl)

PARA_PROMPT = (
    "Rewrite the question below in {n} different ways.\n"
    "Rules: every rewrite must ask for exactly the same fact; keep the name \"{subj}\" "
    "exactly as written; each rewrite is a single question ending with '?'; vary the "
    "wording and sentence structure; do not answer the question.\n"
    "Output only the {n} questions, one per line, numbered 1 to {n}.\n\n"
    "Question: {q}"
)

VERIFY_PROMPT = (
    "Do these two questions ask for exactly the same piece of information, so that "
    "they must have the same correct answer? Reply with only yes or no.\n\n"
    "Question A: {a}\nQuestion B: {b}"
)


def chat(tok, user: str) -> str:
    msgs = [{"role": "user", "content": user}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def _clean_answers(answers) -> list[str]:
    """Deduplicate and drop aliases that normalise to < 2 characters (they would match anything)."""
    out, seen = [], set()
    for a in answers:
        a = str(a).strip()
        n = normalize(a)
        if len(n) >= 2 and n not in seen:
            seen.add(n)
            out.append(a)
    return out


def load_entityquestions(path: str) -> list[dict]:
    """EntityQuestions (Sciavolino et al. 2021): dataset/{train,dev,test}/P*.{split}.json.

    Each relation (P-code) uses one question template, so the subject is what remains after
    removing the prefix and suffix shared by all questions of that relation.
    """
    import glob
    by_rel = {}
    for f in sorted(glob.glob(os.path.join(path, "*", "P*.json"))):
        rel = os.path.basename(f).split(".")[0]
        split = os.path.basename(os.path.dirname(f))
        with open(f, encoding="utf-8") as fh:
            text = fh.read().strip()
        data = json.loads(text) if text.startswith("[") else [json.loads(l) for l in text.splitlines() if l.strip()]
        for i, r in enumerate(data):
            q = (r.get("question") or "").strip()
            ans = r.get("answers") or r.get("answer") or []
            ans = [ans] if isinstance(ans, str) else ans
            if q:
                by_rel.setdefault(rel, []).append((f"eq_{rel}_{split}_{i}", q, ans))
    rows = []
    for rel, items in by_rel.items():
        qs = [q for _, q, _ in items]
        pre = os.path.commonprefix(qs)
        suf = os.path.commonprefix([q[::-1] for q in qs])[::-1]
        pre = pre[: pre.rfind(" ") + 1] if " " in pre else ""        # cut back to a word boundary
        if " " in suf:
            suf = suf[suf.index(" "):]                                 # start at a word boundary
        for rid, q, ans in items:
            subj = q[len(pre): len(q) - len(suf)].strip() if len(q) > len(pre) + len(suf) else ""
            rows.append({"id": rid, "question": q, "answers": _clean_answers(ans),
                         "subject": subj, "pop": None, "prop": rel})
    if not rows:
        raise SystemExit(f"no EntityQuestions files found under {path}/<split>/P*.json")
    return rows


def triviaqa_row(r) -> dict:
    a = r.get("answer") or {}
    answers = _clean_answers([a.get("value", "")] + list(a.get("aliases", [])))
    return {"id": f"tqa_{r['question_id']}", "question": r["question"].strip(), "answers": answers,
            "subject": "", "pop": None, "prop": None}


def load_triviaqa() -> list[dict]:
    """TriviaQA rc.nocontext, train + validation (the test split has no public answers)."""
    from datasets import load_dataset
    rows, seen = [], set()
    for split in ["train", "validation"]:
        for r in load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split=split):
            row = triviaqa_row(r)
            if row["id"] not in seen and row["answers"]:
                seen.add(row["id"])
                rows.append(row)
    return rows


def load_source(args) -> list[dict]:
    if getattr(args, "source", "popqa") == "entityquestions":
        return load_entityquestions(args.source_path)
    if getattr(args, "source", "popqa") == "triviaqa":
        return load_triviaqa()
    if args.input_jsonl:
        rows = read_jsonl(args.input_jsonl)
        for i, r in enumerate(rows):
            r.setdefault("id", str(i))
            r["subject"] = r.get("subject") or ""
            r.setdefault("pop", None)
        return rows
    from datasets import load_dataset
    ds = load_dataset("akariasai/PopQA", split="test")
    rows = []
    for r in ds:
        answers = r["possible_answers"]
        if isinstance(answers, str):
            answers = json.loads(answers)
        rows.append({
            "id": str(r["id"]),
            "question": r["question"].strip(),
            "answers": [a for a in answers if a],
            "subject": r["subj"] or "",
            "pop": r.get("s_pop"),
            "prop": r.get("prop"),
        })
    return rows


def split_of(subject: str, test_pct: int, val_pct: int) -> str:
    h = int(hashlib.md5(subject.encode("utf-8")).hexdigest(), 16) % 100
    if h < test_pct:
        return "test"
    if h < test_pct + val_pct:
        return "val"
    return "train"


def parse_paraphrases(text: str, row: dict, n: int) -> list[str]:
    out, seen = [], {normalize(row["question"])}
    subj = (row.get("subject") or "").lower()
    answers = [normalize(a) for a in row["answers"] if normalize(a)]
    q_len = len(row["question"])
    for line in text.splitlines():
        line = re.sub(r"^\s*(\d+[\.\):]|[-*])\s*", "", line).strip().strip('"')
        if not line.endswith("?") or line.count("?") != 1:
            continue
        if subj and subj not in line.lower():
            continue
        norm = normalize(line)
        if norm in seen:
            continue
        padded = f" {norm} "
        if any(f" {a} " in padded for a in answers if a not in normalize(row["question"])):
            continue  # leaks the answer
        if not (0.5 <= len(line) / max(q_len, 1) <= 3.0):
            continue
        seen.add(norm)
        out.append(line)
        if len(out) >= n:
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paraphrase_model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--load_in_4bit", action="store_true")
    ap.add_argument("--source", choices=["popqa", "entityquestions", "triviaqa"], default="popqa")
    ap.add_argument("--source_path", default="sources/entityquestions/dataset",
                    help="EntityQuestions: folder containing train/ dev/ test/")
    ap.add_argument("--input_jsonl", default=None,
                    help="Optional local data instead of PopQA: {question, answers, subject}")
    ap.add_argument("--out_dir", default="data")
    ap.add_argument("--n_paraphrases", type=int, default=4)
    ap.add_argument("--min_paraphrases", type=int, default=2)
    ap.add_argument("--n_train", type=int, default=8000)
    ap.add_argument("--n_val", type=int, default=500)
    ap.add_argument("--n_test", type=int, default=2000)
    ap.add_argument("--test_pct", type=int, default=20)
    ap.add_argument("--val_pct", type=int, default=5)
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument("--verify", action="store_true", help="LLM check that meaning is preserved")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--chunk", type=int, default=512, help="rows per resumable chunk")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rows = load_source(args)
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    by_split = {"train": [], "val": [], "test": []}
    for r in rows:
        if r["answers"]:
            by_split[split_of(r["subject"] or r["id"], args.test_pct, args.val_pct)].append(r)
    caps = {"train": args.n_train, "val": args.n_val, "test": args.n_test}
    # Over-sample so the filter can drop rows and we still reach the cap.
    for s in by_split:
        by_split[s] = by_split[s][: int(caps[s] * 1.3) + 50]
        print(f"[data] {s}: {len(by_split[s])} candidate rows")

    model, tok = load_model(args.paraphrase_model, load_in_4bit=args.load_in_4bit)

    for split in args.splits.split(","):
        path = os.path.join(args.out_dir, f"{split}.jsonl")
        done = {r["id"] for r in read_jsonl(path)} if os.path.exists(path) else set()
        kept = len(done)
        todo = [r for r in by_split[split] if r["id"] not in done]
        print(f"[data] {split}: {kept} already done, {len(todo)} to process")
        for c in range(0, len(todo), args.chunk):
            if kept >= caps[split]:
                break
            chunk = todo[c:c + args.chunk]
            prompts = [chat(tok, PARA_PROMPT.format(n=args.n_paraphrases + 2, subj=r["subject"],
                                                    q=r["question"])) for r in chunk]
            outs = generate(model, tok, prompts, batch_size=args.batch_size,
                            max_new_tokens=40 * (args.n_paraphrases + 2), desc=f"paraphrase {split}")
            cands = [parse_paraphrases(o, r, args.n_paraphrases + 2) for o, r in zip(outs, chunk)]

            if args.verify:
                pairs = [(i, p) for i, ps in enumerate(cands) for p in ps]
                vprompts = [chat(tok, VERIFY_PROMPT.format(a=chunk[i]["question"], b=p)) for i, p in pairs]
                verdicts = generate(model, tok, vprompts, batch_size=args.batch_size * 2,
                                    max_new_tokens=3, desc=f"verify {split}")
                ok = {(i, p) for (i, p), v in zip(pairs, verdicts) if v.strip().lower().startswith("yes")}
                cands = [[p for p in ps if (i, p) in ok] for i, ps in enumerate(cands)]

            new_rows = []
            for r, ps in zip(chunk, cands):
                if len(ps) >= args.min_paraphrases and kept < caps[split]:
                    new_rows.append({**r, "paraphrases": ps[: args.n_paraphrases]})
                    kept += 1
            write_jsonl(path, new_rows, mode="a")
            print(f"[data] {split}: kept {len(new_rows)}/{len(chunk)} in chunk, total {kept}", flush=True)
        print(f"[data] {split}: done, {kept} rows -> {path}")


if __name__ == "__main__":
    main()
