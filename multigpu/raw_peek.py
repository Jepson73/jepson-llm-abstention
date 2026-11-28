"""Show the rendered prompt and RAW generations (before any cleaning) for a few questions, so thinking
markers or odd formats that model_check.py cannot detect (it only knows <think>) become visible."""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import generate, load_model, read_jsonl, render_prompt, clean_generation  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--data", required=True)
ap.add_argument("--load_in_4bit", action="store_true"); ap.add_argument("--n", type=int, default=4)
a = ap.parse_args()
rows = read_jsonl(a.data)[: a.n]
model, tok = load_model(a.model, load_in_4bit=a.load_in_4bit)
print("[peek] rendered prompt:\n" + "-" * 60 + "\n" + render_prompt(tok, rows[0]["question"]) + "\n" + "-" * 60)
raw = generate(model, tok, [render_prompt(tok, r["question"]) for r in rows], batch_size=4, max_new_tokens=96, desc="peek")
suspicious = ("think", "thought", "reason", "<|channel", "analysis")
flag = 0
for r, out in zip(rows, raw):
    hit = [s for s in suspicious if s in out.lower()]
    flag += bool(hit)
    print(f"\n  Q: {r['question']}\n  RAW: {out[:300]!r}\n  CLEAN: {clean_generation(out)!r}" + (f"\n  NOTE: contains {hit}" if hit else ""))
print(f"\n[peek] {flag}/{len(rows)} raw outputs contain possible reasoning markers" + (" -> inspect before using this model" if flag else ""))
