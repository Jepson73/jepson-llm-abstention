"""Pre-flight check (Study 4): does the model end its answers with the token training will teach?

v2's common.end_of_turn_id reads the end-of-turn token from the chat template; training appends it to every
target. Here the untrained model answers --n development questions greedily (v2 prompt, special tokens kept),
and we record the first special token after the answer. PASS if the end-of-turn token ends at least 75 % of
the answers and no other special token ends more than 10 %. Writes checks/<tag>_eot.json; exit 1 on FAIL."""
import argparse, collections, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch  # noqa: E402
from common import end_of_turn_id, load_model, prompt_ids, read_jsonl  # noqa: E402  (v2 code, unchanged)

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--tag", required=True); ap.add_argument("--data", required=True)
ap.add_argument("--load_in_4bit", action="store_true"); ap.add_argument("--n", type=int, default=16)
a = ap.parse_args()
model, tok = load_model(a.model, load_in_4bit=a.load_in_4bit)
eot = end_of_turn_id(tok)
special = set(tok.all_special_ids) | set(getattr(tok, "added_tokens_decoder", {}) or {})
ends, examples = collections.Counter(), []
dev = next(model.parameters()).device
with torch.no_grad():
    for r in read_jsonl(a.data)[: a.n]:
        ids = torch.tensor([prompt_ids(tok, r["question"])], device=dev)
        out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False, max_new_tokens=40)[0, ids.shape[1]:].tolist()
        first = next((t for t in out if t in special), None)
        ends[tok.convert_ids_to_tokens(first) if first is not None else "(none: hit max length)"] += 1
        examples.append(tok.decode(out, skip_special_tokens=False)[:120])
eot_tok = tok.convert_ids_to_tokens(eot)
others = {k: v for k, v in ends.items() if k != eot_tok}
ok = ends[eot_tok] >= 0.75 * a.n and all(v <= 0.10 * a.n for k, v in others.items() if not k.startswith("(none"))
res = {"model": a.model, "end_of_turn": eot_tok, "answer_endings": dict(ends), "pass": ok, "examples": examples[:4]}
os.makedirs("checks", exist_ok=True)
with open(f"checks/{a.tag}_eot.json", "w") as f:
    json.dump(res, f, indent=1)
print(f"[eot] {a.model}: training end-of-turn {eot_tok!r}; answers ended with {dict(ends)} -> {'PASS' if ok else 'FAIL'}")
for e in examples[:3]:
    print(f"  {e!r}")
sys.exit(0 if ok else 1)
