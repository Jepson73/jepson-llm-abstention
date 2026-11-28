import sys, math, torch
import os; sys.path.insert(0, os.environ.get("NOETHER_V2", ".."))
from common import load_model, read_jsonl, matched_alias, answer_key, is_abstention
from train_v2 import build_groups, collate, answer_logits, ce_loss, js_loss
from prepare_data import parse_paraphrases

model, tok = load_model("tiny_model")
rows = read_jsonl("data/train_labeled.jsonl")[:3]
groups = build_groups(rows, tok, 5, True, 192)
ids, attn, labels, sizes = collate(groups, tok.pad_token_id)
print("sizes", sizes, "shape", tuple(ids.shape))
# 1) answer tokens identical across wordings in a group, and decode correctly
k=0
for g, m in zip(groups, sizes):
    tg = [labels[k+j][labels[k+j]!=-100].tolist() for j in range(m)]
    assert all(t == tg[0] for t in tg), "targets differ within group"
    print("target decodes to:", repr(tok.decode(tg[0])))
    k += m
# 2) our CE equals HF's internal shifted loss
dev = next(model.parameters()).device
ids, attn, labels = ids.to(dev), attn.to(dev), labels.to(dev)
with torch.no_grad():
    out = model(input_ids=ids, attention_mask=attn, labels=labels)
    al = answer_logits(out.logits, labels)
    ours = ce_loss(al, labels).item()
print(f"CE ours={ours:.5f} hf={out.loss.item():.5f}"); assert abs(ours-out.loss.item()) < 1e-3 * max(1.0, abs(ours))
# 3) JS: zero for identical wordings, positive otherwise, bounded by log m
same = [al[0]]*5
assert js_loss(same, [5]).item() < 1e-6
r = [torch.randn(2, 50)*5 for _ in range(4)]
v = js_loss(r, [4]).item(); print("JS random", round(v,4), "<= log4", round(math.log(4),4)); assert 0 < v <= math.log(4)+1e-6
# singleton groups contribute nothing
assert js_loss([al[0]], [1]).item() == 0
# 4) matching / abstention
assert matched_alias("He was born in Paris, France.", ["Paris"]) == "Paris"
assert matched_alias("Parisian", ["Paris"]) is None
assert matched_alias("I don't know, maybe Paris", ["Paris"]) is None
assert is_abstention("I don't know.") and answer_key("I do not know", ["x"]) == "<IDK>"
# 5) paraphrase filter
row = {"question": "In what city was Ada Lovelace born?", "subject": "Ada Lovelace", "answers": ["London"]}
txt = "1. Where was Ada Lovelace born?\n2. Ada Lovelace was born in London?\n3. Where was she born?\n4) What city is the birthplace of Ada Lovelace?\n5. In what city was Ada Lovelace born?"
print("filtered:", parse_paraphrases(txt, row, 6))
assert parse_paraphrases(txt, row, 6) == ["Where was Ada Lovelace born?", "What city is the birthplace of Ada Lovelace?"]
print("ALL UNIT TESTS PASSED")

# ---- v2.1: window-normalised accumulation == one big batch ----------------
import random as _r
from train_v2 import ce_sum, js_sum, step_sums, n_answer_tokens, n_js_groups, epoch_windows
from curve_eval import _js, calibration
groups6 = build_groups(read_jsonl("data/train_labeled.jsonl")[:6], tok, 5, True, 192)
# make wordings differ in count so micro-batches hold unequal token/group numbers
groups6[0]["seqs"] = groups6[0]["seqs"][:1]
groups6[3]["seqs"] = groups6[3]["seqs"][:3]
lam = 2.0
def grads_of(fn):
    model.zero_grad(set_to_none=True); fn()
    return torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None]).clone()
def full():
    b = collate(groups6, tok.pad_token_id)
    ce, nt, js, ng = step_sums(model, b, dev)
    (ce / nt + lam * js / ng).backward()
def windowed():
    bs = [collate(groups6[:2], tok.pad_token_id), collate(groups6[2:6], tok.pad_token_id)]
    wt, wg = sum(map(n_answer_tokens, bs)), sum(map(n_js_groups, bs))
    for b in bs:
        ce, nt, js, ng = step_sums(model, b, dev)
        (ce / wt + lam * js / wg).backward()
def old_style():
    bs = [collate(groups6[:2], tok.pad_token_id), collate(groups6[2:6], tok.pad_token_id)]
    for b in bs:
        ce, nt, js, ng = step_sums(model, b, dev)
        ((ce / nt + lam * js / max(ng, 1)) / 2).backward()
# Exact-equality check needs float32: on GPU the model loads in bf16 (~3 significant
# digits), and differently padded batches round differently.
model = model.float()
model.train()
g_full, g_win, g_old = grads_of(full), grads_of(windowed), grads_of(old_style)
rel = lambda a, b: float((a - b).norm() / b.norm())
print(f"grad rel. diff: windowed vs full {rel(g_win, g_full):.2e}, old vs full {rel(g_old, g_full):.2e}")
assert rel(g_win, g_full) < 1e-4, "window normalisation must equal one big batch"
model.eval()
# every group exactly once per epoch, windows never span epochs
w = epoch_windows(23, 4, 3, _r.Random(0))
flat_idx = [i for win in w for mb in win for i in mb]
assert sorted(flat_idx) == list(range(23)) and len(w) == 2
# eval JS helper matches training JS on single-position input
lg = [torch.randn(1, 40) for _ in range(3)]
assert abs(_js(torch.stack([x[0] for x in lg]).log_softmax(-1)) - js_loss(lg, [3]).item()) < 1e-5
# calibration: perfect confidence -> 0, inverted -> 1
mk = lambda p, c: {"idk_logp": math.log(1 - p) if p < 1 else -1e9, "correct": c}
assert calibration([mk(1.0, True), mk(0.0, False)])[0] < 1e-6
assert abs(calibration([mk(0.0, True), mk(1.0, False)])[0] - 1) < 1e-6
print("V2.1 TESTS PASSED")
