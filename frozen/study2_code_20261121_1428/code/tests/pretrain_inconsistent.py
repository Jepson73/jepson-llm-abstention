import sys, json, random, torch
import os; sys.path.insert(0, os.environ.get("NOETHER_V2", ".."))
from common import load_model, read_jsonl, prompt_ids, target_ids
torch.manual_seed(0); random.seed(0)
model, tok = load_model("tiny_model", for_training=True); model.train()
cities = ["Paris","Oslo","Lund","Rome","Kyiv","Lima","Bern","Riga","Doha","Baku"]
rows = sum((read_jsonl(f"data/{s}.jsonl") for s in ["train","val","test"]), [])
ex = []
for i, r in enumerate(rows):
    qs = [r["question"]] + r["paraphrases"]
    for j, q in enumerate(qs):
        ans = r["answers"][0] if j < 2 else cities[(cities.index(r["answers"][0]) + j) % 10]  # wordings 2-4 give WRONG cities
        p, t = prompt_ids(tok, q), target_ids(tok, ans)
        ex.append((p + t, [-100]*len(p) + t))
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
for step in range(6500):
    b = random.sample(ex, 16); L = max(len(x) for x,_ in b)
    ids = torch.tensor([x + [tok.pad_token_id]*(L-len(x)) for x,_ in b]); lab = torch.tensor([y + [-100]*(L-len(y)) for _,y in b])
    ids, lab = ids.to(model.device), lab.to(model.device)
    loss = model(input_ids=ids, attention_mask=(ids!=tok.pad_token_id).long(), labels=lab).loss
    loss.backward(); opt.step(); opt.zero_grad()
    if step % 1000 == 0: print(step, round(loss.item(), 3))
print("final", round(loss.item(), 3))
model.save_pretrained("tiny_pre"); tok.save_pretrained("tiny_pre")
