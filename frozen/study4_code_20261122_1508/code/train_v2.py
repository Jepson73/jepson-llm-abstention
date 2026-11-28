"""Step 3: LoRA fine-tuning with a paraphrase-invariance ("Noether") loss.

Symmetry:           rewording the question (original <-> paraphrases).
Conserved quantity: the model's next-token distribution over the answer.

Each training item is a *group*: one question in m wordings, all with the same
target (the answer, or "I don't know."). Because the target tokens are
identical, answer position t lines up across wordings, and we can compare the
full predicted distributions there:

    L = CE(all wordings -> target)  +  lambda * JS(p_1, ..., p_m)

JS is the generalised Jensen-Shannon divergence: mean_i KL(p_i || mean_j p_j),
averaged over answer positions. It is zero exactly when every wording gives the
same distribution, including the same *uncertainty*, which is what the old
entropy-minimisation loss got wrong.

The three runs that answer "does the Noether loss help?":
  A  --no_paraphrases --lambda_js 0     plain SFT on originals (R-Tuning-style control)
  B  --lambda_js 0                      paraphrases as data augmentation only
  C  --lambda_js 1.0                    augmentation + invariance loss
C beating B is the result that matters; B beating A is just more data.

Example (one run per GPU):
  CUDA_VISIBLE_DEVICES=0 python train_v2.py --run_name B_aug     --lambda_js 0
  CUDA_VISIBLE_DEVICES=1 python train_v2.py --run_name C_noether --lambda_js 1.0
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

import torch
import torch.nn.functional as F

from common import IDK, load_model, prompt_ids, read_jsonl, target_ids, write_jsonl


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def build_groups(rows, tok, max_variants: int, use_paraphrases: bool, max_len: int):
    groups = []
    for r in rows:
        qs = [r["question"]] + (r["paraphrases"][: max_variants - 1] if use_paraphrases else [])
        tgt = target_ids(tok, r["target"])
        seqs = []
        for q in qs:
            p = prompt_ids(tok, q)
            if len(p) + len(tgt) > max_len:
                continue
            seqs.append((p + tgt, [-100] * len(p) + tgt))
        if seqs:
            groups.append({"id": r["id"], "seqs": seqs, "n_target": len(tgt)})
    return groups


def collate(groups, pad_id: int):
    seqs = [s for g in groups for s in g["seqs"]]
    L = max(len(ids) for ids, _ in seqs)
    input_ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    labels = torch.full((len(seqs), L), -100, dtype=torch.long)
    attn = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, (ids, lab) in enumerate(seqs):  # right padding
        input_ids[i, : len(ids)] = torch.tensor(ids)
        labels[i, : len(lab)] = torch.tensor(lab)
        attn[i, : len(ids)] = 1
    sizes = [len(g["seqs"]) for g in groups]
    return input_ids, attn, labels, sizes


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------
def answer_logits(logits: torch.Tensor, labels: torch.Tensor):
    """Logits that predict each answer token: [n_seq, T, V] (T equal within a group)."""
    out = []
    for i in range(labels.size(0)):
        pos = (labels[i] != -100).nonzero(as_tuple=True)[0] - 1  # logit at t-1 predicts token t
        out.append(logits[i, pos])
    return out


def ce_sum(ans_logits, labels):
    """Summed cross-entropy over all answer tokens, and the token count."""
    tot, n = 0.0, 0
    for i, lg in enumerate(ans_logits):
        tgt = labels[i][labels[i] != -100]
        tot = tot + F.cross_entropy(lg.float(), tgt, reduction="sum")
        n += tgt.numel()
    return tot, n


def js_sum(ans_logits, sizes):
    """Summed per-group JS divergence across wordings, and the number of groups (>= 2 wordings).

    Per group: mean over answer positions and wordings of KL(p_i || mean_j p_j).
    """
    tot, n, k = None, 0, 0
    for m in sizes:
        group = ans_logits[k:k + m]
        k += m
        if m < 2:
            continue
        logp = torch.stack([g.float() for g in group]).log_softmax(-1)          # [m, T, V]
        log_mean = torch.logsumexp(logp, dim=0) - math.log(m)                    # [T, V]
        kl = (logp.exp() * (logp - log_mean.unsqueeze(0))).sum(-1)              # [m, T]
        tot = kl.mean() if tot is None else tot + kl.mean()
        n += 1
    if tot is None:
        tot = torch.zeros((), device=ans_logits[0].device)
    return tot, n


def ce_loss(ans_logits, labels) -> torch.Tensor:
    tot, n = ce_sum(ans_logits, labels)
    return tot / max(n, 1)


def js_loss(ans_logits, sizes) -> torch.Tensor:
    tot, n = js_sum(ans_logits, sizes)
    return tot / max(n, 1)


def n_answer_tokens(batch):
    return int((batch[2] != -100).sum())


def n_js_groups(batch):
    return sum(1 for m in batch[3] if m >= 2)


def step_sums(model, batch, device):
    input_ids, attn, labels, sizes = (x.to(device) if torch.is_tensor(x) else x for x in batch)
    logits = model(input_ids=input_ids, attention_mask=attn).logits
    al = answer_logits(logits, labels)
    (ce, n_tok), (js, n_grp) = ce_sum(al, labels), js_sum(al, sizes)
    return ce, n_tok, js, n_grp


@torch.no_grad()
def evaluate(model, groups, args, pad_id, device):
    """Exact validation averages: CE per answer token, JS per group, over the whole set."""
    model.eval()
    ce_tot = js_tot = 0.0
    n_tok = n_grp = 0
    for b in range(0, len(groups), args.groups_per_batch):
        ce, nt, js, ng = step_sums(model, collate(groups[b:b + args.groups_per_batch], pad_id), device)
        ce_tot += float(ce)
        js_tot += float(js)
        n_tok += nt
        n_grp += ng
    model.train()
    return ce_tot / max(n_tok, 1), js_tot / max(n_grp, 1)


def epoch_windows(n_groups, groups_per_batch, grad_accum, rng):
    """One epoch as a list of optimizer steps; each step is a list of micro-batches (lists of
    group indices). Every group is seen exactly once; the last window may be shorter and is
    still applied, so nothing carries over into the next epoch."""
    order = list(range(n_groups))
    rng.shuffle(order)
    batches = [order[i:i + groups_per_batch] for i in range(0, n_groups, groups_per_batch)]
    return [batches[i:i + grad_accum] for i in range(0, len(batches), grad_accum)]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--out_root", default="runs")
    ap.add_argument("--lambda_js", type=float, default=1.0)
    ap.add_argument("--no_paraphrases", action="store_true")
    ap.add_argument("--max_variants", type=int, default=5, help="original + up to m-1 paraphrases")
    ap.add_argument("--groups_per_batch", type=int, default=4)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup_frac", type=float, default=0.05)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--load_in_4bit", action="store_true", help="QLoRA (needed for 7-8B on 12 GB)")
    ap.add_argument("--grad_checkpointing", action="store_true")
    ap.add_argument("--max_len", type=int, default=192)
    ap.add_argument("--max_idk_frac", type=float, default=1.0,
                    help="cap the share of 'I don't know.' targets, e.g. 0.5 (1.0 = keep all)")
    ap.add_argument("--max_train", type=int, default=0, help="debug: cap number of groups")
    ap.add_argument("--log_every", type=int, default=10)
    ap.add_argument("--eval_every", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    out_dir = os.path.join(args.out_root, args.run_name)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import get_cosine_schedule_with_warmup

    model, tok = load_model(args.model, load_in_4bit=args.load_in_4bit, for_training=True)
    if args.load_in_4bit:
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=args.grad_checkpointing)
    elif args.grad_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        target_modules="all-linear", task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    device = next(model.parameters()).device

    use_para = not args.no_paraphrases
    train_rows = read_jsonl(os.path.join(args.data_dir, "train_labeled.jsonl"))
    if args.max_idk_frac < 1.0:
        # Downsample "I don't know." targets so the model can't win by always abstaining.
        ans = [r for r in train_rows if r["target"] != IDK]
        idk = [r for r in train_rows if r["target"] == IDK]
        n_idk = min(len(idk), int(len(ans) * args.max_idk_frac / (1 - args.max_idk_frac)))
        random.Random(args.seed).shuffle(idk)
        train_rows = ans + idk[:n_idk]
        print(f"[train] balanced: {len(ans)} answer + {n_idk} IDK (dropped {len(idk) - n_idk} IDK)")
    train = build_groups(train_rows, tok, args.max_variants, use_para, args.max_len)
    val_path = os.path.join(args.data_dir, "val_labeled.jsonl")
    # Validation always uses all wordings so JS is comparable across runs A/B/C.
    val = build_groups(read_jsonl(val_path), tok, args.max_variants, True, args.max_len) \
        if os.path.exists(val_path) else []
    if args.max_train:
        train = train[: args.max_train]
    print(f"[train] {len(train)} groups, {sum(len(g['seqs']) for g in train)} sequences; "
          f"val {len(val)} groups; paraphrases={'on' if use_para else 'off'} lambda_js={args.lambda_js}")

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    rng = random.Random(args.seed)
    steps_per_epoch = math.ceil(math.ceil(len(train) / args.groups_per_batch) / args.grad_accum)
    total_steps = max(1, round(steps_per_epoch * args.epochs))
    sched = get_cosine_schedule_with_warmup(opt, int(total_steps * args.warmup_frac), total_steps)
    print(f"[train] {steps_per_epoch} optimizer steps/epoch, {total_steps} total")

    log_path = os.path.join(out_dir, "metrics.jsonl")
    write_jsonl(log_path, [])  # start a fresh log for this run
    if val:
        vce, vjs = evaluate(model, val, args, tok.pad_token_id, device)
        write_jsonl(log_path, [{"step": 0, "val_ce": vce, "val_js": vjs}], mode="a")
        print(f"[val] step 0 ce={vce:.4f} js={vjs:.4f}")

    model.train()
    step, t0 = 0, time.time()
    log_ce = log_js = 0.0
    log_tok = log_grp = 0
    while step < total_steps:
        for window in epoch_windows(len(train), args.groups_per_batch, args.grad_accum, rng):
            if step >= total_steps:
                break
            batches = [collate([train[i] for i in mb], tok.pad_token_id) for mb in window]
            # Normalise by the whole window: every answer token (CE) and every
            # paraphrase group (JS) gets equal weight, however the micro-batches split.
            win_tok = sum(n_answer_tokens(b) for b in batches)
            win_grp = sum(n_js_groups(b) for b in batches)
            for batch in batches:
                ce, nt, js, ng = step_sums(model, batch, device)
                loss = ce / max(win_tok, 1)
                if args.lambda_js and win_grp:
                    loss = loss + args.lambda_js * js / win_grp
                loss.backward()
                log_ce += float(ce)
                log_js += float(js)
                log_tok += nt
                log_grp += ng

            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1

            if step % args.log_every == 0 or step == total_steps:
                rec = {"step": step, "ce": log_ce / max(log_tok, 1), "js": log_js / max(log_grp, 1),
                       "lr": sched.get_last_lr()[0], "elapsed_min": (time.time() - t0) / 60}
                write_jsonl(log_path, [rec], mode="a")
                print(f"[train] step {step}/{total_steps} ce={rec['ce']:.4f} js={rec['js']:.4f} "
                      f"lr={rec['lr']:.2e} {rec['elapsed_min']:.1f}min", flush=True)
                log_ce = log_js = 0.0
                log_tok = log_grp = 0
            if val and (step % args.eval_every == 0 or step == total_steps):
                vce, vjs = evaluate(model, val, args, tok.pad_token_id, device)
                write_jsonl(log_path, [{"step": step, "val_ce": vce, "val_js": vjs}], mode="a")
                print(f"[val] step {step} ce={vce:.4f} js={vjs:.4f}", flush=True)

    model.save_pretrained(os.path.join(out_dir, "adapter"))
    tok.save_pretrained(os.path.join(out_dir, "adapter"))
    # Completion marker, written last: its presence means training AND saving finished.
    with open(os.path.join(out_dir, "TRAINING_COMPLETE"), "w") as f:
        json.dump({"steps": step, "minutes": round((time.time() - t0) / 60, 1),
                   "model": args.model, "lambda_js": args.lambda_js, "seed": args.seed}, f)
    print(f"[train] saved adapter -> {out_dir}/adapter (TRAINING_COMPLETE written)")


if __name__ == "__main__":
    main()
