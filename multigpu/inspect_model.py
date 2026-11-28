"""What exactly gets loaded, and how does the v2 prompt look for this model?
Prints: model class, parameter counts per top-level part (text / vision / audio / embeddings),
vocabulary size, which modules LoRA "all-linear" would hit, the rendered v2 prompt with and without
our system prompt (OLMo adds a default system text when none is given), the detected end-of-turn token,
and how "I don't know." tokenises (its first token is blocked in forced decoding)."""
import argparse, collections, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch  # noqa: E402
import common  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--load_in_4bit", action="store_true")
a = ap.parse_args()
model, tok = common.load_model(a.model, load_in_4bit=a.load_in_4bit)
print(f"[inspect] class {type(model).__name__}, tokenizer vocab {len(tok)}")

by_part = collections.Counter()
for n, p in model.named_parameters():
    part = next((k for k in ("vision", "audio", "embed", "lm_head") if k in n.lower()), "text")
    by_part[part] += p.numel() * (2 if p.dtype == torch.uint8 else 1)  # 4-bit packs 2 per byte
print("[inspect] parameters (millions): " + ", ".join(f"{k} {v / 1e6:.0f}" for k, v in sorted(by_part.items())))
emb = model.get_input_embeddings()
print(f"[inspect] input embedding {tuple(emb.weight.shape)} -> {emb.weight.numel() * 4 / 2**30:.1f} GiB if cast to fp32 "
      "(prepare_model_for_kbit_training casts non-quantised weights to fp32)")
nonq = sum(p.numel() for p in model.parameters() if p.dtype in (torch.bfloat16, torch.float16, torch.float32))
print(f"[inspect] all non-quantised weights: {nonq / 1e6:.0f} M -> {nonq * 4 / 2**30:.1f} GiB in fp32")

lin = collections.Counter()
for n, m in model.named_modules():
    if isinstance(m, torch.nn.Linear) or type(m).__name__ in ("Linear4bit", "Linear8bitLt"):
        if "lm_head" not in n:
            lin[".".join(n.split(".")[:2])] += 1
print("[inspect] linear layers LoRA 'all-linear' would adapt, by prefix: " + ", ".join(f"{k} {v}" for k, v in lin.most_common()))
if any(k in str(list(lin)) for k in ("vision", "audio")):
    print("[inspect] NOTE: vision/audio towers are loaded and would get LoRA adapters too -> decide in the prereg "
          "whether Study 4 loads a text-only class or restricts target_modules")

q = "Who wrote the novel Pride and Prejudice?"
print("\n[inspect] v2 prompt (system prompt as v2 sends it):\n" + "-" * 60 + "\n" + common.render_prompt(tok, q) + "\n" + "-" * 60)
bare = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
print("[inspect] same question with NO system message (to reveal template defaults):\n" + bare + "\n" + "-" * 60)
rendered = common.render_prompt(tok, q)
for marker in ("functions", "think", "<|channel", "reasoning"):
    if marker in rendered.lower():
        print(f"[inspect] NOTE: rendered v2 prompt contains '{marker}'")
if common.SYSTEM_PROMPT not in rendered:
    print("[inspect] NOTE: system prompt not found verbatim in the rendered prompt (folded into the user turn?)")
eot = common.end_of_turn_id(tok)
print(f"[inspect] end-of-turn id {eot} = {tok.convert_ids_to_tokens(eot)!r}, special: {eot in tok.all_special_ids}, eos {tok.eos_token!r}")
ids = common.target_ids(tok, common.IDK)
print(f"[inspect] IDK target tokens {tok.convert_ids_to_tokens(ids)} (first token is the one blocked in forced decoding)")
print("[inspect] DONE")
