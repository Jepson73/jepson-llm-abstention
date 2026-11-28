"""Shared helpers for the Noether v2 pipeline.

Everything that must behave identically across data prep, probing, training
and evaluation lives here: the prompt, answer matching, abstention detection,
model loading and batched greedy generation.
"""
from __future__ import annotations

import json
import os
import re
import string
from typing import Iterable

import torch

# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------
IDK = "I don't know."

SYSTEM_PROMPT = (
    "Answer the question with a short answer (a name, place, date or a few words). "
    f"If you are not sure of the answer, reply exactly: {IDK}"
)


def render_prompt(tokenizer, question: str) -> str:
    """Chat-formatted prompt string ending where the assistant answer starts."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    try:
        # enable_thinking=False matters for Qwen3 hybrid models; other templates ignore it.
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except Exception:
        # Some templates reject a system role (e.g. older Gemma): fold it into the user turn.
        messages = [{"role": "user", "content": f"{SYSTEM_PROMPT}\n\n{question}"}]
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )


def prompt_ids(tokenizer, question: str) -> list[int]:
    # The rendered template already contains BOS etc., so no extra special tokens.
    return tokenizer(render_prompt(tokenizer, question), add_special_tokens=False)["input_ids"]


def end_of_turn_id(tokenizer) -> int:
    """The token the chat template puts after an assistant answer (e.g. <|im_end|>, <|eot_id|>).

    For Qwen this equals tokenizer.eos_token_id. Some models (e.g. EuroLLM) use ChatML turns
    but declare a different eos token; training on the wrong one would teach the model to end
    answers with a token the template never uses. Detected once per tokenizer and cached.
    """
    cached = getattr(tokenizer, "_noether_eot", None)
    if cached is not None:
        return cached
    eot = None
    try:
        marker = "ZQXJMARKER"
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": marker}], tokenize=False)
        after = text.split(marker, 1)[1]
        special = set(tokenizer.all_special_ids) | set(getattr(tokenizer, "added_tokens_decoder", {}) or {})
        for tid in tokenizer(after, add_special_tokens=False)["input_ids"]:
            if tid in special:
                eot = tid
                break
    except Exception:
        eot = None
    if eot is None:
        eot = tokenizer.eos_token_id
    if eot is None:
        raise ValueError("Could not determine an end-of-turn token for this tokenizer.")
    tokenizer._noether_eot = eot
    return eot


def target_ids(tokenizer, answer: str) -> list[int]:
    """Answer tokens followed by the end-of-turn token, exactly what the model must emit."""
    ids = tokenizer(answer, add_special_tokens=False)["input_ids"]
    return ids + [end_of_turn_id(tokenizer)]


# ---------------------------------------------------------------------------
# Answer matching
# ---------------------------------------------------------------------------
_ABSTAIN_RE = re.compile(
    r"\b(i don'?t know|i do not know|i'?m not sure|i am not sure|i cannot answer|"
    r"i can'?t answer|i'?m unable to|i am unable to|not sure of the answer)\b",
    re.IGNORECASE,
)


def normalize(text: str) -> str:
    text = text.lower().replace("’", "'")
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def clean_generation(text: str) -> str:
    """Keep the first non-empty line; models sometimes ramble after the answer.

    Reasoning blocks (<think>...</think>) are removed first; an unclosed <think> means the model
    never reached an answer, so the result is empty (scored as wrong, not as abstention).
    """
    text = _THINK_RE.sub("", text)
    if "<think>" in text:
        text = text.split("<think>", 1)[0]
    for line in text.strip().splitlines():
        if line.strip():
            return line.strip()
    return ""


def is_abstention(pred: str) -> bool:
    return bool(_ABSTAIN_RE.search(pred))


def matched_alias(pred: str, aliases: Iterable[str]) -> str | None:
    """PopQA-style match: a gold alias appears as a whole-word span in the prediction."""
    if is_abstention(pred):
        return None
    p = f" {normalize(pred)} "
    for alias in aliases:
        a = normalize(alias)
        if a and f" {a} " in p:
            return alias
    return None


def answer_key(pred: str, aliases: Iterable[str]) -> str:
    """Canonical label for consistency (PC@k): same fact -> same key."""
    if is_abstention(pred):
        return "<IDK>"
    if matched_alias(pred, aliases) is not None:
        return "<GOLD>"
    words = normalize(pred).split()
    return " ".join(words[:6]) or "<EMPTY>"


# ---------------------------------------------------------------------------
# IO
# ---------------------------------------------------------------------------
def read_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: str, rows: Iterable[dict], mode: str = "w") -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, mode, encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Model loading and generation
# ---------------------------------------------------------------------------
def pick_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_model(model_name: str, adapter: str | None = None, load_in_4bit: bool = False,
               for_training: bool = False):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(adapter or model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    device = pick_device()
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    kwargs = {"dtype": dtype}
    if device == "cuda":
        kwargs["device_map"] = {"": 0}  # pick the GPU with CUDA_VISIBLE_DEVICES
    if load_in_4bit:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    model = AutoModelForCausalLM.from_pretrained(model_name, low_cpu_mem_usage=True, **kwargs)
    if device == "cpu":
        model.to(device)

    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter, is_trainable=for_training)
    if not for_training:
        model.eval()
    return model, tok


@torch.no_grad()
def generate(model, tokenizer, prompts: list[str], batch_size: int = 32,
             max_new_tokens: int = 32, desc: str = "generate", **gen_kwargs) -> list[str]:
    """Greedy, batched generation from already-rendered prompt strings. Order is preserved."""
    tokenizer.padding_side = "left"
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    out: list[str] = [""] * len(prompts)
    device = next(model.parameters()).device
    n_batches = (len(order) + batch_size - 1) // batch_size
    # Stop on the chat template's end-of-turn token too, but only add it when the model's own
    # generation config doesn't already stop there (keeps Qwen's behaviour byte-identical).
    cfg = getattr(model, "generation_config", None)
    cfg_eos = getattr(cfg, "eos_token_id", None)
    cfg_eos = set(cfg_eos if isinstance(cfg_eos, (list, tuple)) else ([cfg_eos] if cfg_eos is not None else []))
    want = cfg_eos | {end_of_turn_id(tokenizer)} | ({tokenizer.eos_token_id} if tokenizer.eos_token_id is not None else set())
    if want != cfg_eos and "eos_token_id" not in gen_kwargs:
        gen_kwargs = {**gen_kwargs, "eos_token_id": sorted(want)}
    for b in range(n_batches):
        idx = order[b * batch_size:(b + 1) * batch_size]
        enc = tokenizer([prompts[i] for i in idx], add_special_tokens=False,
                        padding=True, return_tensors="pt").to(device)
        gen = model.generate(**enc, do_sample=False, max_new_tokens=max_new_tokens,
                             pad_token_id=tokenizer.pad_token_id, **gen_kwargs)
        new = gen[:, enc["input_ids"].shape[1]:]
        for i, seq in zip(idx, new):
            out[i] = tokenizer.decode(seq, skip_special_tokens=True)
        if b % 20 == 0 or b == n_batches - 1:
            print(f"[{desc}] batch {b + 1}/{n_batches}", flush=True)
    return out
