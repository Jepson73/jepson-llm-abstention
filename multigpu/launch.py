"""Run an unchanged v2/v3 script with the model spread over all visible GPUs.

v2's common.load_model puts the whole model on one GPU (device_map={"": 0}). v2's code must stay
byte-identical (every study checks it), so instead of editing it this launcher replaces
common.load_model in memory with a copy that uses device_map="auto" (layers split across the GPUs in
CUDA_VISIBLE_DEVICES, same weights, same dtype, same 4-bit settings), then runs the target script as
__main__. Scripts do `from common import load_model` at import time, so the patch must come first,
which is what this file does.

  CUDA_VISIBLE_DEVICES=0,1 python multigpu/launch.py curve_eval.py --model Qwen/Qwen3-32B --load_in_4bit ...

Per-GPU memory cap for the weights (leaves room for activations): MG_MAX_MEM, default "10GiB".
Splitting changes where layers run, not what they compute: results match single-GPU loading up to
floating-point order. Precision (bf16 vs 4-bit) is what changes results, and is set by the script's flags.
"""
from __future__ import annotations

import os
import runpy
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import common  # noqa: E402  (v2 code, unchanged; patched in memory only)
import torch  # noqa: E402


def load_model_multi(model_name: str, adapter: str | None = None, load_in_4bit: bool = False,
                     for_training: bool = False):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(adapter or model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    n = torch.cuda.device_count()
    if n == 0:
        raise SystemExit("[multigpu] no CUDA device visible")
    cap = os.environ.get("MG_MAX_MEM", "10GiB")
    kwargs = {"dtype": torch.bfloat16, "device_map": "auto", "max_memory": {i: cap for i in range(n)}}
    if load_in_4bit:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(      # identical to common.load_model
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(model_name, low_cpu_mem_usage=True, **kwargs)
    placement = sorted({str(d) for d in getattr(model, "hf_device_map", {}).values()})
    print(f"[multigpu] {model_name} over {n} GPU(s), cap {cap} each, devices used: {placement}", flush=True)
    if any(d in ("cpu", "disk") for d in placement):
        raise SystemExit("[multigpu] part of the model was offloaded to CPU/disk: does not fit, refusing")
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter, is_trainable=for_training)
    if not for_training:
        model.eval()
    return model, tok


common.load_model = load_model_multi

if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("usage: launch.py <script.py> [args...]")
    script = sys.argv[1]
    sys.argv = sys.argv[1:]
    sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
    runpy.run_path(script, run_name="__main__")
