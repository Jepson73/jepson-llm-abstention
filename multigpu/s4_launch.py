"""Run a v2/v3 pipeline script with the candidate Study 4 training changes, without editing v2 code.
  S4_NO_FP32_CAST=1  replace peft.prepare_model_for_kbit_training with the same function minus the fp32 cast
                     of non-quantised weights (frozen weights stay bf16; LoRA weights are created as usual).
                     For 4-bit models only; bf16 models (Qwen 0.6B/1.7B in Study 2) never had the cast.
  S4_TEXT_LORA=1     keep target_modules="all-linear" but exclude vision/audio modules.
  MG_SPLIT=1         also split the model over all visible GPUs (multigpu/launch.py).
  python multigpu/s4_launch.py train_v2.py --model ... """
import collections, os, runpy, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
if os.environ.get("MG_SPLIT") == "1":
    import launch  # noqa: F401  (patches common.load_model to device_map="auto")
import peft  # noqa: E402

if os.environ.get("S4_NO_FP32_CAST") == "1":
    def prepare_no_cast(model, use_gradient_checkpointing=True, gradient_checkpointing_kwargs=None):
        """peft's prepare_model_for_kbit_training without the fp32 cast (same freezing and checkpointing)."""
        for p in model.parameters():
            p.requires_grad = False
        if use_gradient_checkpointing:
            kw = gradient_checkpointing_kwargs or {}
            if kw.get("use_reentrant", True):
                model.enable_input_require_grads()
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=kw) if kw \
                else model.gradient_checkpointing_enable()
        return model
    peft.prepare_model_for_kbit_training = prepare_no_cast
    print("[s4] prepare_model_for_kbit_training: fp32 cast OFF", flush=True)

if os.environ.get("S4_TEXT_LORA") == "1":
    _LoraConfig = peft.LoraConfig
    def LoraConfig(*a, **k):
        if k.get("target_modules") == "all-linear":
            k.setdefault("exclude_modules", r".*(vision|audio).*")
        return _LoraConfig(*a, **k)
    peft.LoraConfig = LoraConfig
    print("[s4] LoRA: all-linear excluding vision/audio modules", flush=True)

_get_peft_model = peft.get_peft_model
def get_peft_model(model, config, *a, **k):
    m = _get_peft_model(model, config, *a, **k)
    def prefix(n):
        out = []
        for part in n.split(".")[2:]:
            if part.isdigit():
                break
            out.append(part)
        return ".".join(out)
    by = collections.Counter(prefix(n) for n, mod in m.named_modules() if hasattr(mod, "lora_A") and len(mod.lora_A))
    print("[s4] LoRA modules by prefix: " + ", ".join(f"{p} {c}" for p, c in sorted(by.items())), flush=True)
    dt = collections.Counter(str(p.dtype) for p in m.parameters() if not p.requires_grad and p.dtype.is_floating_point)
    print(f"[s4] frozen non-quantised weight dtypes: {dict(dt)}", flush=True)
    return m
peft.get_peft_model = get_peft_model

if __name__ == "__main__":
    script = os.path.join(ROOT, sys.argv[1]) if not os.path.isabs(sys.argv[1]) else sys.argv[1]
    sys.argv = sys.argv[1:]
    runpy.run_path(script, run_name="__main__")
