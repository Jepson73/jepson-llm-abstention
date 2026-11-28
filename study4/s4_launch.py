"""Study 4 launcher: runs a v2/v3 script with the Study 4 training recipe, without editing v2 code.
Always on (pre-registered, PREREG_study4.md):
  - peft.prepare_model_for_kbit_training without the fp32 cast of non-quantised weights (frozen weights
    stay bf16; freezing and gradient checkpointing exactly as peft does them). All Study 4 models are 4-bit.
  - LoRA target_modules="all-linear" with vision/audio modules excluded (Gemma 4 loads its multimodal towers).
Inference is unaffected: both patches only touch training setup.
  python study4/s4_launch.py train_v2.py --model ..."""
import collections, os, runpy, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import peft  # noqa: E402


def prepare_no_cast(model, use_gradient_checkpointing=True, gradient_checkpointing_kwargs=None):
    for p in model.parameters():
        p.requires_grad = False
    if use_gradient_checkpointing:
        kw = gradient_checkpointing_kwargs or {}
        if kw.get("use_reentrant", True):
            model.enable_input_require_grads()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=kw) if kw \
            else model.gradient_checkpointing_enable()
    return model


_LoraConfig = peft.LoraConfig


def LoraConfig(*a, **k):
    if k.get("target_modules") == "all-linear":
        k.setdefault("exclude_modules", r".*(vision|audio).*")
    return _LoraConfig(*a, **k)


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
    if any("vision" in p or "audio" in p for p in by):
        raise SystemExit("[s4] LoRA reached vision/audio modules; refusing")
    dt = collections.Counter(str(p.dtype) for p in m.parameters() if not p.requires_grad and p.dtype.is_floating_point)
    print(f"[s4] frozen non-quantised weight dtypes: {dict(dt)}", flush=True)
    return m


peft.prepare_model_for_kbit_training = prepare_no_cast
peft.LoraConfig = LoraConfig
peft.get_peft_model = get_peft_model

if __name__ == "__main__":
    script = sys.argv[1] if os.path.isabs(sys.argv[1]) else os.path.join(ROOT, sys.argv[1])
    sys.argv = sys.argv[1:]
    runpy.run_path(script, run_name="__main__")
