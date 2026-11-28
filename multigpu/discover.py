"""List candidate models on Hugging Face (newest first) and check that given model ids exist.
  python multigpu/discover.py google/gemma-4-E4B-it allenai/Olmo-3-7B-Instruct
Prints transformers version too, since Gemma 4 needs a recent one."""
import sys
import transformers
from huggingface_hub import HfApi

api = HfApi()
print(f"[discover] transformers {transformers.__version__}")
for author, search in [("google", "gemma-4"), ("allenai", "Olmo-3")]:
    print(f"\n[discover] {author} models matching '{search}' (instruction-tuned, newest first):")
    try:
        ms = api.list_models(author=author, search=search, sort="lastModified", direction=-1, limit=40)
        for m in ms:
            if any(k in m.id.lower() for k in ("-it", "instruct")):
                print(f"  {m.id}")
    except Exception as e:
        print(f"  (could not list: {e})")
bad = 0
for mid in sys.argv[1:]:
    try:
        info = api.model_info(mid)
        size = sum((s.size or 0) for s in (info.siblings or []) if s.rfilename.endswith(".safetensors"))
        gated = getattr(info, "gated", False)
        print(f"[discover] OK   {mid}  ({size / 1e9:.1f} GB safetensors{', GATED: accept terms on the model page and run `huggingface-cli login`' if gated else ''})")
    except Exception as e:
        bad += 1
        print(f"[discover] MISSING {mid}: {type(e).__name__}")
sys.exit(1 if bad else 0)
