#!/usr/bin/env bash
# Separate environment for Study 4. Gemma 4 needs transformers 5; the frozen studies 1-3 ran on the old
# stack in .venv, which stays untouched. Same torch/bitsandbytes/numpy as .venv, newer transformers/peft.
#   cd ~/noetherv3 && bash multigpu/setup_venv4.sh 2>&1 | tee logs/compat/setup_venv4.log
set -e
cd ~/noetherv3
[ -d .venv4 ] && { echo ".venv4 already exists; remove it first if you want a fresh one"; exit 1; }
.venv/bin/pip freeze > logs/compat/venv_old_freeze.txt
grep -viE '^(transformers|tokenizers|peft|accelerate|huggingface[-_]hub|safetensors|torch|torchvision|torchaudio)[=@ ]' \
  logs/compat/venv_old_freeze.txt | grep -v '^-e ' > logs/compat/venv4_base.txt
TORCH=$(grep -iE '^torch==' logs/compat/venv_old_freeze.txt | cut -d= -f3)
CU=$(echo "$TORCH" | grep -o 'cu[0-9]*' || true)
python3 -m venv .venv4
.venv4/bin/pip install -U pip
if [ -n "$CU" ]; then .venv4/bin/pip install "torch==${TORCH}" --index-url https://download.pytorch.org/whl/$CU
else .venv4/bin/pip install "torch==${TORCH}"; fi
.venv4/bin/pip install -r logs/compat/venv4_base.txt
.venv4/bin/pip install -U "transformers>=5" peft accelerate huggingface_hub safetensors
.venv4/bin/pip freeze > logs/compat/venv4_freeze.txt
.venv4/bin/python -c "import torch, transformers, peft, bitsandbytes as b; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), '| transformers', transformers.__version__, '| peft', peft.__version__, '| bnb', b.__version__)"
diff <(sort logs/compat/venv_old_freeze.txt) <(sort logs/compat/venv4_freeze.txt) | grep '^[<>]' || true
echo "=== VENV4 READY ==="
