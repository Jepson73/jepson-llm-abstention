#!/usr/bin/env bash
# End-to-end smoke test on a tiny local model (no downloads needed).
#   bash tests/run_smoke.sh          quick: checks every script runs and the loss math (~1-2 min)
#   bash tests/run_smoke.sh --full   also trains a deliberately paraphrase-inconsistent
#                                    tiny model and shows the A/B/C comparison on it
set -euo pipefail
export NOETHER_V2="$(cd "$(dirname "$0")/.." && pwd)"
V="$NOETHER_V2"
WORK="$(mktemp -d)"
cd "$WORK"
echo "[smoke] working in $WORK"

python3 "$V/tests/make_fixture.py"
MODEL=tiny_model
if [[ "${1:-}" == "--full" ]]; then
  python3 "$V/tests/pretrain_inconsistent.py"
  mv tiny_model tiny_random && mv tiny_pre tiny_model   # unit_test loads "tiny_model"
fi

for s in train val; do
  python3 "$V/probe_knowledge.py" --model $MODEL --split $s --middle answer --max_new_tokens 6
done
python3 "$V/tests/unit_test.py"

python3 "$V/evaluate_v2.py" --model $MODEL --run_name base --max_new_tokens 6
for cfg in "A_sft --no_paraphrases --lambda_js 0" "B_aug --lambda_js 0" "C_noether --lambda_js 1.0"; do
  set -- $cfg
  python3 "$V/train_v2.py" --model $MODEL --run_name $cfg --epochs 6 --lr 1e-3 --lora_r 8 \
      --groups_per_batch 4 --grad_accum 1 --log_every 20 --eval_every 30
  python3 "$V/evaluate_v2.py" --model $MODEL --adapter "runs/$1/adapter" --run_name "$1" --max_new_tokens 6
done
python3 "$V/compare.py" results/base results/A_sft results/B_aug results/C_noether
echo "[smoke] OK"
