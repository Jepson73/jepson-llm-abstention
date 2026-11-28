#!/usr/bin/env bash
# PILOT (exploratory, development data only): can training put the agreement signal into a single answer?
#
# v2's knowledge labels already ask the base model every training question in all wordings: "known" if it is
# right on >= 60 % of them (train to answer), else "I don't know". So a question the model gets right on 3 of 5
# wordings is trained as known, even though its answers are unstable. Here the threshold is raised so that only
# questions answered correctly in (almost) every wording count as known:
#   std  known_frac 0.6  (the v2 / Studies 1-5 recipe)
#   k80  known_frac 0.8  (4 of 5 wordings right)
#   k100 known_frac 1.0  (every wording right)
# Same model, recipe, seed and data otherwise. Question: does a stricter label make the single answer (S1) as
# good as five wordings were for the standard model (S3 of std), at one call instead of five?
# Qwen3-1.7B (bf16), v2's EntityQuestions train/val for training and v2's test set (seen in v2, development
# data now) for evaluation. No reserve questions. Two variants run side by side, one per card.
#   cd ~/noetherv3 && tmux new -s pilot7 'bash pilot_s7/run_pilot7.sh 2>&1 | tee -a logs/pilot7/run.log'
set -euo pipefail
cd ~/noetherv3 && source .venv4/bin/activate
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
V2F=$HOME/noether/frozen/gen_final_20261121_1308
M=Qwen/Qwen3-1.7B
mkdir -p logs/pilot7 data_p7
systemctl is-active --quiet ollama ollama-gpu1 ollama-big 2>/dev/null && { echo "stop Ollama first"; exit 1; }
for s in study6 pilot; do tmux has-session -t "=$s" 2>/dev/null && { echo "tmux session $s still running"; exit 1; }; done

# test set: v2's EntityQuestions test questions that have paraphrases, first 2,000
[ -s data_p7/test.jsonl ] || python - <<PY
import json
rows = [json.loads(l) for l in open("$V2F/data/data_eq/test.jsonl") if l.strip()]
rows = [r for r in rows if r.get("paraphrases")][:2000]
open("data_p7/test.jsonl", "w").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
print(f"[p7] test questions: {len(rows)}")
PY

variant() {  # name known_frac gpu
  local v=$1 k=$2 g=$3 D=data_p7/$1
  mkdir -p $D
  for f in train val; do [ -s $D/$f.jsonl ] || cp $V2F/data/data_eq/$f.jsonl $D/; done
  export CUDA_VISIBLE_DEVICES=$g
  for sp in val train; do
    [ -s $D/${sp}_labeled.jsonl ] || python probe_knowledge.py --model $M --data_dir $D --split $sp --known_frac $k \
        --batch_size 48 >> logs/pilot7/label_$v.log 2>&1
  done
  grep -A 4 "\[probe\] train" logs/pilot7/label_$v.log | tail -n 5 || true
  [ -e runs/p7_${v}/TRAINING_COMPLETE ] || python train_v2.py --model $M --data_dir $D --run_name p7_$v --lambda_js 0 \
      --max_idk_frac 0.5 --seed 0 --grad_checkpointing --groups_per_batch 2 --grad_accum 8 >> logs/pilot7/train_$v.log 2>&1
  grep "balanced" logs/pilot7/train_$v.log | tail -n 1 || true
  [ -s results/p7_${v}_test/curve_summary.json ] || python curve_eval.py --model $M --adapter runs/p7_$v/adapter \
      --data data_p7/test.jsonl --run_name p7_${v}_test --batch_size 32 >> logs/pilot7/eval_$v.log 2>&1
  [ -s results/p7_${v}_greedy/summary.json ] || python evaluate_v2.py --model $M --adapter runs/p7_$v/adapter \
      --data data_p7/test.jsonl --run_name p7_${v}_greedy --batch_size 32 >> logs/pilot7/eval_$v.log 2>&1
  echo "=== $(date '+%a %H:%M') [p7] $v done"
}
echo "=== $(date '+%a %H:%M') [p7] std on GPU1, k100 on GPU0"
variant std 0.6 1 & P1=$!
variant k100 1.0 0 & P0=$!
wait $P1; wait $P0
echo "=== $(date '+%a %H:%M') [p7] k80 on GPU1"
variant k80 0.8 1
python pilot_s7/pilot7_report.py --out logs/pilot7/PILOT7_RESULT
echo "=== PILOT 7 DONE ==="
