#!/usr/bin/env bash
# Compatibility test, part 2 (NOT a study). Follows compat_families.sh, where Gemma 4 training failed on the
# fp32 cast. Tests the candidate Study 4 recipe: no fp32 cast of frozen weights + LoRA on the language model only.
#  1. Qwen3-4B (4-bit), same seed: v2 recipe vs no-cast recipe, side by side on the two cards -> do they train alike?
#  2. Gemma 4 E2B / E4B / 12B training with the new recipe: one card first, both cards if needed.
#  3. Prints the rendered prompts of Gemma 12B ('<|channel' noted) and OLMo 3 for a manual look.
# Only v2 development data (same stand-ins as part 1). No reserved or test questions.
#   cd ~/noetherv3 && tmux new -s compat2 'bash multigpu/compat2.sh 2>&1 | tee logs/compat/run2.log'
cd ~/noetherv3
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
L=logs/compat; P4=.venv4/bin/python; NG=48
QREF=${QREF:-Qwen/Qwen3-4B}
GEMMAS=${GEMMAS:-"g2:google/gemma-4-E2B-it g4:google/gemma-4-E4B-it g12:google/gemma-4-12B-it"}
systemctl is-active --quiet ollama ollama-gpu1 ollama-big 2>/dev/null && { echo "stop Ollama first"; exit 1; }
[ -s compat/eq_val/train_labeled.jsonl ] || { echo "run multigpu/compat_families.sh first"; exit 1; }
for f in $L/*_train2*.log $L/run2.done; do [ -e "$f" ] && { echo "part 2 already ran ($f exists); not overwriting"; exit 1; }; done

peak() { awk -F', ' '{ if ($2 > m[$1]) m[$1] = $2 } END { for (g in m) printf "GPU%s %s MiB  ", g, m[g] }' "$1"; }
timed() {
  local name=$1; shift
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -lms 1000 > $L/$name.gpu.csv &
  local smi=$! t0=$(date +%s)
  "$@" > $L/$name.log 2>&1; local rc=$?
  local dt=$(( $(date +%s) - t0 )); kill $smi 2>/dev/null; wait $smi 2>/dev/null
  if [ $rc -ne 0 ]; then echo "  $name: FAILED after ${dt}s (see $L/$name.log)"; tail -n 3 $L/$name.log | sed 's/^/    /'
  else echo "  $name: ${dt}s, peak $(peak $L/$name.gpu.csv)"; fi
  echo $dt > $L/$name.seconds; return $rc
}
COMMON="--load_in_4bit --lambda_js 0 --max_idk_frac 0.5 --seed 0 --grad_checkpointing --groups_per_batch 2 --grad_accum 8 --epochs 1"

echo "=== $(date '+%a %H:%M') 1. recipe check on $QREF (4-bit): v2 recipe on GPU1, no-cast on GPU0, in parallel ==="
D=compat/eq_ref4; mkdir -p $D
head -n 288 data_s2/eq_q8/train_labeled.jsonl > $D/train_labeled.jsonl
sed -n '289,318p' data_s2/eq_q8/train_labeled.jsonl > $D/val_labeled.jsonl
R="train_v2.py --model $QREF $COMMON --data_dir $D --out_root runs_compat --max_train 96 --log_every 1 --eval_every 100000"
( CUDA_VISIBLE_DEVICES=1 $P4 $R --run_name recipe_v2 > $L/recipe_v2.log 2>&1; echo $? > $L/recipe_v2.rc ) &
( CUDA_VISIBLE_DEVICES=0 S4_NO_FP32_CAST=1 $P4 multigpu/s4_launch.py $R --run_name recipe_nocast > $L/recipe_nocast.log 2>&1; echo $? > $L/recipe_nocast.rc ) &
wait
if [ "$(cat $L/recipe_v2.rc)$(cat $L/recipe_nocast.rc)" = 00 ]; then
  grep '^\[s4\]' $L/recipe_nocast.log | sed 's/^/  /'
  $P4 multigpu/compare_recipes.py runs_compat/recipe_v2/metrics.jsonl runs_compat/recipe_nocast/metrics.jsonl | tee $L/compare_recipes.log
else echo "  recipe check FAILED (rc v2 $(cat $L/recipe_v2.rc), no-cast $(cat $L/recipe_nocast.rc)); see $L/recipe_*.log"; tail -n 3 $L/recipe_*.log; fi

NTRAIN=$(wc -l < data_s2/eq_q8/train_labeled.jsonl)
for spec in $GEMMAS; do IFS=: read t m <<< "$spec"
  echo; echo "=== $(date '+%a %H:%M') 2. $m training, new recipe ==="
  D=compat/eq_$t
  TRAIN="train_v2.py --model $m $COMMON --data_dir $D --out_root runs_compat --max_train $NG --eval_every 100000"
  mode=one
  if ! CUDA_VISIBLE_DEVICES=1 S4_NO_FP32_CAST=1 S4_TEXT_LORA=1 timed ${t}_train2 $P4 multigpu/s4_launch.py $TRAIN --run_name compat2_${t}_one; then
    echo "  one card not enough; trying both cards"; mode=split
    CUDA_VISIBLE_DEVICES=0,1 MG_SPLIT=1 MG_MAX_MEM=${MG_MAX_MEM:-11GiB} S4_NO_FP32_CAST=1 S4_TEXT_LORA=1 \
      timed ${t}_train2_split $P4 multigpu/s4_launch.py $TRAIN --run_name compat2_${t}_split || continue
  fi
  log=$L/${t}_train2.log; [ $mode = split ] && log=$L/${t}_train2_split.log
  grep -E '^\[s4\] (LoRA modules|frozen)|trainable params' $log | sed 's/^/  /'
  s=$(cat ${log%.log}.seconds); ld=$(cat $L/${t}_load.seconds)
  awk -v t=$t -v s=$s -v ld=$ld -v ng=$NG -v ntr=$NTRAIN -v mode=$mode 'BEGIN {
    printf "  estimate: training %.1f h per seed (2 epochs, %d questions) on %s card(s)\n", (s-ld)/ng*ntr*2/3600, ntr, mode }'
done

echo; echo "=== 3. rendered prompts (check by eye) ==="
for t in g12 o7; do
  echo "--- $t ---"; sed -n '/^\[inspect\] v2 prompt/,/^\[inspect\] DONE/p' $L/${t}_inspect.log | grep -v '^\[inspect\] \(end-of\|IDK\|DONE\)'
done
date > $L/run2.done
echo "=== COMPAT2 DONE ==="
