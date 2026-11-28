#!/usr/bin/env bash
# Compatibility test for Study 4, NOT a study: do Gemma 4 and OLMo 3 run the v2/v3 pipeline on the training machine,
# and does the new library stack (.venv4) reproduce Qwen from the old one (.venv)?
# Only v2 development questions already seen in v2 (EntityQuestions validation set, 8B labels as training
# stand-ins). No reserved or test questions are touched. Produces no results.
#   cd ~/noetherv3 && bash multigpu/setup_venv4.sh 2>&1 | tee logs/compat/setup_venv4.log   # once
#   cd ~/noetherv3 && tmux new -s compat 'bash multigpu/compat_families.sh 2>&1 | tee logs/compat/run.log'
cd ~/noetherv3
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
V2F=$HOME/noether/frozen/gen_final_20261121_1308
# tag:model id. Gemma 4 12B id unverified; discover.py lists the real ids and missing ones are skipped.
MODELS=${MODELS:-"g2:google/gemma-4-E2B-it g4:google/gemma-4-E4B-it g12:google/gemma-4-12B-it o7:allenai/Olmo-3-7B-Instruct"}
NQ=40; NG=48
L=logs/compat; mkdir -p $L compat results_compat runs_compat
systemctl is-active --quiet ollama ollama-gpu1 ollama-big 2>/dev/null && { echo "stop Ollama first"; exit 1; }
[ -x .venv4/bin/python ] || { echo "run multigpu/setup_venv4.sh first"; exit 1; }
[ -s data_s2/eq_q8/train_labeled.jsonl ] || { echo "missing data_s2/eq_q8/train_labeled.jsonl (Study 2)"; exit 1; }
P4=.venv4/bin/python
run() {  # run a pipeline script for the current model: one card (how studies run) or split over both
  if [ "$MODE" = one ]; then CUDA_VISIBLE_DEVICES=1 $P4 "$@"
  else CUDA_VISIBLE_DEVICES=0,1 MG_MAX_MEM=${MG_MAX_MEM:-11GiB} $P4 multigpu/launch.py "$@"; fi
}

peak() { awk -F', ' '{ if ($2 > m[$1]) m[$1] = $2 } END { for (g in m) printf "GPU%s %s MiB  ", g, m[g] }' "$1"; }
timed() {  # name, command...
  local name=$1; shift
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -lms 1000 > $L/$name.gpu.csv &
  local smi=$! t0=$(date +%s)
  "$@" > $L/$name.log 2>&1; local rc=$?
  local dt=$(( $(date +%s) - t0 )); kill $smi 2>/dev/null; wait $smi 2>/dev/null
  if [ $rc -ne 0 ]; then echo "  $name: FAILED after ${dt}s (see $L/$name.log)"; tail -n 3 $L/$name.log | sed 's/^/    /'
  else echo "  $name: ${dt}s, peak $(peak $L/$name.gpu.csv)"; fi
  echo $dt > $L/$name.seconds; return $rc
}

D0=compat/eq_val; mkdir -p $D0
head -n $NQ "$V2F/data/data_eq/val.jsonl" > $D0/val.jsonl
head -n $((NG * 3)) data_s2/eq_q8/train_labeled.jsonl > $D0/train_labeled.jsonl

echo "=== $(date '+%a %H:%M') model ids ==="
$P4 multigpu/discover.py $(for s in $MODELS; do echo ${s#*:}; done) | tee $L/discover.log

echo; echo "=== $(date '+%a %H:%M') reference: Qwen3-1.7B old stack vs new stack (GPU1) ==="
for v in old:.venv/bin/python new:$P4; do IFS=: read n py <<< "$v"
  CUDA_VISIBLE_DEVICES=1 timed ref_$n $py curve_eval.py --model Qwen/Qwen3-1.7B --data $D0/val.jsonl \
      --run_name ref_q17_$n --out_root results_compat
done
$P4 multigpu/compare_venvs.py results_compat/ref_q17_old/curve_items.jsonl results_compat/ref_q17_new/curve_items.jsonl \
  | tee $L/compare_venvs.log
CUDA_VISIBLE_DEVICES=1 $P4 model_check.py --model Qwen/Qwen3-1.7B --tag compat_q17_new --data $D0/val.jsonl \
  > $L/check_q17_new.log 2>&1 && echo "  model_check Qwen3-1.7B (new stack): OK" || { echo "  model_check Qwen3-1.7B (new stack): FAILED"; tail -n 5 $L/check_q17_new.log; }

for spec in $MODELS; do IFS=: read t m <<< "$spec"
  echo; echo "=== $(date '+%a %H:%M') $m (4-bit) ==="
  grep -q "MISSING $m" $L/discover.log && { echo "  not on Hugging Face under this id, skipped"; continue; }
  D=compat/eq_$t; mkdir -p $D; cp $D0/val.jsonl $D0/train_labeled.jsonl $D/
  echo "  downloading (first time only; not timed)"
  $P4 -c "from huggingface_hub import snapshot_download as s; s('$m')" > $L/${t}_download.log 2>&1 \
    || { echo "  download failed (see $L/${t}_download.log; gated models need accepted terms + huggingface-cli login)"; continue; }

  # 1. what is loaded, prompt format, end-of-turn token, fp32-cast size, LoRA targets (one card, else split)
  MODE=one
  if ! run multigpu/inspect_model.py --model $m --load_in_4bit > $L/${t}_inspect.log 2>&1; then
    echo "  does not load on one card; using both cards for everything"; MODE=split
    run multigpu/inspect_model.py --model $m --load_in_4bit > $L/${t}_inspect.log 2>&1 \
      || { echo "  load FAILED on both cards"; tail -n 5 $L/${t}_inspect.log | sed 's/^/    /'; continue; }
  fi
  echo $MODE > $L/${t}.mode
  grep -E '^\[inspect\] (class|param|input|all non|linear|NOTE|end-of|IDK)' $L/${t}_inspect.log | sed 's/^/  /'
  # 2. raw generations (thinking markers model_check cannot see) and v2's own check
  run multigpu/raw_peek.py --model $m --load_in_4bit --data $D/val.jsonl > $L/${t}_peek.log 2>&1
  grep '^\[peek\] [0-9]' $L/${t}_peek.log | sed 's/^/  /'
  run model_check.py --model $m --tag compat_$t --data $D/val.jsonl --load_in_4bit > $L/${t}_check.log 2>&1 \
    && echo "  model_check: OK" || { echo "  model_check: FAILED"; tail -n 5 $L/${t}_check.log | sed 's/^/    /'; }
  # 3. timing and peak memory
  timed ${t}_load run multigpu/load_only.py --model $m --load_in_4bit
  timed ${t}_eval run curve_eval.py --model $m --load_in_4bit --data $D/val.jsonl \
      --run_name compat_${t} --out_root results_compat --batch_size ${EVAL_BS:-16}
  timed ${t}_probe run probe_knowledge.py --model $m --load_in_4bit --data_dir $D --split val --batch_size ${PROBE_BS:-24}
  [ -s $D/val_labeled.jsonl ] || cp $D/train_labeled.jsonl $D/val_labeled.jsonl
  TRAIN="train_v2.py --model $m --load_in_4bit --data_dir $D --out_root runs_compat --lambda_js 0 --max_idk_frac 0.5 \
      --seed 0 --grad_checkpointing --groups_per_batch 2 --grad_accum 8 --epochs 1 --max_train $NG --eval_every 100000"
  if ! timed ${t}_train run $TRAIN --run_name compat_${t}_$MODE && [ $MODE = one ]; then
    echo "  one card not enough for training; trying both cards"
    MODE=split; echo split-train > $L/${t}.mode
    timed ${t}_train_split run $TRAIN --run_name compat_${t}_split
  fi
done

echo; echo "=== rough full-study estimates per model (load subtracted; extrapolated from short runs) ==="
NTRAIN=$(wc -l < data_s2/eq_q8/train_labeled.jsonl)
for spec in $MODELS; do IFS=: read t m <<< "$spec"
  [ -f $L/${t}_eval.seconds ] && [ -f $L/${t}_load.seconds ] || continue
  ld=$(cat $L/${t}_load.seconds); e=$(( $(cat $L/${t}_eval.seconds) - ld )); p=$(( $(cat $L/${t}_probe.seconds) - ld ))
  tr=$L/${t}_train; [ -f $L/${t}_train_split.seconds ] && tr=$L/${t}_train_split
  r=$(( $(cat $tr.seconds) - ld ))
  awk -v t=$t -v ld=$ld -v e=$e -v p=$p -v r=$r -v nq=$NQ -v ng=$NG -v ntr=$NTRAIN -v tr="$(cat $L/${t}.mode) card(s)" 'BEGIN {
    printf "%s (load %ds): eval %.1f h per 1,900 questions | probe %.1f h | training %.1f h per seed | ran on: %s\n", \
      t, ld, e/nq*1900/3600, p/nq*(ntr+500)/3600, r/ng*ntr*2/3600, tr }'
done
echo "(check each model's inspect/peek logs by eye before Study 4 is written: $L/<tag>_inspect.log, $L/<tag>_peek.log)"
echo "=== COMPAT DONE ==="
