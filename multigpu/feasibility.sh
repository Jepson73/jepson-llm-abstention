#!/usr/bin/env bash
# Feasibility test, NOT a study: can Qwen3-14B and Qwen3-32B (4-bit) run the v2/v3 pipeline on both 3060s,
# how much memory does each step peak at, and roughly how long would a full study take?
# Uses only development data already seen in v2 (v2's EntityQuestions validation questions, 8B knowledge
# labels as stand-ins for training). No reserved or test questions are touched. Produces no results.
#   cd ~/noetherv3 && tmux new -s feas 'bash multigpu/feasibility.sh 2>&1 | tee logs/feasibility/run.log'
cd ~/noetherv3 && source .venv/bin/activate
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
V2F=$HOME/noether/frozen/gen_final_20261121_1308
MODELS=${MODELS:-"q14:Qwen/Qwen3-14B q32:Qwen/Qwen3-32B"}
NQ=40          # questions for eval and probe timing
NG=48          # training groups for timing
L=logs/feasibility; mkdir -p $L feas results_feas runs_feas
systemctl is-active --quiet ollama ollama-gpu1 ollama-big 2>/dev/null && { echo "stop Ollama first"; exit 1; }
[ -s data_s2/eq_q8/train_labeled.jsonl ] || { echo "missing data_s2/eq_q8/train_labeled.jsonl (Study 2)"; exit 1; }

peak() {  # peak MiB per GPU from a sampler log
  awk -F', ' '{ if ($2 > m[$1]) m[$1] = $2 } END { for (g in m) printf "GPU%s %s MiB  ", g, m[g] }' "$1"
}
timed() {  # name, command...  -> runs with a memory sampler, prints seconds and peak memory
  local name=$1; shift
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -lms 1000 > $L/$name.gpu.csv &
  local smi=$! t0=$(date +%s)
  "$@" > $L/$name.log 2>&1; local rc=$?
  local dt=$(( $(date +%s) - t0 )); kill $smi 2>/dev/null; wait $smi 2>/dev/null
  if [ $rc -ne 0 ]; then echo "  $name: FAILED after ${dt}s (see $L/$name.log)"; tail -n 3 $L/$name.log | sed 's/^/    /'
  else echo "  $name: ${dt}s, peak $(peak $L/$name.gpu.csv)"; fi
  echo $dt > $L/$name.seconds
  return $rc
}

for spec in $MODELS; do IFS=: read t m <<< "$spec"
  echo; echo "=== $(date '+%a %H:%M') $m (4-bit, split over both GPUs) ==="
  D=feas/eq_$t; mkdir -p $D
  head -n $NQ "$V2F/data/data_eq/val.jsonl" > $D/val.jsonl
  head -n $((NG * 3)) data_s2/eq_q8/train_labeled.jsonl > $D/train_labeled.jsonl   # stand-in labels (8B)

  echo "  downloading $m (first time only; not timed)"
  python -c "from huggingface_hub import snapshot_download as s; s('$m')" > $L/${t}_download.log 2>&1 \
    || { echo "  download failed (see $L/${t}_download.log)"; continue; }
  timed ${t}_load python multigpu/launch.py multigpu/load_only.py --model $m --load_in_4bit || continue
  timed ${t}_eval python multigpu/launch.py curve_eval.py --model $m --load_in_4bit \
      --data $D/val.jsonl --run_name feas_${t} --out_root results_feas
  timed ${t}_probe python multigpu/launch.py probe_knowledge.py --model $m --load_in_4bit \
      --data_dir $D --split val
  [ -s $D/val_labeled.jsonl ] || cp $D/train_labeled.jsonl $D/val_labeled.jsonl
  timed ${t}_train python multigpu/launch.py train_v2.py --model $m --load_in_4bit --data_dir $D \
      --run_name feas_${t} --out_root runs_feas --lambda_js 0 --max_idk_frac 0.5 --seed 0 \
      --grad_checkpointing --groups_per_batch 2 --grad_accum 8 --epochs 1 --max_train $NG --eval_every 100000
done

echo; echo "=== rough full-study estimates (model load time subtracted; extrapolated from short runs) ==="
NTRAIN=$(wc -l < data_s2/eq_q8/train_labeled.jsonl)
for spec in $MODELS; do IFS=: read t m <<< "$spec"
  [ -f $L/${t}_eval.seconds ] || continue
  ld=$(cat $L/${t}_load.seconds)
  e=$(( $(cat $L/${t}_eval.seconds) - ld )); p=$(( $(cat $L/${t}_probe.seconds) - ld )); r=$(( $(cat $L/${t}_train.seconds) - ld ))
  awk -v t=$t -v ld=$ld -v e=$e -v p=$p -v r=$r -v nq=$NQ -v ng=$NG -v ntr=$NTRAIN 'BEGIN {
    printf "%s (load %ds): eval %.1f h per 1,900 test questions | knowledge probe %.1f h for %d train+val questions | ", \
      t, ld, e/nq*1900/3600, p/nq*(ntr+500)/3600, ntr+500
    printf "training %.1f h per seed (2 epochs, %d questions, before IDK balancing)\n", r/ng*ntr*2/3600, ntr }'
done
echo "(single-GPU-sized jobs run two at a time; these split jobs run one at a time)"
echo "=== FEASIBILITY DONE ==="
