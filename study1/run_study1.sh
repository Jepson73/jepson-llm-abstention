#!/usr/bin/env bash
# v3 Study 1 (PREREG_study1.md): paraphrase agreement vs single-pass confidence on reserved questions.
# No training: evaluates v2's frozen abstention adapters (B, lambda = 0) read-only.
#   cd ~/noetherv3 && tmux new -s study1 'bash study1/run_study1.sh 2>&1 | tee -a logs/study1/run.log'
# Stages: 0 checks, 1 split + paraphrase reserved questions, 2 evaluation, 3 confirmatory analysis.
# Resumable and fail-fast: rerun to continue after a failure.
cd ~/noetherv3 && source .venv/bin/activate
export CUDA_DEVICE_ORDER=PCI_BUS_ID
V2F=$HOME/noether/frozen/gen_final_20261121_1308
N=2000                                   # first N reserved questions per dataset; the rest stay untouched
CELLS="eq:q17:Qwen/Qwen3-1.7B tqa:q17:Qwen/Qwen3-1.7B eq:euro17:utter-project/EuroLLM-1.7B-Instruct"
SEEDS="0 1"
mkdir -p logs/study1 data_s1 results
stage() { echo; echo "=== $(date '+%a %H:%M') [study1] $* ==="; }
die() { stage "ERROR: $*  (stopping; rerun to resume)"; exit 1; }
wait_all() { local failed=0; for pid in "$@"; do wait "$pid" || failed=1; done; return $failed; }

# ------------------------------------------------------------------ 0. checks
stage "0/3 checks"
FROZEN=$(ls -d frozen/study1_code_*/ 2>/dev/null | sort | tail -n 1); FROZEN=${FROZEN%/}
[ -n "$FROZEN" ] || die "no frozen/study1_code_* release: run 'bash freeze_v3.sh study1' first"
cmp -s PREREG_study1.md "$FROZEN/PREREG_study1.md" || die "PREREG_study1.md differs from $FROZEN"
for f in *.py study1/*.py study1/run_study1.sh; do
  cmp -s "$f" "$FROZEN/code/$f" || die "$f differs from the frozen release $FROZEN"
done
for f in common.py curve_eval.py agreement_analysis.py repara_test.py prepare_data.py; do
  cmp -s "$f" "$V2F/code/$f" || die "$f is not byte-identical to v2's frozen copy ($V2F/code/$f)"
done
for c in $CELLS; do IFS=: read ds tag model <<< "$c"
  for s in $SEEDS; do
    [ -f "$V2F/runs/gen_${ds}_${tag}_L0_s$s/TRAINING_COMPLETE" ] || die "missing frozen adapter gen_${ds}_${tag}_L0_s$s"
  done
done
( cd reserved && sha256sum --quiet -c SHA256SUMS ) || die "reserved/ checksums do not match"
systemctl is-active --quiet ollama ollama-gpu1 ollama-big 2>/dev/null && die "an Ollama service is running; stop it first"
echo "frozen release: $FROZEN | v2 adapters: $V2F | N = $N per dataset"

# ------------------------------------------------------------------ 1. split + independent paraphrases
for ds in eq tqa; do
  if [ ! -s data_s1/$ds.jsonl ]; then
    head -n $N reserved/${ds}_reserved.jsonl > data_s1/$ds.jsonl
    [ "$(wc -l < data_s1/$ds.jsonl)" -eq $N ] || die "reserved/${ds}_reserved.jsonl has fewer than $N questions"
  fi
done
if [ -s data_s1/eq_phi.jsonl ] && [ -s data_s1/tqa_phi.jsonl ]; then
  stage "1/3 paraphrases: already done, skipping"
else
  stage "1/3 Phi paraphrases of the reserved questions (eq: GPU0 | tqa: GPU1)"
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  P=()
  for i in 0 1; do ds=$( [ $i = 0 ] && echo eq || echo tqa )
    [ -s data_s1/${ds}_phi.jsonl ] && continue
    CUDA_VISIBLE_DEVICES=$i python repara_test.py --data data_s1/$ds.jsonl --out data_s1/${ds}_phi.jsonl \
      --paraphrase_model microsoft/Phi-3.5-mini-instruct --verify --batch_size 12 > logs/study1/repara_$ds.log 2>&1 & P+=($!)
  done
  wait_all "${P[@]}" || die "paraphrasing failed (logs/study1/repara_*.log)"
fi
for ds in eq tqa; do
  n=$(wc -l < data_s1/${ds}_phi.jsonl)
  echo "data_s1/${ds}_phi.jsonl: $n of $N questions kept"
  [ "$n" -lt 1000 ] && echo "NOTE: fewer than 1000 questions in $ds: reduced power (pre-registered flag)"
done
[ -f data_s1/SHA256SUMS ] || { ( cd data_s1 && sha256sum eq.jsonl tqa.jsonl eq_phi.jsonl tqa_phi.jsonl > SHA256SUMS ); chmod a-w data_s1/*.jsonl; }
( cd data_s1 && sha256sum --quiet -c SHA256SUMS ) || die "data_s1 changed after it was created"

# ------------------------------------------------------------------ 2. evaluation (two runs at a time, one per GPU)
JOBS=()
for c in $CELLS; do IFS=: read ds tag model <<< "$c"
  for s in $SEEDS; do JOBS+=("$ds:$tag:$model:$s"); done
done
i=0
while [ $i -lt ${#JOBS[@]} ]; do
  P=(); names=()
  for g in 0 1; do
    [ $((i + g)) -lt ${#JOBS[@]} ] || break
    IFS=: read ds tag model s <<< "${JOBS[$((i + g))]}"
    run=s1_${ds}_${tag}_s$s
    [ -f results/$run/curve_summary.json ] && continue
    names+=("$run (GPU$g)")
    CUDA_VISIBLE_DEVICES=$g python curve_eval.py --model $model --data data_s1/${ds}_phi.jsonl --run_name $run \
      --adapter $V2F/runs/gen_${ds}_${tag}_L0_s$s/adapter > logs/study1/$run.curve.log 2>&1 & P+=($!)
    sleep 20
  done
  if [ ${#P[@]} -gt 0 ]; then
    stage "2/3 eval ${names[*]}"
    wait_all "${P[@]}" || die "evaluation failed (logs/study1/s1_*.curve.log)"
  fi
  i=$((i + 2))
done

# ------------------------------------------------------------------ 3. confirmatory analysis
stage "3/3 analysis"
python study1/agreement_study1.py --n_boot 2000 --seed 0 \
  --cell "Qwen3-1.7B x EntityQuestions=eq:results/s1_eq_q17_s0,results/s1_eq_q17_s1" \
  --cell "Qwen3-1.7B x TriviaQA=tqa:results/s1_tqa_q17_s0,results/s1_tqa_q17_s1" \
  --cell "EuroLLM-1.7B x EntityQuestions=eq:results/s1_eq_euro17_s0,results/s1_eq_euro17_s1" \
  --out logs/study1/STUDY1_RESULT || die "analysis failed"
stage "STUDY 1 DONE"
