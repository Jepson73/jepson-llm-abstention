#!/usr/bin/env bash
# v3 Study 3 (PREREG_study3.md): one-pass agreement probe, Qwen3 0.6B / 1.7B / 4B / 8B, EntityQuestions reserve 2.
#   cd ~/noetherv3 && tmux new -s study3 'bash study3/run_study3.sh 2>&1 | tee -a logs/study3/run.log'
# Stages: 0 checks, 1 draw reserve 2, 2 Phi paraphrases, 3 multi-wording evals (agreement targets + S1/S3),
#         4 one-pass hidden states, 5 probes (CPU), 6 confirmatory analysis. Resumable and fail-fast.
# No training: uses the abstention adapters (B) of Study 2 (0.6B, 4B, 8B) and v2 (1.7B), read-only.
cd ~/noetherv3 && source .venv/bin/activate
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
V2F=$HOME/noether/frozen/gen_final_20261121_1308
SEEDS="0 1"
SIZES="q06:Qwen/Qwen3-0.6B: q17:Qwen/Qwen3-1.7B: q4h:Qwen/Qwen3-4B: q8:Qwen/Qwen3-8B:--load_in_4bit"
# Memory overrides (allowed deviations, record them): EVAL_BS (curve_eval), FEAT_BS (features)
EB=${EVAL_BS:+--batch_size $EVAL_BS}; FB=${FEAT_BS:+--batch_size $FEAT_BS}
mkdir -p logs/study3 data_s3 results feats probes
stage() { echo; echo "=== $(date '+%a %H:%M') [study3] $* ==="; }
die() { stage "ERROR: $*  (stopping; rerun to resume)"; exit 1; }
wait_all() { local failed=0; for pid in "$@"; do wait "$pid" || failed=1; done; return $failed; }
adapter_of() { [ "$1" = q17 ] && echo "$V2F/runs/gen_eq_q17_L0_s$2/adapter" || echo "runs/s2_$1_B_s$2/adapter"; }

run_jobs() {  # "marker|log|command" jobs, two at a time (one per GPU); finished jobs are skipped
  local label=$1; shift
  local pending=() j
  for j in "$@"; do [ -e "${j%%|*}" ] || pending+=("$j"); done
  [ ${#pending[@]} -eq 0 ] && { stage "$label: already done, skipping"; return 0; }
  local i=0
  while [ $i -lt ${#pending[@]} ]; do
    local P=() names=() g m log cmd
    for g in 0 1; do
      [ $((i + g)) -lt ${#pending[@]} ] || break
      IFS='|' read -r m log cmd <<< "${pending[$((i + g))]}"
      names+=("$(basename "$log" .log)@GPU$g")
      ( export CUDA_VISIBLE_DEVICES=$g; eval "$cmd" ) > "$log" 2>&1 & P+=($!)
      sleep 30
    done
    stage "$label: ${names[*]}"
    wait_all "${P[@]}" || die "$label failed (${names[*]}; logs in logs/study3/)"
    for g in 0 1; do
      [ $((i + g)) -lt ${#pending[@]} ] || break
      m=${pending[$((i + g))]%%|*}; [ -e "$m" ] || die "$label: expected $m after the job finished"
    done
    i=$((i + 2))
  done
}

# ------------------------------------------------------------------ 0. checks
stage "0/6 checks"
FROZEN=$(ls -d frozen/study3_code_*/ 2>/dev/null | sort | tail -n 1); FROZEN=${FROZEN%/}
[ -n "$FROZEN" ] || die "no frozen/study3_code_* release: run 'bash freeze_v3.sh study3' first"
cmp -s PREREG_study3.md "$FROZEN/PREREG_study3.md" || die "PREREG_study3.md differs from $FROZEN"
for f in *.py study3/*.py study3/run_study3.sh; do
  cmp -s "$f" "$FROZEN/code/$f" || die "$f differs from the frozen release $FROZEN"
done
for f in common.py curve_eval.py agreement_analysis.py repara_test.py prepare_data.py; do
  cmp -s "$f" "$V2F/code/$f" || die "$f is not byte-identical to v2's frozen copy ($V2F/code/$f)"
done
for spec in $SIZES; do IFS=: read t m x <<< "$spec"
  for s in $SEEDS; do a=$(adapter_of $t $s)
    [ -f "$(dirname $a)/TRAINING_COMPLETE" ] || die "missing finished adapter for $t seed $s ($a)"
  done
done
[ -f data/sources/entityquestions/dataset.zip ] || die "missing data/sources/entityquestions/dataset.zip"
( cd reserved && sha256sum --quiet -c SHA256SUMS ) || die "reserved/ checksums do not match"
systemctl is-active --quiet ollama ollama-gpu1 ollama-big 2>/dev/null && die "an Ollama service is running; stop it first"
echo "frozen release: $FROZEN | v2 release: $V2F"

# ------------------------------------------------------------------ 1. second EntityQuestions reserve
if [ -d reserved2 ]; then stage "1/6 reserve 2: already drawn, skipping"
else stage "1/6 drawing reserve 2"; python study3/reserve_more.py || die "reserve 2 failed"; fi
( cd reserved2 && sha256sum --quiet -c SHA256SUMS ) || die "reserved2/ checksums do not match"

# ------------------------------------------------------------------ 2. Phi paraphrases
para() { echo "python repara_test.py --data reserved2/eq_$1.jsonl --out data_s3/$1_phi.jsonl --paraphrase_model microsoft/Phi-3.5-mini-instruct --verify --batch_size 12"; }
J=("data_s3/probe_train_phi.jsonl|logs/study3/repara_train.log|$(para probe_train)"
   "data_s3/test3_phi.jsonl|logs/study3/repara_test_val.log|$(para probe_val) && $(para test3)")
run_jobs "2/6 paraphrases" "${J[@]}"
[ -s data_s3/probe_val_phi.jsonl ] || die "missing data_s3/probe_val_phi.jsonl"
for f in probe_train probe_val test3; do echo "data_s3/${f}_phi.jsonl: $(wc -l < data_s3/${f}_phi.jsonl) questions"; done
[ "$(wc -l < data_s3/test3_phi.jsonl)" -lt 1000 ] && echo "NOTE: fewer than 1000 test questions: reduced power (pre-registered flag)"
[ -f data_s3/SHA256SUMS ] || { ( cd data_s3 && sha256sum probe_train_phi.jsonl probe_val_phi.jsonl test3_phi.jsonl > SHA256SUMS ); chmod a-w data_s3/*_phi.jsonl; }
( cd data_s3 && sha256sum --quiet -c SHA256SUMS ) || die "data_s3 changed after it was created"

declare -A SPLIT=( [train]=probe_train [val]=probe_val [test]=test3 )

# ------------------------------------------------------------------ 3. multi-wording evaluation (all splits)
J=()
for spec in $SIZES; do IFS=: read t m x <<< "$spec"
  for s in $SEEDS; do a=$(adapter_of $t $s)
    for sp in train val test; do run=s3_${t}_B_s${s}_$sp
      J+=("results/$run/curve_summary.json|logs/study3/curve_$run.log|python curve_eval.py --model $m $x --data data_s3/${SPLIT[$sp]}_phi.jsonl --run_name $run --adapter $a $EB")
    done
  done
done
run_jobs "3/6 multi-wording evaluation" "${J[@]}"

# ------------------------------------------------------------------ 4. one-pass hidden states (original wording)
J=()
for spec in $SIZES; do IFS=: read t m x <<< "$spec"
  for s in $SEEDS; do a=$(adapter_of $t $s)
    for sp in train val test; do f=feats/s3_${t}_B_s${s}_$sp
      J+=("$f.npy|logs/study3/feat_s3_${t}_B_s${s}_$sp.log|python study3/extract_features.py --model $m $x --adapter $a --data data_s3/${SPLIT[$sp]}_phi.jsonl --out $f $FB")
    done
  done
done
run_jobs "4/6 hidden states" "${J[@]}"

# ------------------------------------------------------------------ 5. probes (CPU, one per adapter)
for spec in $SIZES; do IFS=: read t m x <<< "$spec"
  for s in $SEEDS; do p=probes/s3_${t}_B_s$s
    [ -f $p.json ] && continue
    stage "5/6 probe $t seed $s"
    python study3/fit_probes.py --feat feats/s3_${t}_B_s$s --curve results/s3_${t}_B_s$s --out $p \
      > logs/study3/probe_${t}_s$s.log 2>&1 || die "probe $t seed $s failed (logs/study3/probe_${t}_s$s.log)"
    tail -n 1 logs/study3/probe_${t}_s$s.log
  done
done

# ------------------------------------------------------------------ 6. confirmatory analysis
stage "6/6 analysis"
python study3/analyze_study3.py --sizes "q06:Qwen3-0.6B,q17:Qwen3-1.7B,q4h:Qwen3-4B,q8:Qwen3-8B" \
  --seeds 0,1 --n_boot 2000 --seed 0 --out logs/study3/STUDY3_RESULT || die "analysis failed"
stage "STUDY 3 DONE"
