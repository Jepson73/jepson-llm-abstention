#!/usr/bin/env bash
# v3 Study 2 (PREREG_study2.md): agreement gain across model size, Qwen3 0.6B / 1.7B / 4B / 8B on EntityQuestions.
#   cd ~/noetherv3 && tmux new -s study2 'bash study2/run_study2.sh 2>&1 | tee -a logs/study2/run.log'
# Stages: 0 checks, 1 model checks, 2 test paraphrases + knowledge probes, 3 abstention training (B),
#         4 evaluation, 5 confirmatory analysis. Resumable and fail-fast: rerun to continue.
# Qwen3-1.7B reuses v2's frozen B adapters (same recipe and training data); the other sizes are trained here.
cd ~/noetherv3 && source .venv/bin/activate
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
V2F=$HOME/noether/frozen/gen_final_20261121_1308
SEEDS="0 1"
# Memory overrides (pre-registered as allowed deviations; record them): PROBE_BS / EVAL_BS lower inference
# batch sizes; TRAIN_SPLIT=1 halves groups per step and doubles accumulation (same effective batch).
PB=${PROBE_BS:+--batch_size $PROBE_BS}; EB=${EVAL_BS:+--batch_size $EVAL_BS}
TS=$( [ -n "${TRAIN_SPLIT:-}" ] && echo "--groups_per_batch 2 --grad_accum 8" )
# tag:model:extra-flags   (8B needs 4-bit QLoRA to fit 12 GB; pre-registered)
SIZES="q06:Qwen/Qwen3-0.6B: q17:Qwen/Qwen3-1.7B: q4h:Qwen/Qwen3-4B: q8:Qwen/Qwen3-8B:--load_in_4bit"
TRAIN="q06 q4h q8"
TEST=data_s2/eq_test_phi.jsonl
mkdir -p logs/study2 data_s2 results runs checks
stage() { echo; echo "=== $(date '+%a %H:%M') [study2] $* ==="; }
die() { stage "ERROR: $*  (stopping; rerun to resume)"; exit 1; }
wait_all() { local failed=0; for pid in "$@"; do wait "$pid" || failed=1; done; return $failed; }
model_of() { for s in $SIZES; do IFS=: read t m x <<< "$s"; [ "$t" = "$1" ] && echo "$m"; done; }
extra_of() { for s in $SIZES; do IFS=: read t m x <<< "$s"; [ "$t" = "$1" ] && echo "$x"; done; }
adapter_of() {  # tag seed
  [ "$1" = q17 ] && echo "$V2F/runs/gen_eq_q17_L0_s$2/adapter" || echo "runs/s2_$1_B_s$2/adapter"
}

# Run "marker|log|command" jobs two at a time, one per GPU; jobs whose marker exists are skipped.
run_jobs() {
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
    wait_all "${P[@]}" || die "$label failed (${names[*]}; logs in logs/study2/)"
    for g in 0 1; do
      [ $((i + g)) -lt ${#pending[@]} ] || break
      m=${pending[$((i + g))]%%|*}; [ -e "$m" ] || die "$label: expected $m after the job finished"
    done
    i=$((i + 2))
  done
}

# ------------------------------------------------------------------ 0. checks
stage "0/5 checks"
FROZEN=$(ls -d frozen/study2_code_*/ 2>/dev/null | sort | tail -n 1); FROZEN=${FROZEN%/}
[ -n "$FROZEN" ] || die "no frozen/study2_code_* release: run 'bash freeze_v3.sh study2' first"
cmp -s PREREG_study2.md "$FROZEN/PREREG_study2.md" || die "PREREG_study2.md differs from $FROZEN"
for f in *.py study2/*.py study2/run_study2.sh; do
  cmp -s "$f" "$FROZEN/code/$f" || die "$f differs from the frozen release $FROZEN"
done
for f in common.py curve_eval.py agreement_analysis.py repara_test.py prepare_data.py probe_knowledge.py \
         train_v2.py evaluate_v2.py model_check.py; do
  cmp -s "$f" "$V2F/code/$f" || die "$f is not byte-identical to v2's frozen copy ($V2F/code/$f)"
done
for s in $SEEDS; do [ -f "$V2F/runs/gen_eq_q17_L0_s$s/TRAINING_COMPLETE" ] || die "missing frozen adapter gen_eq_q17_L0_s$s"; done
for f in train val; do [ -s "$V2F/data/data_eq/$f.jsonl" ] || die "missing $V2F/data/data_eq/$f.jsonl"; done
( cd reserved && sha256sum --quiet -c SHA256SUMS ) || die "reserved/ checksums do not match"
systemctl is-active --quiet ollama ollama-gpu1 ollama-big 2>/dev/null && die "an Ollama service is running; stop it first"
echo "frozen release: $FROZEN | v2 release: $V2F"

# test questions: EntityQuestions reserve 2001-4000 (Study 1 used 1-2000)
if [ ! -s data_s2/eq_test.jsonl ]; then
  sed -n '2001,4000p' reserved/eq_reserved.jsonl > data_s2/eq_test.jsonl
  [ "$(wc -l < data_s2/eq_test.jsonl)" -eq 2000 ] || die "reserved/eq_reserved.jsonl has fewer than 4000 questions"
fi
# training data: v2's EntityQuestions train/val questions, one copy per size for its own knowledge labels
for t in $TRAIN; do
  mkdir -p data_s2/eq_$t
  for f in train val; do [ -s data_s2/eq_$t/$f.jsonl ] || cp "$V2F/data/data_eq/$f.jsonl" data_s2/eq_$t/; done
done

# ------------------------------------------------------------------ 1. model checks
J=()
for t in $TRAIN; do
  J+=("checks/$t.json|logs/study2/model_check_$t.log|python model_check.py --model $(model_of $t) --tag $t --data data_s2/eq_$t/val.jsonl $(extra_of $t)")
done
run_jobs "1/5 model checks" "${J[@]}"

# ------------------------------------------------------------------ 2. test paraphrases + knowledge probes
J=("$TEST|logs/study2/repara_eq.log|python repara_test.py --data data_s2/eq_test.jsonl --out $TEST --paraphrase_model microsoft/Phi-3.5-mini-instruct --verify --batch_size 12")
for t in $TRAIN; do
  J+=("data_s2/eq_$t/train_labeled.jsonl|logs/study2/probe_$t.log|python probe_knowledge.py --model $(model_of $t) $(extra_of $t) --data_dir data_s2/eq_$t --split val $PB && python probe_knowledge.py --model $(model_of $t) $(extra_of $t) --data_dir data_s2/eq_$t --split train $PB")
done
run_jobs "2/5 test paraphrases + probes" "${J[@]}"
n=$(wc -l < $TEST); echo "$TEST: $n of 2000 questions kept"
[ "$n" -lt 1000 ] && echo "NOTE: fewer than 1000 test questions: reduced power (pre-registered flag)"
[ -f data_s2/SHA256SUMS ] || { ( cd data_s2 && sha256sum eq_test.jsonl eq_test_phi.jsonl > SHA256SUMS ); chmod a-w data_s2/eq_test*.jsonl; }
( cd data_s2 && sha256sum --quiet -c SHA256SUMS ) || die "test data changed after it was created"
for t in $TRAIN; do [ -s data_s2/eq_$t/val_labeled.jsonl ] || die "missing data_s2/eq_$t/val_labeled.jsonl"; done

# ------------------------------------------------------------------ 3. abstention training (B, lambda = 0, v2 recipe)
J=()
for t in $TRAIN; do for s in $SEEDS; do
  J+=("runs/s2_${t}_B_s$s/TRAINING_COMPLETE|logs/study2/train_${t}_s$s.log|python train_v2.py --model $(model_of $t) $(extra_of $t) --data_dir data_s2/eq_$t --run_name s2_${t}_B_s$s --lambda_js 0 --max_idk_frac 0.5 --seed $s --grad_checkpointing $TS")
done; done
run_jobs "3/5 training" "${J[@]}"

# ------------------------------------------------------------------ 4. evaluation
J=()
for spec in $SIZES; do IFS=: read t m x <<< "$spec"
  J+=("results/s2_${t}_base_greedy/summary.json|logs/study2/eval_${t}_base_greedy.log|python evaluate_v2.py --model $m $x --data $TEST --run_name s2_${t}_base_greedy $EB")
  for s in $SEEDS; do
    a=$(adapter_of $t $s)
    J+=("results/s2_${t}_B_s$s/curve_summary.json|logs/study2/eval_${t}_B_s$s.curve.log|python curve_eval.py --model $m $x --data $TEST --run_name s2_${t}_B_s$s --adapter $a $EB")
    J+=("results/s2_${t}_B_s${s}_greedy/summary.json|logs/study2/eval_${t}_B_s$s.greedy.log|python evaluate_v2.py --model $m $x --data $TEST --run_name s2_${t}_B_s${s}_greedy --adapter $a $EB")
  done
done
run_jobs "4/5 evaluation" "${J[@]}"

# ------------------------------------------------------------------ 5. confirmatory analysis
stage "5/5 analysis"
python study2/scale_study2.py --sizes "q06:Qwen3-0.6B:0.6,q17:Qwen3-1.7B:1.7,q4h:Qwen3-4B:4,q8:Qwen3-8B:8" \
  --seeds 0,1 --n_boot 2000 --seed 0 --out logs/study2/STUDY2_RESULT || die "analysis failed"
HUB="${HF_HOME:-$HOME/.cache/huggingface}/hub"
for spec in $SIZES; do IFS=: read t m x <<< "$spec"; ref="$HUB/models--${m//\//--}/refs/main"
  echo "$m $( [ -f "$ref" ] && cat "$ref" || echo revision-not-found-in-cache)"; done > logs/study2/model_revisions.txt
stage "STUDY 2 DONE"
