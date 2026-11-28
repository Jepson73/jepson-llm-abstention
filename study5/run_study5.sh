#!/usr/bin/env bash
# v3 Study 5 (PREREG_study5.md): agreement on a second dataset, TriviaQA. The six Study 4 models (Gemma 4
# E2B / E4B / 12B, OLMo 3 7B, Qwen3-4B / 8B), 4-bit, Study 4 recipe, trained and tested on TriviaQA.
#   cd ~/noetherv3 && tmux new -s study5 'bash study5/run_study5.sh 2>&1 | tee -a logs/study5/run.log'
# Stages: 0 checks, 1 TriviaQA reserve 2 + test set, 2 pre-flight + paraphrases, 3 knowledge labels, 4 training, 5 test evaluation,
#         6 PRIMARY analysis, 7 probe data (multi-wording evals + hidden states) and probes, 8 full analysis.
# Resumable and fail-fast: rerun the same command to continue.
cd ~/noetherv3 && source .venv4/bin/activate
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
V2F=$HOME/noether/frozen/gen_final_20261121_1308
SEEDS="0 1"
# tag:model, longest training first so the two GPUs get similar jobs side by side
MODELS="g12:google/gemma-4-12B-it o7:allenai/Olmo-3-7B-Instruct q8:Qwen/Qwen3-8B g4:google/gemma-4-E4B-it q4:Qwen/Qwen3-4B g2:google/gemma-4-E2B-it"
LABELS="g2:Gemma 4 E2B:Gemma:all,g4:Gemma 4 E4B:Gemma:all,g12:Gemma 4 12B:Gemma:all,o7:OLMo 3 7B:OLMo:all,q4:Qwen3-4B:Qwen:all,q8:Qwen3-8B:Qwen:all"
L4="python study4/s4_launch.py"            # every model script runs through the Study 4 launcher (frozen in Study 4)
Q="--load_in_4bit"                         # all Study 4 models are 4-bit
# Inference batch sizes (pre-registered defaults; may be lowered on out-of-memory, record as deviation)
EB="--batch_size ${EVAL_BS:-16}"; PB="--batch_size ${PROBE_BS:-24}"; FB="--batch_size ${FEAT_BS:-8}"
# Training micro-batching (pre-registered: 2 groups x 8 accumulation; TRAIN_GPB1=1 -> 1 x 16, same effective batch)
TG=$( [ -n "${TRAIN_GPB1:-}" ] && echo "--groups_per_batch 1 --grad_accum 16" || echo "--groups_per_batch 2 --grad_accum 8" )
mkdir -p logs/study5 data_s5 results runs checks feats probes
stage() { echo; echo "=== $(date '+%a %H:%M') [study5] $* ==="; }
die() { stage "ERROR: $*  (stopping; rerun to resume)"; exit 1; }
wait_all() { local failed=0; for pid in "$@"; do wait "$pid" || failed=1; done; return $failed; }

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
    wait_all "${P[@]}" || die "$label failed (${names[*]}; logs in logs/study5/)"
    for g in 0 1; do
      [ $((i + g)) -lt ${#pending[@]} ] || break
      m=${pending[$((i + g))]%%|*}; [ -e "$m" ] || die "$label: expected $m after the job finished"
    done
    i=$((i + 2))
  done
}

# ------------------------------------------------------------------ 0. checks
stage "0/8 checks"
FROZEN=$(ls -d frozen/study5_code_*/ 2>/dev/null | sort | tail -n 1); FROZEN=${FROZEN%/}
[ -n "$FROZEN" ] || die "no frozen/study5_code_* release: run 'bash freeze_v3.sh study5' first"
cmp -s PREREG_study5.md "$FROZEN/PREREG_study5.md" || die "PREREG_study5.md differs from $FROZEN"
for f in *.py study5/*.py study5/run_study5.sh; do
  cmp -s "$f" "$FROZEN/code/$f" || die "$f differs from the frozen release $FROZEN"
done
for f in common.py curve_eval.py agreement_analysis.py repara_test.py prepare_data.py probe_knowledge.py \
         train_v2.py evaluate_v2.py model_check.py; do
  cmp -s "$f" "$V2F/code/$f" || die "$f is not byte-identical to v2's frozen copy ($V2F/code/$f)"
done
F3=$(ls -d frozen/study3_code_*/ 2>/dev/null | sort | tail -n 1); F3=${F3%/}
cmp -s study3/fit_probes.py "$F3/code/study3/fit_probes.py" || die "study3/fit_probes.py differs from Study 3's frozen copy"
cmp -s reserve_testset.py "$F3/code/reserve_testset.py" || die "reserve_testset.py differs from Study 3's frozen copy"
F4=$(ls -d frozen/study4_code_*/ 2>/dev/null | sort | tail -n 1); F4=${F4%/}
for f in s4_launch.py eot_check.py extract_features4.py venv4_freeze.txt; do
  cmp -s study4/$f "$F4/code/study4/$f" || die "study4/$f differs from Study 4's frozen copy"
done
pip freeze | cmp -s - study4/venv4_freeze.txt || die ".venv4 packages differ from study4/venv4_freeze.txt"
for d in reserved reserved2 reserved3; do ( cd $d && sha256sum --quiet -c SHA256SUMS ) || die "$d/ checksums do not match"; done
[ -x .venv/bin/python ] || die "missing .venv (needed for the paraphraser, same stack as Studies 1-4)"
for f in train val; do [ -s "$V2F/data/data_tqa/$f.jsonl" ] || die "missing $V2F/data/data_tqa/$f.jsonl"; done
systemctl is-active --quiet ollama ollama-gpu1 ollama-big 2>/dev/null && die "an Ollama service is running; stop it first"
echo "frozen release: $FROZEN | v2 release: $V2F | $(python -c 'import transformers, peft; print("transformers", transformers.__version__, "peft", peft.__version__)')"

# ------------------------------------------------------------------ 1. TriviaQA reserve 2 (probe data) + test set
if [ -d reserved_tqa2 ]; then stage "1/8 TriviaQA reserve 2: already drawn, skipping"
else stage "1/8 drawing TriviaQA reserve 2"; python study5/reserve_tqa2.py || die "TriviaQA reserve 2 failed"; fi
( cd reserved_tqa2 && sha256sum --quiet -c SHA256SUMS ) || die "reserved_tqa2/ checksums do not match"
if [ ! -s data_s5/tqa_test5.jsonl ]; then
  sed -n '2001,4000p' reserved/tqa_reserved.jsonl > data_s5/tqa_test5.jsonl
  [ "$(wc -l < data_s5/tqa_test5.jsonl)" -eq 2000 ] || die "reserved/tqa_reserved.jsonl has fewer than 4000 questions"
fi
# development data: v2's TriviaQA train/val per model (own knowledge labels), 16 v2 val questions for pre-flight
for spec in $MODELS; do IFS=: read t m <<< "$spec"
  mkdir -p data_s5/tqa_$t
  for f in train val; do [ -s data_s5/tqa_$t/$f.jsonl ] || cp "$V2F/data/data_tqa/$f.jsonl" data_s5/tqa_$t/; done
done
[ -s data_s5/dev16.jsonl ] || head -n 16 "$V2F/data/data_tqa/val.jsonl" > data_s5/dev16.jsonl

# ------------------------------------------------------------------ 2. pre-flight per model + Phi paraphrases
para() { echo ".venv/bin/python repara_test.py --data $1 --out data_s5/$2_phi.jsonl --paraphrase_model microsoft/Phi-3.5-mini-instruct --verify --batch_size 12"; }
J=("data_s5/probe_train5_phi.jsonl|logs/study5/repara_train.log|$(para reserved_tqa2/tqa_probe_train5.jsonl probe_train5)"
   "data_s5/test5_phi.jsonl|logs/study5/repara_test_val.log|$(para reserved_tqa2/tqa_probe_val5.jsonl probe_val5) && $(para data_s5/tqa_test5.jsonl test5)")
for spec in $MODELS; do IFS=: read t m <<< "$spec"
  J+=("checks/s5_${t}_preflight.ok|logs/study5/preflight_$t.log|$L4 model_check.py --model $m $Q --tag s5_$t --data data_s5/dev16.jsonl && $L4 study4/eot_check.py --model $m $Q --tag s5_$t --data data_s5/dev16.jsonl && touch checks/s5_${t}_preflight.ok")
done
run_jobs "2/8 pre-flight + paraphrases" "${J[@]}"
[ -s data_s5/probe_val5_phi.jsonl ] || die "missing data_s5/probe_val5_phi.jsonl"
for f in probe_train5 probe_val5 test5; do echo "data_s5/${f}_phi.jsonl: $(wc -l < data_s5/${f}_phi.jsonl) questions"; done
[ "$(wc -l < data_s5/test5_phi.jsonl)" -lt 1000 ] && echo "NOTE: fewer than 1000 test questions: reduced power (pre-registered flag)"
[ -f data_s5/SHA256SUMS ] || { ( cd data_s5 && sha256sum tqa_test5.jsonl probe_train5_phi.jsonl probe_val5_phi.jsonl test5_phi.jsonl > SHA256SUMS ); chmod a-w data_s5/tqa_test5.jsonl data_s5/*_phi.jsonl; }
( cd data_s5 && sha256sum --quiet -c SHA256SUMS ) || die "data_s5 test/probe data changed after it was created"
for spec in $MODELS; do IFS=: read t m <<< "$spec"; grep -h '^\[eot\]' logs/study5/preflight_$t.log; done

# ------------------------------------------------------------------ 3. knowledge labels per model (v2 probe_knowledge)
J=()
for spec in $MODELS; do IFS=: read t m <<< "$spec"
  J+=("data_s5/tqa_$t/train_labeled.jsonl|logs/study5/know_$t.log|$L4 probe_knowledge.py --model $m $Q --data_dir data_s5/tqa_$t --split val $PB && $L4 probe_knowledge.py --model $m $Q --data_dir data_s5/tqa_$t --split train $PB")
done
run_jobs "3/8 knowledge labels" "${J[@]}"
for spec in $MODELS; do IFS=: read t m <<< "$spec"; [ -s data_s5/tqa_$t/val_labeled.jsonl ] || die "missing data_s5/tqa_$t/val_labeled.jsonl"; done

# ------------------------------------------------------------------ 4. abstention training (B, lambda = 0, Study 4 recipe)
J=()
for spec in $MODELS; do IFS=: read t m <<< "$spec"; for s in $SEEDS; do
  J+=("runs/s5_${t}_B_s$s/TRAINING_COMPLETE|logs/study5/train_${t}_s$s.log|$L4 train_v2.py --model $m $Q --data_dir data_s5/tqa_$t --run_name s5_${t}_B_s$s --lambda_js 0 --max_idk_frac 0.5 --seed $s --grad_checkpointing $TG")
done; done
run_jobs "4/8 training" "${J[@]}"

# ------------------------------------------------------------------ 5. test evaluation (multi-wording + greedy)
J=()
for spec in $MODELS; do IFS=: read t m <<< "$spec"
  for s in $SEEDS; do a=runs/s5_${t}_B_s$s/adapter
    J+=("results/s5_${t}_B_s${s}_test/curve_summary.json|logs/study5/curve_${t}_s${s}_test.log|$L4 curve_eval.py --model $m $Q --data data_s5/test5_phi.jsonl --run_name s5_${t}_B_s${s}_test --adapter $a $EB")
  done
done
for spec in $MODELS; do IFS=: read t m <<< "$spec"
  J+=("results/s5_${t}_base_greedy/summary.json|logs/study5/greedy_${t}_base.log|$L4 evaluate_v2.py --model $m $Q --data data_s5/test5_phi.jsonl --run_name s5_${t}_base_greedy $EB")
  for s in $SEEDS; do
    J+=("results/s5_${t}_B_s${s}_greedy/summary.json|logs/study5/greedy_${t}_s$s.log|$L4 evaluate_v2.py --model $m $Q --data data_s5/test5_phi.jsonl --run_name s5_${t}_B_s${s}_greedy --adapter runs/s5_${t}_B_s$s/adapter $EB")
  done
done
run_jobs "5/8 test evaluation" "${J[@]}"

# ------------------------------------------------------------------ 6. PRIMARY analysis
stage "6/8 primary analysis"
python study5/analyze_study5.py --models "$LABELS" --seeds 0,1 --n_boot 2000 --seed 0 \
  --out logs/study5/STUDY5_RESULT_primary || die "primary analysis failed"

# ------------------------------------------------------------------ 7. probe data and probes (secondary)
declare -A SPLIT=( [train]=probe_train5 [val]=probe_val5 [test]=test5 )
J=()
for spec in $MODELS; do IFS=: read t m <<< "$spec"
  for s in $SEEDS; do a=runs/s5_${t}_B_s$s/adapter
    for sp in train val; do run=s5_${t}_B_s${s}_$sp
      J+=("results/$run/curve_summary.json|logs/study5/curve_${t}_s${s}_$sp.log|$L4 curve_eval.py --model $m $Q --data data_s5/${SPLIT[$sp]}_phi.jsonl --run_name $run --adapter $a $EB")
    done
    for sp in train val test; do f=feats/s5_${t}_B_s${s}_$sp
      J+=("$f.npy|logs/study5/feat_${t}_s${s}_$sp.log|$L4 study4/extract_features4.py --model $m $Q --adapter $a --data data_s5/${SPLIT[$sp]}_phi.jsonl --out $f $FB")
    done
  done
done
run_jobs "7/8 probe data" "${J[@]}"
for spec in $MODELS; do IFS=: read t m <<< "$spec"
  for s in $SEEDS; do p=probes/s5_${t}_B_s$s
    [ -f $p.json ] && continue
    stage "7/8 probe $t seed $s"
    python study3/fit_probes.py --feat feats/s5_${t}_B_s$s --curve results/s5_${t}_B_s$s --out $p \
      > logs/study5/probe_${t}_s$s.log 2>&1 || die "probe $t seed $s failed (logs/study5/probe_${t}_s$s.log)"
    tail -n 1 logs/study5/probe_${t}_s$s.log
  done
done

# ------------------------------------------------------------------ 8. full analysis
stage "8/8 full analysis"
python study5/analyze_study5.py --models "$LABELS" --seeds 0,1 --probes --n_boot 2000 --seed 0 \
  --out logs/study5/STUDY5_RESULT || die "analysis failed"
HUB="${HF_HOME:-$HOME/.cache/huggingface}/hub"
for spec in $MODELS microsoft/Phi-3.5-mini-instruct; do m=${spec#*:}; ref="$HUB/models--${m//\//--}/refs/main"
  echo "$m $( [ -f "$ref" ] && cat "$ref" || echo revision-not-found-in-cache)"; done > logs/study5/model_revisions.txt
stage "STUDY 5 DONE"
