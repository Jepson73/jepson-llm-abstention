#!/usr/bin/env bash
# v3 Study 4 (PREREG_study4.md): agreement across model families. Gemma 4 E2B / E4B / 12B and OLMo 3 7B
# (new families), Qwen3-4B / 8B (reference), all 4-bit, Study 4 recipe, EntityQuestions reserve 3.
#   cd ~/noetherv3 && tmux new -s study4 'bash study4/run_study4.sh 2>&1 | tee -a logs/study4/run.log'
# Stages: 0 checks, 1 reserve 3, 2 pre-flight + paraphrases, 3 knowledge labels, 4 training, 5 test evaluation,
#         6 PRIMARY analysis, 7 probe data (multi-wording evals + hidden states) and probes, 8 full analysis.
# Resumable and fail-fast: rerun the same command to continue.
cd ~/noetherv3 && source .venv4/bin/activate
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
V2F=$HOME/noether/frozen/gen_final_20261121_1308
SEEDS="0 1"
# tag:model, longest training first so the two GPUs get similar jobs side by side
MODELS="g12:google/gemma-4-12B-it o7:allenai/Olmo-3-7B-Instruct q8:Qwen/Qwen3-8B g4:google/gemma-4-E4B-it q4:Qwen/Qwen3-4B g2:google/gemma-4-E2B-it"
LABELS="g2:Gemma 4 E2B:Gemma:new,g4:Gemma 4 E4B:Gemma:new,g12:Gemma 4 12B:Gemma:new,o7:OLMo 3 7B:OLMo:new,q4:Qwen3-4B:Qwen:ref,q8:Qwen3-8B:Qwen:ref"
L4="python study4/s4_launch.py"            # every model script runs through the Study 4 launcher
Q="--load_in_4bit"                         # all Study 4 models are 4-bit
# Inference batch sizes (pre-registered defaults; may be lowered on out-of-memory, record as deviation)
EB="--batch_size ${EVAL_BS:-16}"; PB="--batch_size ${PROBE_BS:-24}"; FB="--batch_size ${FEAT_BS:-8}"
# Training micro-batching (pre-registered: 2 groups x 8 accumulation; TRAIN_GPB1=1 -> 1 x 16, same effective batch)
TG=$( [ -n "${TRAIN_GPB1:-}" ] && echo "--groups_per_batch 1 --grad_accum 16" || echo "--groups_per_batch 2 --grad_accum 8" )
mkdir -p logs/study4 data_s4 results runs checks feats probes
stage() { echo; echo "=== $(date '+%a %H:%M') [study4] $* ==="; }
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
    wait_all "${P[@]}" || die "$label failed (${names[*]}; logs in logs/study4/)"
    for g in 0 1; do
      [ $((i + g)) -lt ${#pending[@]} ] || break
      m=${pending[$((i + g))]%%|*}; [ -e "$m" ] || die "$label: expected $m after the job finished"
    done
    i=$((i + 2))
  done
}

# ------------------------------------------------------------------ 0. checks
stage "0/8 checks"
FROZEN=$(ls -d frozen/study4_code_*/ 2>/dev/null | sort | tail -n 1); FROZEN=${FROZEN%/}
[ -n "$FROZEN" ] || die "no frozen/study4_code_* release: run 'bash freeze_v3.sh study4' first"
cmp -s PREREG_study4.md "$FROZEN/PREREG_study4.md" || die "PREREG_study4.md differs from $FROZEN"
for f in *.py study4/*.py study4/run_study4.sh study4/venv4_freeze.txt; do
  cmp -s "$f" "$FROZEN/code/$f" || die "$f differs from the frozen release $FROZEN"
done
for f in common.py curve_eval.py agreement_analysis.py repara_test.py prepare_data.py probe_knowledge.py \
         train_v2.py evaluate_v2.py model_check.py; do
  cmp -s "$f" "$V2F/code/$f" || die "$f is not byte-identical to v2's frozen copy ($V2F/code/$f)"
done
F3=$(ls -d frozen/study3_code_*/ 2>/dev/null | sort | tail -n 1); F3=${F3%/}
cmp -s study3/fit_probes.py "$F3/code/study3/fit_probes.py" || die "study3/fit_probes.py differs from Study 3's frozen copy"
cmp -s reserve_testset.py "$F3/code/reserve_testset.py" || die "reserve_testset.py differs from Study 3's frozen copy"
pip freeze | cmp -s - study4/venv4_freeze.txt || die ".venv4 packages differ from study4/venv4_freeze.txt"
( cd reserved && sha256sum --quiet -c SHA256SUMS ) || die "reserved/ checksums do not match"
( cd reserved2 && sha256sum --quiet -c SHA256SUMS ) || die "reserved2/ checksums do not match"
[ -f data/sources/entityquestions/dataset.zip ] || die "missing data/sources/entityquestions/dataset.zip"
[ -x .venv/bin/python ] || die "missing .venv (needed for the paraphraser, same stack as Studies 1-3)"
for f in train val; do [ -s "$V2F/data/data_eq/$f.jsonl" ] || die "missing $V2F/data/data_eq/$f.jsonl"; done
systemctl is-active --quiet ollama ollama-gpu1 ollama-big 2>/dev/null && die "an Ollama service is running; stop it first"
echo "frozen release: $FROZEN | v2 release: $V2F | $(python -c 'import transformers, peft; print("transformers", transformers.__version__, "peft", peft.__version__)')"

# ------------------------------------------------------------------ 1. third EntityQuestions reserve
if [ -d reserved3 ]; then stage "1/8 reserve 3: already drawn, skipping"
else stage "1/8 drawing reserve 3"; python study4/reserve_third.py || die "reserve 3 failed"; fi
( cd reserved3 && sha256sum --quiet -c SHA256SUMS ) || die "reserved3/ checksums do not match"

# development data: v2's EntityQuestions train/val per model (own knowledge labels), 16 v2 val questions for pre-flight
for spec in $MODELS; do IFS=: read t m <<< "$spec"
  mkdir -p data_s4/eq_$t
  for f in train val; do [ -s data_s4/eq_$t/$f.jsonl ] || cp "$V2F/data/data_eq/$f.jsonl" data_s4/eq_$t/; done
done
[ -s data_s4/dev16.jsonl ] || head -n 16 "$V2F/data/data_eq/val.jsonl" > data_s4/dev16.jsonl

# ------------------------------------------------------------------ 2. pre-flight per model + Phi paraphrases
para() { echo ".venv/bin/python repara_test.py --data reserved3/eq_$1.jsonl --out data_s4/$1_phi.jsonl --paraphrase_model microsoft/Phi-3.5-mini-instruct --verify --batch_size 12"; }
J=("data_s4/probe_train4_phi.jsonl|logs/study4/repara_train.log|$(para probe_train4)"
   "data_s4/test4_phi.jsonl|logs/study4/repara_test_val.log|$(para probe_val4) && $(para test4)")
for spec in $MODELS; do IFS=: read t m <<< "$spec"
  J+=("checks/s4_${t}_preflight.ok|logs/study4/preflight_$t.log|$L4 model_check.py --model $m $Q --tag s4_$t --data data_s4/dev16.jsonl && $L4 study4/eot_check.py --model $m $Q --tag s4_$t --data data_s4/dev16.jsonl && $L4 study4/extract_features4.py --model $m $Q --data data_s4/dev16.jsonl --out feats/s4smoke_$t --batch_size 4 && touch checks/s4_${t}_preflight.ok")
done
run_jobs "2/8 pre-flight + paraphrases" "${J[@]}"
[ -s data_s4/probe_val4_phi.jsonl ] || die "missing data_s4/probe_val4_phi.jsonl"
for f in probe_train4 probe_val4 test4; do echo "data_s4/${f}_phi.jsonl: $(wc -l < data_s4/${f}_phi.jsonl) questions"; done
[ "$(wc -l < data_s4/test4_phi.jsonl)" -lt 1000 ] && echo "NOTE: fewer than 1000 test questions: reduced power (pre-registered flag)"
[ -f data_s4/SHA256SUMS ] || { ( cd data_s4 && sha256sum probe_train4_phi.jsonl probe_val4_phi.jsonl test4_phi.jsonl > SHA256SUMS ); chmod a-w data_s4/*_phi.jsonl; }
( cd data_s4 && sha256sum --quiet -c SHA256SUMS ) || die "data_s4 test/probe data changed after it was created"
for spec in $MODELS; do IFS=: read t m <<< "$spec"; grep -h '^\[eot\]' logs/study4/preflight_$t.log; done

# ------------------------------------------------------------------ 3. knowledge labels per model (v2 probe_knowledge)
J=()
for spec in $MODELS; do IFS=: read t m <<< "$spec"
  J+=("data_s4/eq_$t/train_labeled.jsonl|logs/study4/know_$t.log|$L4 probe_knowledge.py --model $m $Q --data_dir data_s4/eq_$t --split val $PB && $L4 probe_knowledge.py --model $m $Q --data_dir data_s4/eq_$t --split train $PB")
done
run_jobs "3/8 knowledge labels" "${J[@]}"
for spec in $MODELS; do IFS=: read t m <<< "$spec"; [ -s data_s4/eq_$t/val_labeled.jsonl ] || die "missing data_s4/eq_$t/val_labeled.jsonl"; done

# ------------------------------------------------------------------ 4. abstention training (B, lambda = 0, Study 4 recipe)
J=()
for spec in $MODELS; do IFS=: read t m <<< "$spec"; for s in $SEEDS; do
  J+=("runs/s4_${t}_B_s$s/TRAINING_COMPLETE|logs/study4/train_${t}_s$s.log|$L4 train_v2.py --model $m $Q --data_dir data_s4/eq_$t --run_name s4_${t}_B_s$s --lambda_js 0 --max_idk_frac 0.5 --seed $s --grad_checkpointing $TG")
done; done
run_jobs "4/8 training" "${J[@]}"

# ------------------------------------------------------------------ 5. test evaluation (multi-wording + greedy)
J=()
for spec in $MODELS; do IFS=: read t m <<< "$spec"
  for s in $SEEDS; do a=runs/s4_${t}_B_s$s/adapter
    J+=("results/s4_${t}_B_s${s}_test/curve_summary.json|logs/study4/curve_${t}_s${s}_test.log|$L4 curve_eval.py --model $m $Q --data data_s4/test4_phi.jsonl --run_name s4_${t}_B_s${s}_test --adapter $a $EB")
  done
done
for spec in $MODELS; do IFS=: read t m <<< "$spec"
  J+=("results/s4_${t}_base_greedy/summary.json|logs/study4/greedy_${t}_base.log|$L4 evaluate_v2.py --model $m $Q --data data_s4/test4_phi.jsonl --run_name s4_${t}_base_greedy $EB")
  for s in $SEEDS; do
    J+=("results/s4_${t}_B_s${s}_greedy/summary.json|logs/study4/greedy_${t}_s$s.log|$L4 evaluate_v2.py --model $m $Q --data data_s4/test4_phi.jsonl --run_name s4_${t}_B_s${s}_greedy --adapter runs/s4_${t}_B_s$s/adapter $EB")
  done
done
run_jobs "5/8 test evaluation" "${J[@]}"

# ------------------------------------------------------------------ 6. PRIMARY analysis
stage "6/8 primary analysis"
python study4/analyze_study4.py --models "$LABELS" --seeds 0,1 --n_boot 2000 --seed 0 \
  --out logs/study4/STUDY4_RESULT_primary || die "primary analysis failed"

# ------------------------------------------------------------------ 7. probe data and probes (secondary)
declare -A SPLIT=( [train]=probe_train4 [val]=probe_val4 [test]=test4 )
J=()
for spec in $MODELS; do IFS=: read t m <<< "$spec"
  for s in $SEEDS; do a=runs/s4_${t}_B_s$s/adapter
    for sp in train val; do run=s4_${t}_B_s${s}_$sp
      J+=("results/$run/curve_summary.json|logs/study4/curve_${t}_s${s}_$sp.log|$L4 curve_eval.py --model $m $Q --data data_s4/${SPLIT[$sp]}_phi.jsonl --run_name $run --adapter $a $EB")
    done
    for sp in train val test; do f=feats/s4_${t}_B_s${s}_$sp
      J+=("$f.npy|logs/study4/feat_${t}_s${s}_$sp.log|$L4 study4/extract_features4.py --model $m $Q --adapter $a --data data_s4/${SPLIT[$sp]}_phi.jsonl --out $f $FB")
    done
  done
done
run_jobs "7/8 probe data" "${J[@]}"
for spec in $MODELS; do IFS=: read t m <<< "$spec"
  for s in $SEEDS; do p=probes/s4_${t}_B_s$s
    [ -f $p.json ] && continue
    stage "7/8 probe $t seed $s"
    python study3/fit_probes.py --feat feats/s4_${t}_B_s$s --curve results/s4_${t}_B_s$s --out $p \
      > logs/study4/probe_${t}_s$s.log 2>&1 || die "probe $t seed $s failed (logs/study4/probe_${t}_s$s.log)"
    tail -n 1 logs/study4/probe_${t}_s$s.log
  done
done

# ------------------------------------------------------------------ 8. full analysis
stage "8/8 full analysis"
python study4/analyze_study4.py --models "$LABELS" --seeds 0,1 --probes --n_boot 2000 --seed 0 \
  --out logs/study4/STUDY4_RESULT || die "analysis failed"
HUB="${HF_HOME:-$HOME/.cache/huggingface}/hub"
for spec in $MODELS microsoft/Phi-3.5-mini-instruct; do m=${spec#*:}; ref="$HUB/models--${m//\//--}/refs/main"
  echo "$m $( [ -f "$ref" ] && cat "$ref" || echo revision-not-found-in-cache)"; done > logs/study4/model_revisions.txt
stage "STUDY 4 DONE"
