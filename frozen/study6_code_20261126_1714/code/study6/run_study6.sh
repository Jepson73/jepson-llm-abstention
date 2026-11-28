#!/usr/bin/env bash
# v3 Study 6 (PREREG_study6.md): does agreement over wordings work better when the model thinks?
# Base Qwen3-1.7B (bf16), Qwen3-4B, Gemma 4 E2B, Gemma 4 E4B (4-bit), thinking off and on, TriviaQA reserve 3.
#   cd ~/noetherv3 && tmux new -s study6 'bash study6/run_study6.sh 2>&1 | tee -a logs/study6/run.log'
# Stages: 0 checks, 1 reserve, 2 paraphrases, 3 evaluation (two GPU queues), 4 analysis. Resumable, fail-fast.
cd ~/noetherv3 && source .venv4/bin/activate
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
V2F=$HOME/noether/frozen/gen_final_20261121_1308
# tag|model|precision flag|thinking batch size (pre-registered: greedy chains depend on batch composition)
SPEC_Q17="q17|Qwen/Qwen3-1.7B||16"
SPEC_Q4="q4|Qwen/Qwen3-4B|--load_in_4bit|8"
SPEC_G2="g2|google/gemma-4-E2B-it|--load_in_4bit|8"
SPEC_G4="g4|google/gemma-4-E4B-it|--load_in_4bit|4"
QUEUE_GPU1="$SPEC_Q4"                            # ~14-15 h
QUEUE_GPU0="$SPEC_G4 $SPEC_G2 $SPEC_Q17"         # ~17-18 h
LABELS="q17:Qwen3-1.7B:Qwen,q4:Qwen3-4B:Qwen,g2:Gemma 4 E2B:Gemma,g4:Gemma 4 E4B:Gemma"
mkdir -p logs/study6 data_s6 results
stage() { echo; echo "=== $(date '+%a %H:%M') [study6] $* ==="; }
die() { stage "ERROR: $*  (stopping; rerun to resume)"; exit 1; }

stage "0/4 checks"
FROZEN=$(ls -d frozen/study6_code_*/ 2>/dev/null | sort | tail -n 1); FROZEN=${FROZEN%/}
[ -n "$FROZEN" ] || die "no frozen/study6_code_* release: run 'bash freeze_v3.sh study6' first"
cmp -s PREREG_study6.md "$FROZEN/PREREG_study6.md" || die "PREREG_study6.md differs from $FROZEN"
for f in *.py study6/*.py study6/run_study6.sh; do
  cmp -s "$f" "$FROZEN/code/$f" || die "$f differs from the frozen release $FROZEN"
done
for f in common.py curve_eval.py repara_test.py prepare_data.py; do
  cmp -s "$f" "$V2F/code/$f" || die "$f is not byte-identical to v2's frozen copy"
done
F3=$(ls -d frozen/study3_code_*/ 2>/dev/null | sort | tail -n 1); F3=${F3%/}
cmp -s reserve_testset.py "$F3/code/reserve_testset.py" || die "reserve_testset.py differs from Study 3's frozen copy"
pip freeze | cmp -s - study4/venv4_freeze.txt || die ".venv4 packages differ from study4/venv4_freeze.txt"
for d in reserved reserved_tqa2; do ( cd $d && sha256sum --quiet -c SHA256SUMS ) || die "$d/ checksums do not match"; done
[ -x .venv/bin/python ] || die "missing .venv (paraphraser)"
systemctl is-active --quiet ollama ollama-gpu1 ollama-big 2>/dev/null && die "an Ollama service is running; stop it first"
tmux has-session -t pilot 2>/dev/null && die "the pilot tmux session is still running"
echo "frozen release: $FROZEN | $(python -c 'import transformers; print("transformers", transformers.__version__)')"

if [ -d reserved_tqa3 ]; then stage "1/4 TriviaQA reserve 3: already drawn, skipping"
else stage "1/4 drawing TriviaQA reserve 3"; python study6/reserve_tqa3.py || die "reserve failed"; fi
( cd reserved_tqa3 && sha256sum --quiet -c SHA256SUMS ) || die "reserved_tqa3/ checksums do not match"

if [ -s data_s6/test6_phi.jsonl ]; then stage "2/4 paraphrases: done, skipping"
else
  stage "2/4 Phi paraphrases of the test questions"
  CUDA_VISIBLE_DEVICES=1 .venv/bin/python repara_test.py --data reserved_tqa3/tqa_test6.jsonl --out data_s6/test6_phi.jsonl \
    --paraphrase_model microsoft/Phi-3.5-mini-instruct --verify --batch_size 12 >> logs/study6/repara.log 2>&1 || die "paraphrasing failed"
fi
[ -f data_s6/SHA256SUMS ] || { ( cd data_s6 && sha256sum test6_phi.jsonl > SHA256SUMS ); chmod a-w data_s6/test6_phi.jsonl; }
( cd data_s6 && sha256sum --quiet -c SHA256SUMS ) || die "data_s6 changed after it was created"
n=$(wc -l < data_s6/test6_phi.jsonl); echo "test questions after the meaning check: $n"
[ "$n" -lt 500 ] && echo "NOTE: fewer than 500 test questions: reduced power (pre-registered flag)"

run_queue() {  # gpu, specs...: runs each model in turn on one GPU, skipping finished ones
  local g=$1; shift
  for spec in "$@"; do IFS='|' read -r t m q tb <<< "$spec"
    [ -s results/s6_$t/signals.json ] && continue
    echo "$(date '+%a %H:%M') [study6] GPU$g: $m" >> logs/study6/queue.log
    CUDA_VISIBLE_DEVICES=$g python study6/think_eval.py --model $m $q --data data_s6/test6_phi.jsonl \
      --out results/s6_$t --budget 2048 --think_bs $tb --score_bs ${SCORE_BS:-4} >> logs/study6/eval_$t.log 2>&1 || return 1
  done
}
stage "3/4 evaluation: GPU1 [Qwen3-4B] | GPU0 [Gemma 4 E4B, Gemma 4 E2B, Qwen3-1.7B] (progress: logs/study6/queue.log)"
run_queue 1 $QUEUE_GPU1 & P1=$!
run_queue 0 $QUEUE_GPU0 & P0=$!
wait $P1; r1=$?; wait $P0; r0=$?
[ $r1 -eq 0 ] && [ $r0 -eq 0 ] || die "an evaluation failed (see logs/study6/eval_*.log)"
for t in q17 q4 g2 g4; do [ -s results/s6_$t/signals.json ] || die "missing results/s6_$t/signals.json"; done

stage "4/4 analysis"
python study6/analyze_study6.py --models "$LABELS" --n_boot 2000 --seed 0 --out logs/study6/STUDY6_RESULT || die "analysis failed"
HUB="${HF_HOME:-$HOME/.cache/huggingface}/hub"
for m in Qwen/Qwen3-1.7B Qwen/Qwen3-4B google/gemma-4-E2B-it google/gemma-4-E4B-it microsoft/Phi-3.5-mini-instruct; do
  ref="$HUB/models--${m//\//--}/refs/main"; echo "$m $( [ -f "$ref" ] && cat "$ref" || echo revision-not-found-in-cache)"
done > logs/study6/model_revisions.txt
stage "STUDY 6 DONE"
