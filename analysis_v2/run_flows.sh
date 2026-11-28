#!/usr/bin/env bash
# Flow (Sankey) charts for every v2 cell that has finished. Reads ~/noether read-only,
# writes analysis_v2/flows/flow_<dataset>_<tag>_<testset>{,_2stage}.{svg,html}.
# Cells whose result folders are missing (not run yet / still running) are skipped.
# Safe to rerun: charts are just regenerated from the same results.
#   cd ~/noetherv3 && source .venv/bin/activate && bash analysis_v2/run_flows.sh | tee logs/flows.txt
set -u
V2=${V2:-$HOME/noether}
OUT=analysis_v2/flows
mkdir -p "$OUT"

declare -A MODEL=( [q17]="Qwen3-1.7B" [q4]="Qwen3-4B-Instruct" [euro17]="EuroLLM-1.7B" )
declare -A DSNAME=( [popqa]="PopQA" [eq]="EntityQuestions" [tqa]="TriviaQA" )
made=0; skipped=()

draw() {  # draw <out> <title> <label=dir>...
  local out=$1 title=$2; shift 2
  local args=()
  for s in "$@"; do
    [ -f "$V2/${s#*=}/per_question.jsonl" ] || { [[ $out == *_2stage ]] || skipped+=("$(basename "$out")  (missing ${s#*=})"); return; }
    args+=(--stage "$s")
  done
  echo; echo "=== $(basename "$out") ==="
  python analysis_v2/flow_chart.py --root "$V2" --title "$title" --out "$out" "${args[@]}" && made=$((made + 1))
}

# Reference cell (main v2 run, Qwen3-1.7B x PopQA)
draw "$OUT/flow_ref_q17_popqa" "Qwen3-1.7B on PopQA (reference run): where the answers go" \
  "Base model=results/full_q17_base" \
  "Abstention training (B)=results/full_q17_B_bal_s0_greedy" \
  "B + invariance (C)=results/full_q17_C10_bal_s0_greedy"
draw "$OUT/flow_ref_q17_popqa_2stage" "Qwen3-1.7B on PopQA (reference run): where the answers go" \
  "Base model=results/full_q17_base" \
  "Abstention training=results/full_q17_B_bal_s0_greedy"

# Generalisation cells: gen_<dataset>_<tag>_<stage>_<testset>_greedy
for ds in popqa eq tqa; do
  for tag in q17 q4 euro17; do
    for t in phi fresh; do
      R=results/gen_${ds}_${tag}
      title="${MODEL[$tag]} on ${DSNAME[$ds]} ($t test set)"
      draw "$OUT/flow_${ds}_${tag}_${t}" "$title" \
        "Base model=${R}_base_${t}_greedy" \
        "Abstention training=${R}_L0_s0_${t}_greedy" \
        "+ invariance=${R}_L10_s0_${t}_greedy"
      draw "$OUT/flow_${ds}_${tag}_${t}_2stage" "$title" \
        "Base model=${R}_base_${t}_greedy" \
        "Abstention training=${R}_L0_s0_${t}_greedy"
    done
  done
done

echo; echo "[flows] made $made chart(s) in $OUT"
if [ ${#skipped[@]} -gt 0 ]; then
  echo "[flows] skipped ${#skipped[@]} (not run / not finished):"
  printf '  %s\n' "${skipped[@]}"
fi
