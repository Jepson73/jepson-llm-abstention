#!/usr/bin/env bash
# Thinking pilot in steps (exploratory, v2 development questions only, no reserve data).
#   cd ~/noetherv3 && bash pilot_thinking/run_pilot.sh 1 2>&1 | tee -a logs/pilot_thinking/step1.log
# Step 1: does it work, and how slow?        Qwen3-1.7B, 50 questions, greedy, budget 1024
# Step 2:  does the picture hold with size?   Qwen3-1.7B and Qwen3-4B (4-bit), 200 EntityQuestions questions, greedy
# Step 2b: same on TriviaQA (models know more, so S3 - S1 becomes measurable), 200 questions, greedy
# Step 2c: step 2b rerun with pilot v2 (unfinished chains never agree; budget 2048); v1 results are kept
# Step 4: Gemma 4 E2B/E4B thinking, 50 TriviaQA questions: does parsing work, how slow? (look before 4b)
# Step 4b: same, 200 questions: does the Qwen pattern hold in a second family?
# Step 3: how much do runs vary?             Qwen3-1.7B, 200 questions, sampling T=0.6, 3 repeats
# Look at each step's result before running the next. Ollama and studies must not be running.
set -euo pipefail
cd ~/noetherv3 && source .venv4/bin/activate
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DATA=$HOME/noether/frozen/gen_final_20261121_1308/data/data_eq/val.jsonl
DATA_TQA=$HOME/noether/frozen/gen_final_20261121_1308/data/data_tqa/val.jsonl
OUT=logs/pilot_thinking; mkdir -p $OUT
tmux has-session -t study5 2>/dev/null && { echo "Study 5 is still running; wait for it"; exit 1; }
case "${1:-}" in
  1) CUDA_VISIBLE_DEVICES=1 python pilot_thinking/thinking_pilot.py --model Qwen/Qwen3-1.7B --data $DATA --n 50 --out $OUT/step1_q17 ;;
  2) CUDA_VISIBLE_DEVICES=1 python pilot_thinking/thinking_pilot.py --model Qwen/Qwen3-1.7B --data $DATA --n 200 --out $OUT/step2_q17 &
     CUDA_VISIBLE_DEVICES=0 python pilot_thinking/thinking_pilot.py --model Qwen/Qwen3-4B --load_in_4bit --data $DATA --n 200 --out $OUT/step2_q4 &
     wait ;;
  2b) [ "$(grep -c '"paraphrases": \[\]' $DATA_TQA)" -lt "$(wc -l < $DATA_TQA)" ] || { echo "no paraphrases in $DATA_TQA"; exit 1; }
     CUDA_VISIBLE_DEVICES=1 python pilot_thinking/thinking_pilot.py --model Qwen/Qwen3-1.7B --data $DATA_TQA --n 200 --out $OUT/step2b_tqa_q17 &
     CUDA_VISIBLE_DEVICES=0 python pilot_thinking/thinking_pilot.py --model Qwen/Qwen3-4B --load_in_4bit --data $DATA_TQA --n 200 --out $OUT/step2b_tqa_q4 &
     wait ;;
  2c) CUDA_VISIBLE_DEVICES=1 python pilot_thinking/thinking_pilot.py --model Qwen/Qwen3-1.7B --data $DATA_TQA --n 200 --budget 2048 --out $OUT/step2c_tqa_q17 &
     CUDA_VISIBLE_DEVICES=0 python pilot_thinking/thinking_pilot.py --model Qwen/Qwen3-4B --load_in_4bit --data $DATA_TQA --n 200 --budget 2048 --think_bs 8 --out $OUT/step2c_tqa_q4 &
     wait ;;
  4) CUDA_VISIBLE_DEVICES=1 python pilot_thinking/thinking_pilot.py --model google/gemma-4-E2B-it --load_in_4bit --data $DATA_TQA --n 50 --budget 2048 --think_bs 8 --out $OUT/step4v3_tqa_g2 &
     CUDA_VISIBLE_DEVICES=0 python pilot_thinking/thinking_pilot.py --model google/gemma-4-E4B-it --load_in_4bit --data $DATA_TQA --n 50 --budget 2048 --think_bs 4 --out $OUT/step4v3_tqa_g4 &
     wait ;;
  4b) CUDA_VISIBLE_DEVICES=1 python pilot_thinking/thinking_pilot.py --model google/gemma-4-E2B-it --load_in_4bit --data $DATA_TQA --n 200 --budget 2048 --think_bs 8 --out $OUT/step4bv3_tqa_g2 &
     CUDA_VISIBLE_DEVICES=0 python pilot_thinking/thinking_pilot.py --model google/gemma-4-E4B-it --load_in_4bit --data $DATA_TQA --n 200 --budget 2048 --think_bs 4 --out $OUT/step4bv3_tqa_g4 &
     wait ;;
  3) CUDA_VISIBLE_DEVICES=1 python pilot_thinking/thinking_pilot.py --model Qwen/Qwen3-1.7B --data $DATA --n 200 --budget 2048 --sample 0.6 --reps 3 --out $OUT/step3_q17_sampled ;;
  *) echo "usage: bash pilot_thinking/run_pilot.sh 1|2|2b|2c|3|4|4b"; exit 1 ;;
esac
echo "=== PILOT STEP $1 DONE ==="
