# Matches train.py: 50 steps, merge submit-step{25,50}, SN97 duel at 50
# (live CXXV king vs challenger). Start from CXXV, not ./run-mt.
# export OPENROUTER_API_KEY=...   # required for --judge and SN97 local eval
accelerate launch --num_processes 8 train.py \
  --base dendriteholdings/albedo-qwen3.6-35b-king-CXXV \
  --out ./run-judge \
  --vllm-mode colocate \
  --vllm-tp 8 --vllm-mem 0.16 \
  --steps 100 --save-steps 25 --eval-at 50 \
  --train-horizon 8 \
  --lr 1e-5 --beta 0.04 \
  --judge --quiet
