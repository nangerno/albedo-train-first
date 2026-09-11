accelerate launch --num_processes 8 train.py \
  --base dendriteholdings/albedo-qwen3.6-35b-king-CXXV \
  --out ./run-mt \
  --vllm-tp 8 --vllm-mem 0.40 \
  --steps 100 --eval-at 100 --horizon 8 --train-horizon 4 \
  --lr 5e-6 --beta 0.05