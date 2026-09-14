# 1) Build pairs on the GPUs you want (single process, vLLM + GLM).
#    GPUS=0,1,2,3  ./start-build.sh
# export OPENROUTER_API_KEY=...
python train.py --build-dpo \
  --base dendriteholdings/albedo-qwen3.6-35b-king-CXXV \
  --out ./run-dpo \
  --gpus 0,1,2,3,4,5,6,7 \
  --vllm-mem 0.90 \
  --num-prompts 2048 --num-generations 4 \
  --train-horizon 8 --dpo-margin 0.15

# 2) Train only from that jsonl (no king rollout, no OpenRouter).
accelerate launch --num_processes 8 train.py \
  --base dendriteholdings/albedo-qwen3.6-35b-king-CXXV \
  --out ./run-dpo \
  --dpo-data ./run-dpo/dpo_pairs.jsonl \
  --no-vllm \
  --steps 100 --save-steps 25 \
  --lr 5e-6 --beta 0.1 \
  --quiet
