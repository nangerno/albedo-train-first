# Stage 1 (single process, 8 GPUs for vLLM): roll CXXV, GLM-5.2 labels, save pairs.
# Stage 2 (accelerate 8): DPO LoRA on those pairs. OPENROUTER_API_KEY required for stage 1 + local-eval.
# export OPENROUTER_API_KEY=...

python train.py --build-dpo \
  --base dendriteholdings/albedo-qwen3.6-35b-king-CXXV \
  --out ./run-dpo \
  --vllm-tp 8 --vllm-mem 0.90 \
  --num-prompts 2048 --num-generations 4 \
  --train-horizon 8 --dpo-margin 0.15

accelerate launch --num_processes 8 train.py \
  --base dendriteholdings/albedo-qwen3.6-35b-king-CXXV \
  --out ./run-dpo \
  --dpo-data ./run-dpo/dpo_pairs.jsonl \
  --no-vllm \
  --steps 100 --save-steps 25 \
  --lr 5e-6 --beta 0.1 \
  --quiet
