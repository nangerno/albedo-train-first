#!/usr/bin/env bash
set -euo pipefail
cd /root/albedo-train
# shellcheck disable=SC1091
source /root/albedo-train-first/.venv/bin/activate

# pip nvidia toolkit lives in lib/, not lib64; FlashInfer JIT links -lcudart/-lcuda
export CUDA_HOME=/root/albedo-train-first/.venv/lib/python3.12/site-packages/nvidia/cu13
export PATH="$CUDA_HOME/bin:$PATH"
export LIBRARY_PATH="$CUDA_HOME/lib:$CUDA_HOME/lib64:$CUDA_HOME/lib/stubs${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LD_LIBRARY_PATH="$CUDA_HOME/lib:$CUDA_HOME/lib64:$CUDA_HOME/lib/stubs${LIBRARY_PATH:+:$LIBRARY_PATH}"
export FLASHINFER_EXTRA_LDFLAGS="-L$CUDA_HOME/lib -L$CUDA_HOME/lib/stubs"

export PYTHONUNBUFFERED=1
export TRANSFORMERS_VERBOSITY=error
export DATASETS_VERBOSITY=error
export HF_HUB_DISABLE_PROGRESS_BARS=1
export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false
export VLLM_LOGGING_LEVEL=ERROR
export NCCL_DEBUG=WARN
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=14400
export ACCELERATE_LOG_LEVEL=error
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export ALBEDO_JUDGE_EVALUATOR_MODEL="${ALBEDO_JUDGE_EVALUATOR_MODEL:-z-ai/glm-5.2}"
export ALBEDO_JUDGE_CONCURRENCY="${ALBEDO_JUDGE_CONCURRENCY:-12}"

if [[ -z "${OPENROUTER_API_KEY:-${ALBEDO_JUDGE_OPENROUTER_API_KEY:-}}" ]]; then
  echo "OPENROUTER_API_KEY (or ALBEDO_JUDGE_OPENROUTER_API_KEY) is required for GLM-5.2 DPO pairs and SN97 local eval" >&2
  exit 1
fi

OUT="${OUT:-./run-dpo}"
BASE="${BASE:-dendriteholdings/albedo-qwen3.6-35b-king-CXXV}"
PAIRS="${DPO_DATA:-$OUT/dpo_pairs.jsonl}"

# Stage 1: frozen-king rollouts + GLM-5.2 preference pairs (single process, TP=8).
if [[ ! -f "$PAIRS" ]]; then
  echo "building DPO pairs → $PAIRS"
  python train.py --build-dpo \
    --base "$BASE" \
    --out "$OUT" \
    --vllm-tp 8 \
    --vllm-mem 0.90 \
    --num-prompts "${NUM_PROMPTS:-2048}" \
    --num-generations "${NUM_GENERATIONS:-4}" \
    --train-horizon 8 \
    --dpo-margin 0.15
else
  echo "reusing DPO pairs $PAIRS"
fi

# Stage 2: DPO LoRA. No vLLM — 8 DDP replicas of the 35B + adapters.
exec accelerate launch --num_processes 8 train.py \
  --base "$BASE" \
  --out "$OUT" \
  --dpo-data "$PAIRS" \
  --no-vllm \
  --steps "${STEPS:-100}" \
  --save-steps 25 \
  --lr 5e-6 \
  --beta 0.1 \
  --quiet
