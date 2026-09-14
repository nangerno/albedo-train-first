#!/usr/bin/env bash
# Build dpo_pairs.jsonl on the GPUs you pick. Does not DPO.
#   GPUS=0,1,2,3 ./start-build.sh
set -euo pipefail
cd /root/albedo-train
# shellcheck disable=SC1091
source /root/albedo-train-first/.venv/bin/activate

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
export ALBEDO_JUDGE_EVALUATOR_MODEL="${ALBEDO_JUDGE_EVALUATOR_MODEL:-z-ai/glm-5.2}"
export ALBEDO_JUDGE_CONCURRENCY="${ALBEDO_JUDGE_CONCURRENCY:-12}"

if [[ -z "${OPENROUTER_API_KEY:-${ALBEDO_JUDGE_OPENROUTER_API_KEY:-}}" ]]; then
  echo "OPENROUTER_API_KEY is required to label DPO pairs with GLM-5.2" >&2
  exit 1
fi

OUT="${OUT:-./run-dpo}"
BASE="${BASE:-dendriteholdings/albedo-qwen3.6-35b-king-CXXV}"
GPUS="${GPUS:-0,1,2,3,4,5,6,7}"
export CUDA_VISIBLE_DEVICES="$GPUS"

IFS=',' read -r -a _gpu_arr <<< "$GPUS"
TP="${VLLM_TP:-${#_gpu_arr[@]}}"

echo "build DPO pairs on GPUs=$GPUS tp=$TP → $OUT/dpo_pairs.jsonl"
exec python train.py --build-dpo \
  --base "$BASE" \
  --out "$OUT" \
  --gpus "$GPUS" \
  --vllm-tp "$TP" \
  --vllm-mem "${VLLM_MEM:-0.90}" \
  --num-prompts "${NUM_PROMPTS:-2048}" \
  --num-generations "${NUM_GENERATIONS:-4}" \
  --train-horizon 8 \
  --dpo-margin 0.15
