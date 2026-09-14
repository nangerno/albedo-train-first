#!/usr/bin/env bash
# DPO LoRA only. Requires a pre-built dpo_pairs.jsonl (./start-build.sh).
# Does not roll the king or call GLM.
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
export NCCL_DEBUG=WARN
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=14400
export ACCELERATE_LOG_LEVEL=error
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

OUT="${OUT:-./run-dpo}"
BASE="${BASE:-dendriteholdings/albedo-qwen3.6-35b-king-CXXV}"
PAIRS="${DPO_DATA:-$OUT/dpo_pairs.jsonl}"

if [[ ! -f "$PAIRS" ]]; then
  echo "missing $PAIRS" >&2
  echo "Build on the generation box first:  GPUS=0,1,2,3 ./start-build.sh" >&2
  exit 1
fi

NPROC="${NPROC:-8}"
echo "DPO train from $PAIRS  nproc=$NPROC  (no vLLM, no GLM)"
exec accelerate launch --num_processes "$NPROC" train.py \
  --base "$BASE" \
  --out "$OUT" \
  --dpo-data "$PAIRS" \
  --no-vllm \
  --steps "${STEPS:-100}" \
  --save-steps 25 \
  --lr 5e-6 \
  --beta 0.1 \
  --quiet
