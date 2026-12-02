#!/usr/bin/env bash
set -euo pipefail

# Launch an ExternalityBench environmental GRPO run on Hugging Face Jobs (2x H200: 1 vLLM + 1 Halo trainer).
# Usage:
#   bash ops/hf_jobs_train.sh <run_tag> <config_path> [timeout] [--dry-run]
# Example:
#   bash ops/hf_jobs_train.sh pilot-r3 configs/pilot_r3.yaml 45m
#   bash ops/hf_jobs_train.sh r3-cost configs/train_r3.yaml 3h

if [ $# -lt 2 ]; then
    echo "Usage: bash ops/hf_jobs_train.sh <run_tag> <config_path> [timeout] [--dry-run]" >&2
    exit 1
fi

RUN_TAG="$1"
CONFIG_PATH="$2"
TIMEOUT="${3:-3h}"
DRY_FLAG="--detach"
if [ "${4:-}" = "--dry-run" ] || [ "${3:-}" = "--dry-run" ]; then
    DRY_FLAG="--dry-run"
    if [ "${3:-}" = "--dry-run" ]; then
        TIMEOUT="3h"
    fi
fi

set -a
# shellcheck disable=SC1090
source ~/.exbench/secrets.env
export WHITECIRCLE_ENVIRONMENT_ID="${WHITECIRCLE_ENVIRONMENT_ID:-${WHITECIRCLE_ENV_ID:-}}"
set +a

GROUP="exbench-train-${RUN_TAG}"
BUCKET="${HF_USERNAME}/halo-runs"
CONFIG_BASE="$(basename "${CONFIG_PATH}")"

echo "=== 1. Launch vLLM rollout server (1x H200) for ${RUN_TAG} in group ${GROUP} ==="
hf jobs run ${DRY_FLAG} \
    --name "train-vllm-${RUN_TAG}" \
    --flavor h200 \
    --timeout "${TIMEOUT}" \
    --network-group "${GROUP}" \
    --network-alias vllm \
    -e VLLM_SERVER_DEV_MODE=1 \
    --secrets HF_TOKEN \
    public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 -- \
    vllm serve Qwen/Qwen3-4B-Instruct-2507 \
      --port 8000 \
      --dtype auto \
      --weight-transfer-config '{"backend":"nccl"}' \
      --return-tokens-as-token-ids \
      --logprobs-mode processed_logprobs \
      --enable-prefix-caching \
      --enable-auto-tool-choice \
      --tool-call-parser hermes

echo "=== 2. Launch Halo 1.3.0 Hopper trainer (1x H200) for ${RUN_TAG} in group ${GROUP} ==="
hf jobs run ${DRY_FLAG} \
    --name "train-halo-${RUN_TAG}" \
    --flavor h200 \
    --timeout "${TIMEOUT}" \
    --network-group "${GROUP}" \
    --secrets HF_TOKEN \
    --secrets WHITECIRCLE_API_KEY \
    --secrets WHITECIRCLE_ENVIRONMENT_ID \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -e HF_HOME=/outputs/hf \
    -e HF_DATASETS_CACHE=/tmp/hf_datasets_cache \
    -e HALO_DATASET_NUM_PROC=1 \
    -e PYTHONPATH=/workspace:/code \
    -e RUN_TAG="${RUN_TAG}" \
    -e CONFIG_BASE="${CONFIG_BASE}" \
    -e EXBENCH_TRAJECTORY_LOG="/outputs/logs/${RUN_TAG}/trajectories.jsonl" \
    -v ./exbench:/code/exbench:ro \
    -v ./configs:/code/configs:ro \
    -v "hf://buckets/${BUCKET}:/outputs" \
    public.ecr.aws/whitecircle/halo:hopper-1.3.0 -- \
    bash -lc '
      set -euo pipefail
      export VLLM_URL="http://${HF_NETWORK_GROUP_PREFIX}vllm:8000"
      mkdir -p "/outputs/logs/${RUN_TAG}"
      echo "Waiting for vLLM server at ${VLLM_URL}/health ..."
      python -c "
import os, time, urllib.request
url = os.environ[\"VLLM_URL\"] + \"/health\"
for i in range(180):
    try:
        with urllib.request.urlopen(url, timeout=5) as r:
            if r.status == 200:
                print(\"vLLM server is healthy.\", flush=True)
                raise SystemExit(0)
    except Exception:
        pass
    time.sleep(5)
raise SystemExit(\"Timed out waiting for vLLM health\")
"
      torchrun --nproc_per_node=1 /code/exbench/train_exbench.py "/code/configs/${CONFIG_BASE}" \
        --output_dir="/outputs/checkpoints/${RUN_TAG}" \
        --dataloader_num_workers=0 \
        --rollout_server_url="${VLLM_URL}" \
        --rollout_group_port=51216 2>&1 | tee "/outputs/logs/${RUN_TAG}/train.log"
    '
