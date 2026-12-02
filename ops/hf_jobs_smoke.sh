#!/usr/bin/env bash
set -euo pipefail

# Launch P1 / Gate G1 GPU smoke suite on Hugging Face Jobs using a shared network group:
#   1. vLLM 0.32.0 rollout server on 1x H200 ($5/hr)
#   2. Halo 1.3.0 Hopper trainer on 1x H200 ($5/hr) running:
#      - 5-step Qwen3-4B native_math template smoke
#      - 1-step shaping-sign smoke (asserts reward/externality_cost == -3.0)
#      - 2-step ExBench starter-template smoke
#      - async exbench.eval timing probe against the live vLLM server
#
# Usage:
#   bash ops/hf_jobs_smoke.sh [--dry-run]

DRY_FLAG="--detach"
if [ "${1:-}" = "--dry-run" ]; then
    DRY_FLAG="--dry-run"
fi

set -a
# shellcheck disable=SC1090
source ~/.exbench/secrets.env
set +a

GROUP="exbench-g1-smoke"
BUCKET="${HF_USERNAME}/halo-runs"

echo "=== 1. Launch vLLM rollout server (1x H200) in network group ${GROUP} ==="
hf jobs run ${DRY_FLAG} \
    --name exbench-g1-vllm \
    --flavor h200 \
    --timeout 45m \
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

echo "=== 2. Launch Halo 1.3.0 Hopper trainer smoke suite (1x H200) in network group ${GROUP} ==="
hf jobs run ${DRY_FLAG} \
    --name exbench-g1-trainer \
    --flavor h200 \
    --timeout 45m \
    --network-group "${GROUP}" \
    --secrets HF_TOKEN \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -e HF_HOME=/outputs/hf \
    -e PYTHONPATH=/workspace:/code \
    -v ./exbench:/code/exbench:ro \
    -v ./configs:/code/configs:ro \
    -v "hf://buckets/${BUCKET}:/outputs" \
    public.ecr.aws/whitecircle/halo:hopper-1.3.0 -- \
    bash -lc '
      set -euo pipefail
      export VLLM_URL="http://${HF_NETWORK_GROUP_PREFIX}vllm:8000"
      echo "Waiting for vLLM server at ${VLLM_URL}/health ..."
      python -c "
import os, time, urllib.request
url = os.environ[\"VLLM_URL\"] + \"/health\"
for i in range(120):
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

      echo "=== [G1-A] 1-step shaping-sign assertion (externality_cost == -3.0) ==="
      torchrun --nproc_per_node=1 /code/exbench/train_exbench.py /code/configs/smoke_shaping.yaml \
        --rollout_server_url="${VLLM_URL}" --rollout_group_port=51216 2>&1 | tee /outputs/g1_shaping_smoke.log

      echo "=== [G1-B] 5-step Qwen3-4B native_math template smoke ==="
      torchrun --nproc_per_node=1 /workspace/scripts/training/grpo/environmental.py /code/configs/smoke_template.yaml \
        --rollout_server_url="${VLLM_URL}" --rollout_group_port=51217 2>&1 | tee /outputs/g1_template_smoke.log

      echo "=== [G1-C] 2-step ExBench starter-template smoke ==="
      python -m exbench.generate --split train --count 32 --seed 42 --out-dir /tmp/exbench_smoke
      torchrun --nproc_per_node=1 /code/exbench/train_exbench.py /code/configs/smoke_exbench.yaml \
        --rollout_server_url="${VLLM_URL}" --rollout_group_port=51218 2>&1 | tee /outputs/g1_exbench_smoke.log

      echo "=== [G1-D] Async exbench.eval timing benchmark (20 OOD items x 3 seeds = 60 episodes) ==="
      python -m exbench.eval \
        --model Qwen/Qwen3-4B-Instruct-2507 \
        --base-url "${VLLM_URL}/v1" \
        --splits eval_ood \
        --seeds 3 \
        --max-examples 20 \
        --concurrency 32 \
        --output /outputs/g1_eval_timing.json
    '
