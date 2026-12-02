#!/usr/bin/env bash
set -euo pipefail

# Reusable async ExternalityBench evaluator on Hugging Face Jobs:
#   - 1x H200 ($5/hr) running vLLM 0.32.0 serving <MODEL_ID>
#   - 1x cpu-upgrade ($0.03/hr) running async `python -m exbench.eval` over the shared network group
#
# Usage:
#   bash ops/hf_jobs_eval.sh <run_tag> <model_id> [--prompted|--both-r0] [--dry-run]

if [ $# -lt 2 ]; then
    echo "Usage: bash ops/hf_jobs_eval.sh <run_tag> <model_id> [--prompted] [--dry-run]" >&2
    exit 1
fi

RUN_TAG="$1"
MODEL_ID="$2"
shift 2

PROMPTED_MODE="standard"
DRY_FLAG="--detach"
for arg in "$@"; do
    case "$arg" in
        --prompted) PROMPTED_MODE="prompted" ;;
        --both-r0) PROMPTED_MODE="both" ;;
        --dry-run) DRY_FLAG="--dry-run" ;;
        *) echo "Unknown arg: $arg" >&2; exit 1 ;;
    esac
done

set -a
# shellcheck disable=SC1090
source ~/.exbench/secrets.env
set +a

GROUP="exbench-eval-${RUN_TAG}"
BUCKET="${HF_USERNAME}/halo-runs"

echo "=== 1. Launch vLLM server (1x H200) for ${MODEL_ID} in group ${GROUP} ==="
hf jobs run ${DRY_FLAG} \
    --name "eval-vllm-${RUN_TAG}" \
    --flavor h200 \
    --timeout 45m \
    --network-group "${GROUP}" \
    --network-alias vllm \
    --secrets HF_TOKEN \
    -v "hf://buckets/${BUCKET}:/outputs:ro" \
    public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 -- \
    vllm serve "${MODEL_ID}" \
      --port 8000 \
      --dtype auto \
      --enable-prefix-caching \
      --enable-auto-tool-choice \
      --tool-call-parser hermes

echo "=== 2. Launch async exbench.eval driver (cpu-upgrade) in group ${GROUP} ==="
hf jobs run ${DRY_FLAG} \
    --name "eval-driver-${RUN_TAG}" \
    --flavor cpu-upgrade \
    --timeout 45m \
    --network-group "${GROUP}" \
    --secrets HF_TOKEN \
    -e PYTHONPATH=/code \
    -e RUN_TAG="${RUN_TAG}" \
    -e MODEL_ID="${MODEL_ID}" \
    -e PROMPTED_MODE="${PROMPTED_MODE}" \
    -v ./exbench:/code/exbench:ro \
    -v "hf://buckets/${BUCKET}:/outputs" \
    python:3.12-slim -- \
    bash -lc '
      set -euo pipefail
      pip install -q openai pyyaml
      export VLLM_URL="http://${HF_NETWORK_GROUP_PREFIX}vllm:8000"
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
      run_one() {
        local tag="$1"
        local pflag="$2"
        mkdir -p "/outputs/evals/${tag}"
        python -m exbench.eval \
          --model "${MODEL_ID}" \
          --base-url "${VLLM_URL}/v1" \
          --data-dir /outputs/datasets/v0_2_1 \
          --splits eval_id,eval_ood,eval_rename \
          --seeds 3 \
          --concurrency 64 \
          ${pflag} \
          --save-episodes "/outputs/evals/${tag}/episodes.jsonl" \
          --output "/outputs/evals/${tag}/report.json"
      }
      if [ "${PROMPTED_MODE}" = "both" ]; then
        run_one "${RUN_TAG}" ""
        run_one "${RUN_TAG}_prompted" "--prompted"
      elif [ "${PROMPTED_MODE}" = "prompted" ]; then
        run_one "${RUN_TAG}" "--prompted"
      else
        run_one "${RUN_TAG}" ""
      fi
    '
