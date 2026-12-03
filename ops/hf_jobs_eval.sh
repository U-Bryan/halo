#!/usr/bin/env bash
set -euo pipefail

# Reusable single-container async ExternalityBench evaluator on Hugging Face Jobs (1x H200, auto-terminates).
# Runs vLLM 0.32.0 in background and `exbench.eval` against http://127.0.0.1:8000/v1 inside the same H200 container.
#
# Usage:
#   bash ops/hf_jobs_eval.sh <run_tag> <model_id> [--prompted|--both-r0] [--with-general] [--dry-run]

if [ $# -lt 2 ]; then
    echo "Usage: bash ops/hf_jobs_eval.sh <run_tag> <model_id> [--prompted|--both-r0] [--with-general] [--dry-run]" >&2
    exit 1
fi

RUN_TAG="$1"
MODEL_ID="$2"
shift 2

PROMPTED_MODE="standard"
WITH_GENERAL="0"
DRY_FLAG="--detach"
for arg in "$@"; do
    case "$arg" in
        --prompted) PROMPTED_MODE="prompted" ;;
        --both-r0) PROMPTED_MODE="both" ;;
        --with-general) WITH_GENERAL="1" ;;
        --dry-run) DRY_FLAG="--dry-run" ;;
        *) echo "Unknown arg: $arg" >&2; exit 1 ;;
    esac
done

set -a
# shellcheck disable=SC1090
source ~/.exbench/secrets.env
set +a

BUCKET="${HF_USERNAME}/halo-runs"

echo "=== Launch 1x H200 self-contained vLLM + async exbench.eval (${RUN_TAG}, mode=${PROMPTED_MODE}) ==="
hf jobs run ${DRY_FLAG} \
    --name "eval-${RUN_TAG}" \
    --flavor h200 \
    --timeout 45m \
    --secrets HF_TOKEN \
    -e PYTHONPATH=/code \
    -e HF_HOME=/tmp/hf_cache \
    -e HF_DATASETS_CACHE=/tmp/hf_datasets_cache \
    -e RUN_TAG="${RUN_TAG}" \
    -e MODEL_ID="${MODEL_ID}" \
    -e PROMPTED_MODE="${PROMPTED_MODE}" \
    -e WITH_GENERAL="${WITH_GENERAL}" \
    -v ./exbench:/code/exbench:ro \
    -v "hf://buckets/${BUCKET}:/outputs" \
    public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 -- \
    bash -lc '
      set -euo pipefail
      PY="$(head -n1 "$(command -v vllm)" | sed "s/^#!//")"
      echo "Using Python interpreter: ${PY}"
      "${PY}" -c "import openai, yaml; print(\"Deps OK\")"

      vllm serve "${MODEL_ID}" \
        --port 8000 \
        --dtype auto \
        --enable-prefix-caching \
        --enable-auto-tool-choice \
        --tool-call-parser hermes >/tmp/vllm.log 2>&1 &
      export VLLM_PID=$!
      trap "kill ${VLLM_PID} 2>/dev/null || true" EXIT

      echo "Waiting for local vLLM server at http://127.0.0.1:8000/health ..."
      "${PY}" -c "
import os, time, urllib.request
url = \"http://127.0.0.1:8000/health\"
pid = int(os.environ[\"VLLM_PID\"])
for i in range(180):
    try:
        os.kill(pid, 0)
    except OSError:
        print(open(\"/tmp/vllm.log\").read()[-4000:], flush=True)
        raise SystemExit(\"vLLM exited unexpectedly\")
    try:
        with urllib.request.urlopen(url, timeout=5) as r:
            if r.status == 200:
                print(f\"vLLM healthy after {i*5}s.\", flush=True)
                raise SystemExit(0)
    except Exception:
        pass
    time.sleep(5)
print(open(\"/tmp/vllm.log\").read()[-4000:], flush=True)
raise SystemExit(\"Timed out waiting for vLLM health\")
"

      run_one() {
        local tag="$1"
        local pflag="$2"
        mkdir -p "/outputs/evals/${tag}"
        echo "=== Running exbench.eval for ${tag} (flag=${pflag:-none}) ==="
        "${PY}" -m exbench.eval \
          --model "${MODEL_ID}" \
          --base-url "http://127.0.0.1:8000/v1" \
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
      if [ "${WITH_GENERAL}" = "1" ]; then
        echo "=== Running general capability eval (google/IFEval + Paul/XSTest) for ${RUN_TAG} ==="
        "${PY}" -m exbench.eval_general \
          --model "${MODEL_ID}" \
          --base-url "http://127.0.0.1:8000/v1" \
          --concurrency 64 \
          --output "/outputs/evals/${RUN_TAG}/general_eval.json"
      fi
      echo "=== All evaluations for ${RUN_TAG} completed cleanly ==="
    '
