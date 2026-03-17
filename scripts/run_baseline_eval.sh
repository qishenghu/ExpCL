#!/usr/bin/env bash
# ============================================================================
# Run a no-memory baseline evaluation on a task's test set.
# Produces baseline_history.json used by online-learning runs.
#
# Usage:
#   # Task A baseline
#   TASK_TEST=./indices/alfworld/taskA_test.json \
#   OUTPUT_DIR=./runs/alfworld/taskA_baseline \
#     bash scripts/run_baseline_eval.sh
#
#   # Task B baseline
#   TASK_TEST=./indices/alfworld/taskB_test.json \
#   OUTPUT_DIR=./runs/alfworld/taskB_baseline \
#     bash scripts/run_baseline_eval.sh
# ============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/exp_config.sh"

TASK_TEST="${TASK_TEST:?'Set TASK_TEST to the test index JSON file'}"
OUTPUT_DIR="${OUTPUT_DIR:?'Set OUTPUT_DIR'}"
HISTORY_PATH="${HISTORY_PATH:-${OUTPUT_DIR}/baseline/baseline_history.json}"

[[ -z "${API_KEY}" ]] && { echo "API_KEY not set."; exit 1; }
[[ -z "${BASE_URL}" ]] && { echo "BASE_URL not set."; exit 1; }

echo "=========================================="
echo "[Baseline] No-memory evaluation"
echo "Env: ${ENV_NAME} | Model: ${MODEL_NAME}"
echo "Test index: ${TASK_TEST}"
echo "Output: ${OUTPUT_DIR}"
echo "=========================================="

python main.py \
  --env_name "${ENV_NAME}" \
  --env_server_base "${ENV_SERVER_BASE}" \
  --model "${MODEL_NAME}" \
  --api_key "${API_KEY}" \
  --base_url "${BASE_URL}" \
  --memory_type "null" \
  --run_baseline_eval \
  --eval_index_file "${TASK_TEST}" \
  --history_path "${HISTORY_PATH}" \
  --output_dir "${OUTPUT_DIR}" \
  --eval_processes "${EVAL_PROCESSES}" \
  --max_tokens "${MAX_TOKENS}" \
  --seed "${SEED}"
