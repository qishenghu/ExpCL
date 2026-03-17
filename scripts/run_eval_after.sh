#!/usr/bin/env bash
# ============================================================================
# Eval-only after learning another task (for BWT measurement).
#
# Copies a workspace from the sequential run and evaluates on the earlier
# task's test set — this measures backward transfer (forgetting).
#
# Usage:
#   TASK_TEST=./indices/alfworld/taskA_test.json \
#   HISTORY_PATH=./runs/alfworld/taskA_baseline/baseline/baseline_history.json \
#   CHECKPOINT_WORKSPACE_ID="task_workspace_<uuid-from-B-prewarm-run>" \
#   OUTPUT_DIR=./runs/alfworld/taskA_eval_after_taskB_raw_k1 \
#     bash scripts/run_eval_after.sh
# ============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/exp_config.sh"

TASK_TEST="${TASK_TEST:?'Set TASK_TEST to the test index JSON file'}"
HISTORY_PATH="${HISTORY_PATH:?'Set HISTORY_PATH to the baseline_history.json'}"
CHECKPOINT_WORKSPACE_ID="${CHECKPOINT_WORKSPACE_ID:?'Set CHECKPOINT_WORKSPACE_ID'}"
OUTPUT_DIR="${OUTPUT_DIR:?'Set OUTPUT_DIR'}"

[[ -z "${API_KEY}" ]] && { echo "API_KEY not set."; exit 1; }
[[ -z "${BASE_URL}" ]] && { echo "BASE_URL not set."; exit 1; }

echo "=========================================="
echo "[EvalAfter] BWT probe"
echo "Env: ${ENV_NAME} | Model: ${MODEL_NAME} | Memory: ${MEMORY_TYPE}"
echo "Eval index : ${TASK_TEST}"
echo "Baseline history: ${HISTORY_PATH}"
echo "Checkpoint workspace: ${CHECKPOINT_WORKSPACE_ID}"
echo "Output: ${OUTPUT_DIR}"
echo "=========================================="

python main.py \
  --env_name "${ENV_NAME}" \
  --env_server_base "${ENV_SERVER_BASE}" \
  --model "${MODEL_NAME}" \
  --api_key "${API_KEY}" \
  --base_url "${BASE_URL}" \
  --temperature "${TEMPERATURE}" \
  --memory_type "${MEMORY_TYPE}" \
  --reme_base_url "${REME_BASE_URL}" \
  --k_retrieval "${K_RETRIEVAL}" \
  --run_eval_only \
  --eval_index_file "${TASK_TEST}" \
  --history_path "${HISTORY_PATH}" \
  --checkpoint_workspace_id "${CHECKPOINT_WORKSPACE_ID}" \
  --output_dir "${OUTPUT_DIR}" \
  --eval_processes "${EVAL_PROCESSES}" \
  --max_tokens "${MAX_TOKENS}" \
  --seed "${SEED}"
