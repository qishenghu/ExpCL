#!/usr/bin/env bash
# ============================================================================
# Online learning with prewarm (transfer).
#
# Initializes memory by COPYING from a previous task's workspace, then
# continues online learning on the new task.
#
# Usage:
#   TASK_TRAIN=./indices/alfworld/taskB_train.json \
#   TASK_TEST=./indices/alfworld/taskB_test.json \
#   HISTORY_PATH=./runs/alfworld/taskB_baseline/baseline/baseline_history.json \
#   CHECKPOINT_WORKSPACE_ID="task_workspace_<uuid-from-taskA-run>" \
#   OUTPUT_DIR=./runs/alfworld/taskB_prewarm_from_taskA_raw_k1 \
#     bash scripts/run_prewarm.sh
# ============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/exp_config.sh"

TASK_TRAIN="${TASK_TRAIN:?'Set TASK_TRAIN to the train index JSON file'}"
TASK_TEST="${TASK_TEST:?'Set TASK_TEST to the test index JSON file'}"
HISTORY_PATH="${HISTORY_PATH:?'Set HISTORY_PATH to the baseline_history.json'}"
CHECKPOINT_WORKSPACE_ID="${CHECKPOINT_WORKSPACE_ID:?'Set CHECKPOINT_WORKSPACE_ID from previous task run'}"
OUTPUT_DIR="${OUTPUT_DIR:?'Set OUTPUT_DIR'}"

[[ -z "${API_KEY}" ]] && { echo "API_KEY not set."; exit 1; }
[[ -z "${BASE_URL}" ]] && { echo "BASE_URL not set."; exit 1; }

echo "=========================================="
echo "[Prewarm] Online learning with transfer"
echo "Env: ${ENV_NAME} | Model: ${MODEL_NAME} | Memory: ${MEMORY_TYPE}"
echo "Train index: ${TASK_TRAIN}"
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
  --train_index_file "${TASK_TRAIN}" \
  --eval_index_file "${TASK_TEST}" \
  --train_size "${TRAIN_SIZE}" \
  --milestones "${MILESTONES}" \
  --eval_processes "${EVAL_PROCESSES}" \
  --history_path "${HISTORY_PATH}" \
  --checkpoint_workspace_id "${CHECKPOINT_WORKSPACE_ID}" \
  --output_dir "${OUTPUT_DIR}" \
  --max_tokens "${MAX_TOKENS}" \
  --seed "${SEED}"

echo ""
echo "[Info] Run finished. Workspace ID is stored in:"
echo "  ${OUTPUT_DIR}/args.json (field: reme_workspace_id)"
