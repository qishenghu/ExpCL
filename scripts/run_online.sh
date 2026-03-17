#!/usr/bin/env bash
# ============================================================================
# Online learning from scratch (no prewarm).
#
# The agent trains on TASK_TRAIN, evaluates at milestones on TASK_TEST,
# and stores experiences into a fresh ReMe workspace.
#
# Usage:
#   TASK_TRAIN=./indices/alfworld/taskA_train.json \
#   TASK_TEST=./indices/alfworld/taskA_test.json \
#   HISTORY_PATH=./runs/alfworld/taskA_baseline/baseline/baseline_history.json \
#   OUTPUT_DIR=./runs/alfworld/taskA_online_raw_k1 \
#     bash scripts/run_online.sh
# ============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/exp_config.sh"

TASK_TRAIN="${TASK_TRAIN:?'Set TASK_TRAIN to the train index JSON file'}"
TASK_TEST="${TASK_TEST:?'Set TASK_TEST to the test index JSON file'}"
HISTORY_PATH="${HISTORY_PATH:?'Set HISTORY_PATH to the baseline_history.json'}"
OUTPUT_DIR="${OUTPUT_DIR:?'Set OUTPUT_DIR'}"

[[ -z "${API_KEY}" ]] && { echo "API_KEY not set."; exit 1; }
[[ -z "${BASE_URL}" ]] && { echo "BASE_URL not set."; exit 1; }

echo "=========================================="
echo "[Online] From-scratch learning"
echo "Env: ${ENV_NAME} | Model: ${MODEL_NAME} | Memory: ${MEMORY_TYPE}"
echo "Train index: ${TASK_TRAIN}"
echo "Eval index : ${TASK_TEST}"
echo "Baseline history: ${HISTORY_PATH}"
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
  --output_dir "${OUTPUT_DIR}" \
  --max_tokens "${MAX_TOKENS}" \
  --seed "${SEED}"

echo ""
echo "[Info] Run finished. Workspace ID is stored in:"
echo "  ${OUTPUT_DIR}/args.json (field: reme_workspace_id)"
