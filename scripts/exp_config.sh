#!/usr/bin/env bash
#
# Centralized experiment configuration.
#
# Usage:
#   1. Edit values below, OR
#   2. Override per-run via env vars, e.g.:
#        MEMORY_TYPE=raw K_RETRIEVAL=3 ./scripts/run_online.sh
#

export MODEL_NAME="${MODEL_NAME:-gpt-4.1-mini}"

# --- Environment ---
# Uncomment ONE of the following blocks:

# ALFWorld
export ENV_NAME="${ENV_NAME:-alfworld}"
export ENV_SERVER_BASE="${ENV_SERVER_BASE:-http://127.0.0.1:36002}"
export INDEX_DIR="${INDEX_DIR:-./indices/alfworld}"

# BabyAI (uncomment to switch)
# export ENV_NAME="${ENV_NAME:-babyai}"
# export ENV_SERVER_BASE="${ENV_SERVER_BASE:-http://127.0.0.1:36006}"
# export INDEX_DIR="${INDEX_DIR:-./indices/babyai}"

# --- API (set in your shell; do NOT hardcode secrets here) ---
export API_KEY="${API_KEY:-${OPENAI_API_KEY:-}}"
export BASE_URL="${BASE_URL:-${OPENAI_API_BASE:-${OPENAI_BASE_URL:-https://api.openai.com/v1}}}"

# --- ReMe memory server ---
export REME_BASE_URL="${REME_BASE_URL:-http://localhost:8123/}"

# --- Training budget ---
export TRAIN_SIZE="${TRAIN_SIZE:-200}"
export MILESTONES="${MILESTONES:-4}"
export EVAL_PROCESSES="${EVAL_PROCESSES:-3}"
export SEED="${SEED:-42}"

# --- LLM sampling ---
export MAX_TOKENS="${MAX_TOKENS:-4096}"
export TEMPERATURE="${TEMPERATURE:-0.5}"

# --- Retrieval / memory ---
export K_RETRIEVAL="${K_RETRIEVAL:-1}"
export MEMORY_TYPE="${MEMORY_TYPE:-raw}"   # raw / strategy / strategy_insight / strategy_insight_step
