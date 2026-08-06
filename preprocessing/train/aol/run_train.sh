#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"

usage() {
    echo "Usage: ./run_train.sh [SEED] [DETERMINISTIC]"
    echo "Example: ./run_train.sh 42 true"
}

if [[ "$#" -gt 2 ]]; then
    usage
    exit 1
fi

# --- 1. Global Configuration ---
CELL="LSTM"
EMBED_SIZE=64
RNN_HIDDENS="256"
FC_HIDDENS="32"
WORD_MAX_LEN=60
BATCH_SIZE=128

# Positional parameters
SEED="${1:-42}"
DETERMINISTIC="${2:-true}"

if [[ "${DETERMINISTIC}" == "false" ]]; then
    DETERMINISTIC_FLAG=(--no-deterministic)
elif [[ "${DETERMINISTIC}" == "true" ]]; then
    DETERMINISTIC_FLAG=(--deterministic)
else
    echo "Error: DETERMINISTIC must be 'true' or 'false' (got: ${DETERMINISTIC})" >&2
    exit 1
fi

# Data directory
DATA_DIR="$REPO_ROOT/datasets/aol/1-day_len60"
AOL_DIR="$REPO_ROOT/models/aol"
CHECKPOINT_ROOT="${AOL_DIR}/checkpoints"
LOG_ROOT="${AOL_DIR}/logs"
SUMMARY_ROOT="${AOL_DIR}/summaries"
PREDICTIONS_ROOT="${AOL_DIR}/predictions"

if [[ ! -d "${DATA_DIR}" ]]; then
    echo "Error: data directory not found: ${DATA_DIR}" >&2
    exit 1
fi

# --- 2. Training Configuration ---
TRAIN_DAY_START=0
TRAIN_DAY_END=4
VALID_DAY=5
TEST_DAY=6
N_EPOCHS=100
EVAL_N_EPOCHS=10
LR=0.0001
SAVE_NAME_BASE="aol_pytorch_model"

TIMESTAMP=$(date +%Y%m%d-%H%M%S)
SAVE_NAME="${SAVE_NAME_BASE}_${CELL}_${TIMESTAMP}"

# Generate training data list
TRAIN_DATA=()
for i in $(seq "${TRAIN_DAY_START}" "${TRAIN_DAY_END}"); do
    TRAIN_DATA+=("${DATA_DIR}/aol_$(printf "%04d" "${i}")_len60.npz")
done
VALID_DATA="${DATA_DIR}/aol_$(printf "%04d" "${VALID_DAY}")_len60.npz"
TEST_DATA="${DATA_DIR}/aol_$(printf "%04d" "${TEST_DAY}")_len60.npz"

echo "------------------------------------------------"
echo "AOL Query Frequency Prediction - Training Session"
echo "------------------------------------------------"
echo "Save Name:      ${SAVE_NAME}"
echo "Batch Size:     ${BATCH_SIZE}"
echo "Epochs:         ${N_EPOCHS}"
echo "Deterministic:  ${DETERMINISTIC}"
echo "Data Dir:       ${DATA_DIR}"
echo "Checkpoints:    ${CHECKPOINT_ROOT}"
echo "------------------------------------------------"

PYTHON_ARGS=(
    --train "${TRAIN_DATA[@]}"
    --valid "${VALID_DATA}"
    --test "${TEST_DATA}"
    --model_dir "${CHECKPOINT_ROOT}"
    --log_dir "${LOG_ROOT}"
    --summary_dir "${SUMMARY_ROOT}"
    --predictions_dir "${PREDICTIONS_ROOT}"
    --save_name "${SAVE_NAME}"
    --seed "${SEED}"
    "${DETERMINISTIC_FLAG[@]}"
    --n_epochs "${N_EPOCHS}"
    --eval_n_epochs "${EVAL_N_EPOCHS}"
    --batch_size "${BATCH_SIZE}"
    --lr "${LR}"
    --cell "${CELL}"
    --embed_size "${EMBED_SIZE}"
    --rnn_hiddens "${RNN_HIDDENS}"
    --hiddens "${FC_HIDDENS}"
    --word_max_len "${WORD_MAX_LEN}"
    --regress_actual
)

python -u "$SCRIPT_DIR/model.py" "${PYTHON_ARGS[@]}"

echo "------------------------------------------------"
echo "Training finished successfully."
echo "------------------------------------------------"
