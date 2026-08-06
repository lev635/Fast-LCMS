#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"

usage() {
    echo "Usage: ./run_eval.sh <CHECKPOINT_PATH> [SEED] [DETERMINISTIC]"
    echo "Example: ./run_eval.sh /path/to/models/aol/checkpoints/aol_pytorch_model_LSTM_xxx/best_model_epoch_50.pth 42 true"
}

if [[ "$#" -gt 3 ]]; then
    usage
    exit 1
fi

# Positional parameters
CHECKPOINT="${1:-}"
SEED="${2:-42}"
DETERMINISTIC="${3:-true}"

if [[ -z "${CHECKPOINT}" ]]; then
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

# --- 2. Inference Configuration ---

if [[ ! -f "${CHECKPOINT}" ]]; then
    echo "Error: checkpoint file not found: ${CHECKPOINT}" >&2
    exit 1
fi

MODEL_NAME="$(basename "$(dirname "${CHECKPOINT}")")"
# Save results to data directory
OUTPUT_DIR="${PREDICTIONS_ROOT}/${MODEL_NAME}"
mkdir -p "${OUTPUT_DIR}"

echo "------------------------------------------------"
echo "AOL Query Frequency Prediction - Evaluation Session"
echo "------------------------------------------------"
echo "Model Name:     ${MODEL_NAME}"
echo "Checkpoint:     ${CHECKPOINT}"
echo "Seed:           ${SEED}"
echo "Deterministic:  ${DETERMINISTIC}"
echo "Data Dir:       ${DATA_DIR}"
echo "Predictions:    ${OUTPUT_DIR}"
echo "------------------------------------------------"

echo "Starting 91-day inference using model: ${CHECKPOINT}"

for i in $(seq 0 91); do
    DAY="$(printf "%04d" "${i}")"
    CURRENT_TEST_DATA="${DATA_DIR}/aol_${DAY}_len60.npz"
    # SAVE_NAME inside PREDICTIONS_DIR
    SAVE_NAME_DAY="${MODEL_NAME}/day_${DAY}"

    if [[ ! -f "${CURRENT_TEST_DATA}" ]]; then
        echo "Warning: Day ${DAY} data missing at ${CURRENT_TEST_DATA}. Skipping."
        continue
    fi

    echo "Processing day ${DAY}..."
    PYTHON_ARGS=(
        --test "${CURRENT_TEST_DATA}"
        --model_dir "${CHECKPOINT_ROOT}"
        --log_dir "${LOG_ROOT}"
        --summary_dir "${SUMMARY_ROOT}"
        --predictions_dir "${PREDICTIONS_ROOT}"
        --save_name "${SAVE_NAME_DAY}"
        --seed "${SEED}"
        "${DETERMINISTIC_FLAG[@]}"
        --batch_size "${BATCH_SIZE}"
        --cell "${CELL}"
        --embed_size "${EMBED_SIZE}"
        --rnn_hiddens "${RNN_HIDDENS}"
        --hiddens "${FC_HIDDENS}"
        --word_max_len "${WORD_MAX_LEN}"
        --regress_actual
        --evaluate
        --checkpoint "${CHECKPOINT}"
    )

    python -u "$SCRIPT_DIR/model.py" "${PYTHON_ARGS[@]}"
done

echo "------------------------------------------------"
echo "Inference complete. Results in ${OUTPUT_DIR}/day_*_res.npz"
echo "------------------------------------------------"
