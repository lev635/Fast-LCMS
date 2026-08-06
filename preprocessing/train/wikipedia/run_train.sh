#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"

usage() {
    echo "Usage: ./run_train.sh [DATE] [DATA_SUBDIR] [SEED] [DETERMINISTIC]"
    echo "Example: ./run_train.sh 20200102 2020-01 42 true"
}

resolve_data_dir() {
    local input="${1:-}"
    local wiki_npz_root="$REPO_ROOT/datasets/wikipedia_npz"

    if [[ -n "$input" ]]; then
        if [[ "$input" = /* ]]; then
            printf '%s\n' "$input"
        else
            printf '%s\n' "$wiki_npz_root/$input"
        fi
        return
    fi

    if compgen -G "$wiki_npz_root/pageviews-*.npz" > /dev/null; then
        printf '%s\n' "$wiki_npz_root"
        return
    fi

    local latest_month
    latest_month="$(find "$wiki_npz_root" -mindepth 1 -maxdepth 1 -type d -printf '%f\n' | grep -E '^[0-9]{4}-[0-9]{2}$' | sort | tail -n 1 || true)"
    if [[ -z "$latest_month" ]]; then
        echo "Error: no wikipedia npz directory found under $wiki_npz_root" >&2
        echo "Hint: pass DATA_SUBDIR explicitly: ./run_train.sh [DATE] <YYYY-MM|ABS_DIR>" >&2
        exit 1
    fi
    printf '%s\n' "$wiki_npz_root/$latest_month"
}

detect_default_date() {
    local date_str
    date_str="$(find "$DATA_DIR" -maxdepth 1 -type f -name 'pageviews-*.npz' -printf '%f\n' | sed -nE 's/^pageviews-([0-9]{8})-.*/\1/p' | sort -u | tail -n 1 || true)"
    if [[ -z "$date_str" ]]; then
        echo "Error: no pageviews-YYYYMMDD-*.npz found in $DATA_DIR" >&2
        echo "Hint: pass DATE explicitly: ./run_train.sh <YYYYMMDD> [DATA_SUBDIR] [SEED] [DETERMINISTIC]" >&2
        exit 1
    fi
    printf '%s\n' "$date_str"
}

if [[ "$#" -gt 4 ]]; then
    usage
    exit 1
fi

# Positional parameters
DATE="${1:-}"
DATA_SUBDIR="${2:-}"
SEED="${3:-42}"
DETERMINISTIC="${4:-true}"

# --- 1. Global Configuration ---
DATA_DIR="$(resolve_data_dir "${DATA_SUBDIR}")"
WIKI_DIR="$REPO_ROOT/models/wikipedia"
CHECKPOINT_ROOT="${WIKI_DIR}/checkpoints"
LOG_ROOT="${WIKI_DIR}/logs"
SUMMARY_ROOT="${WIKI_DIR}/summaries"
PREDICTIONS_ROOT="${WIKI_DIR}/predictions"

SAVE_NAME_BASE="wiki_prediction"

# Hyperparameters
MAX_LEN=50
EMBED_DIM=64
HIDDEN_DIM=256
BATCH_SIZE=2048
LR=0.0001
N_EPOCHS=500
SAMPLE_SIZE=200000
NUM_WORKERS=5

if [[ "${DETERMINISTIC}" == "false" ]]; then
    DETERMINISTIC_FLAG=(--no-deterministic)
elif [[ "${DETERMINISTIC}" == "true" ]]; then
    DETERMINISTIC_FLAG=(--deterministic)
else
    echo "Error: DETERMINISTIC must be 'true' or 'false' (got: ${DETERMINISTIC})" >&2
    exit 1
fi

# --- 2. GPU Selection ---
export CUDA_VISIBLE_DEVICES="0"

# --- 3. Data Setup (12 hours for train) ---
if [[ -z "$DATE" ]]; then
    DATE="$(detect_default_date)"
fi
TRAIN_DATA=(
    "${DATA_DIR}/pageviews-${DATE}-0[0-9]0000.npz"
    "${DATA_DIR}/pageviews-${DATE}-1[0-1]0000.npz"
)
TEST_DATA=("${DATA_DIR}/pageviews-${DATE}-1[8-9]0000.npz")

# --- 4. Execution ---
TIMESTAMP=$(date +%Y%m%d-%H%M%S)
SAVE_NAME="${SAVE_NAME_BASE}_${DATE}_${TIMESTAMP}"

echo "------------------------------------------------"
echo "Wikipedia View Prediction - Training Session"
echo "------------------------------------------------"
echo "Date:           ${DATE}"
echo "Save Name:      ${SAVE_NAME}"
echo "Batch Size:     ${BATCH_SIZE}"
echo "Epochs:         ${N_EPOCHS}"
echo "Seed:           ${SEED}"
echo "Deterministic:  ${DETERMINISTIC}"
echo "Checkpoints:    ${CHECKPOINT_ROOT}"
echo "------------------------------------------------"

PYTHON_ARGS=(
    --train "${TRAIN_DATA[@]}"
    --test "${TEST_DATA[@]}"
    --sample_size "${SAMPLE_SIZE}"
    --batch_size "${BATCH_SIZE}"
    --n_epochs "${N_EPOCHS}"
    --lr "${LR}"
    --max_len "${MAX_LEN}"
    --embed_dim "${EMBED_DIM}"
    --rnn_dim "${HIDDEN_DIM}"
    --num_workers "${NUM_WORKERS}"
    --seed "${SEED}"
    "${DETERMINISTIC_FLAG[@]}"
    --model_dir "${CHECKPOINT_ROOT}"
    --log_dir "${LOG_ROOT}"
    --summary_dir "${SUMMARY_ROOT}"
    --predictions_dir "${PREDICTIONS_ROOT}"
    --save_name "${SAVE_NAME}"
)

python -u "$SCRIPT_DIR/model.py" "${PYTHON_ARGS[@]}"

echo "------------------------------------------------"
echo "Training finished successfully."
echo "------------------------------------------------"
