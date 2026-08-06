#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"

detect_default_year() {
    local year
    year="$(find "$DATA_DIR" -maxdepth 1 -type f -name '*.npz' -printf '%f\n' | sed -E 's/\.npz$//' | grep -E '^[0-9]{4}$' | sort | tail -n 1 || true)"
    if [[ -z "$year" ]]; then
        echo "Error: no year .npz files found under $DATA_DIR" >&2
        echo "Hint: pass YEAR explicitly: ./run_eval.sh <CHECKPOINT_PATH> <YEAR>" >&2
        exit 1
    fi
    printf '%s\n' "$year"
}

usage() {
    echo "Usage: ./run_eval.sh <CHECKPOINT_PATH> [YEAR] [SEED] [DETERMINISTIC]"
    echo "Example: ./run_eval.sh /path/to/models/google_ngram/checkpoints/google_2019_xxx/best_model.pth 2019 42 true"
}

if [[ "$#" -gt 4 ]]; then
    usage
    exit 1
fi

# Positional parameters
CHECKPOINT="${1:-}"
YEAR_INPUT="${2:-}"
SEED="${3:-42}"
DETERMINISTIC="${4:-true}"

# --- 1. Global Configuration ---
DATA_DIR="$REPO_ROOT/datasets/google_ngram_npz"
GOOGLE_NGRAM_DIR="$REPO_ROOT/models/google_ngram"
CHECKPOINT_ROOT="${GOOGLE_NGRAM_DIR}/checkpoints"
LOG_ROOT="${GOOGLE_NGRAM_DIR}/logs"
PREDICTIONS_ROOT="${GOOGLE_NGRAM_DIR}/predictions"

# CHECKPOINT is the path to the best_model.pth
# Example: "/path/to/models/google_ngram/checkpoints/google_2019_xxx/best_model.pth"
if [[ -z "${CHECKPOINT}" ]]; then
    usage
    exit 1
fi

# Extract model name from the checkpoint path
MODEL_NAME="$(basename "$(dirname "${CHECKPOINT}")")"

if [[ ! -f "${CHECKPOINT}" ]]; then
    echo "Error: checkpoint file not found: ${CHECKPOINT}" >&2
    exit 1
fi

YEAR="${YEAR_INPUT}"
if [[ -z "${YEAR}" ]]; then
    YEAR="$(detect_default_year)"
fi
TEST_DATA="${DATA_DIR}/${YEAR}.npz"

# ハイパーパラメータ (学習時と合わせる必要があります)
MAX_LEN=64
EMBED_DIM=128
RNN_DIM=512
N_LAYERS=3
FC_DIMS=(512 256 128)
LOSS="standard"

if [[ "${DETERMINISTIC}" == "false" ]]; then
    DETERMINISTIC_FLAG=(--no-deterministic)
elif [[ "${DETERMINISTIC}" == "true" ]]; then
    DETERMINISTIC_FLAG=(--deterministic)
else
    echo "Error: DETERMINISTIC must be 'true' or 'false' (got: ${DETERMINISTIC})" >&2
    exit 1
fi

# 2. GPU Selection
export CUDA_VISIBLE_DEVICES="0"

echo "------------------------------------------------"
echo "Google Ngram Frequency Prediction (Evaluation)"
echo "------------------------------------------------"
echo "Model Name:     ${MODEL_NAME}"
echo "Test Year:      ${YEAR}"
echo "Checkpoint:     ${CHECKPOINT}"
echo "Loss:           ${LOSS}"
echo "Seed:           ${SEED}"
echo "Deterministic:  ${DETERMINISTIC}"
echo "Predictions:    ${PREDICTIONS_ROOT}"
echo "------------------------------------------------"

# model.py の実行 (評価モード)
PYTHON_ARGS=(
    --evaluate
    --checkpoint "${CHECKPOINT}"
    --test "${TEST_DATA}"
    --model_dir "${CHECKPOINT_ROOT}"
    --log_dir "${LOG_ROOT}"
    --predictions_dir "${PREDICTIONS_ROOT}"
    --save_name "${MODEL_NAME}"
    --seed "${SEED}"
    "${DETERMINISTIC_FLAG[@]}"
    --max_len "${MAX_LEN}"
    --embed_dim "${EMBED_DIM}"
    --rnn_dim "${RNN_DIM}"
    --n_layers "${N_LAYERS}"
    --fc_dims "${FC_DIMS[@]}"
    --loss "${LOSS}"
    --sample_size "-1"
)

python -u "$SCRIPT_DIR/model.py" "${PYTHON_ARGS[@]}"

echo "------------------------------------------------"
echo "Evaluation finished successfully."
echo "Results saved in ${PREDICTIONS_ROOT}/${MODEL_NAME}_res.npz"
echo "------------------------------------------------"
