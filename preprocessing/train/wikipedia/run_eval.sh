#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"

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
        echo "Hint: pass DATA_SUBDIR explicitly: ./run_eval.sh <CHECKPOINT_PATH> [DATETIME|all] <YYYY-MM|ABS_DIR>" >&2
        exit 1
    fi
    printf '%s\n' "$wiki_npz_root/$latest_month"
}

usage() {
    echo "Usage: ./run_eval.sh <CHECKPOINT_PATH> [DATETIME|all] [DATA_SUBDIR] [SEED] [DETERMINISTIC]"
    echo "Example: ./run_eval.sh /path/to/best_model.pth 20200102-120000 2020-01 42 true"
}

if [[ "$#" -gt 5 ]]; then
    usage
    exit 1
fi

# Positional parameters
CHECKPOINT="${1:-}"
DATETIME="${2:-all}"
DATA_SUBDIR="${3:-}"
SEED="${4:-42}"
DETERMINISTIC="${5:-true}"

# --- 1. Global Configuration ---
DATA_DIR="$(resolve_data_dir "${DATA_SUBDIR}")"
WIKI_DIR="$REPO_ROOT/models/wikipedia"
CHECKPOINT_ROOT="${WIKI_DIR}/checkpoints"
LOG_ROOT="${WIKI_DIR}/logs"
PREDICTIONS_ROOT="${WIKI_DIR}/predictions"
SUMMARY_ROOT="${WIKI_DIR}/summaries"

# CHECKPOINT is the path to the best_model.pth
# Example: "/path/to/models/wikipedia/checkpoints/wiki_prediction_20200102-123456/best_model.pth"
if [[ -z "${CHECKPOINT}" ]]; then
    usage
    exit 1
fi

if [[ ! -f "${CHECKPOINT}" ]]; then
    echo "Error: checkpoint file not found: ${CHECKPOINT}" >&2
    exit 1
fi

if [[ "$DATETIME" == "all" ]]; then
    TEST_NAME_PATTERN="pageviews-*.npz"
elif [[ $DATETIME =~ ^[0-9]{8}$ ]]; then
    TEST_NAME_PATTERN="pageviews-${DATETIME}-*.npz"
else
    TEST_NAME_PATTERN="pageviews-${DATETIME}*.npz"
fi

mapfile -t TEST_FILES < <(find "$DATA_DIR" -maxdepth 1 -type f -name "$TEST_NAME_PATTERN" | sort)

if [[ "${#TEST_FILES[@]}" -eq 0 ]]; then
    echo "Error: no test files found in ${DATA_DIR} with pattern: ${TEST_NAME_PATTERN}" >&2
    exit 1
fi

# Hyperparameters (Should match the trained model)
MAX_LEN=50
EMBED_DIM=64
HIDDEN_DIM=256
BATCH_SIZE=2048
NUM_WORKERS=8

if [[ "${DETERMINISTIC}" == "false" ]]; then
    DETERMINISTIC_FLAG=(--no-deterministic)
elif [[ "${DETERMINISTIC}" == "true" ]]; then
    DETERMINISTIC_FLAG=(--deterministic)
else
    echo "Error: DETERMINISTIC must be 'true' or 'false' (got: ${DETERMINISTIC})" >&2
    exit 1
fi

# --- 2. Execution ---
MODEL_NAME="$(basename "$(dirname "${CHECKPOINT}")")"
DATE_ONLY="${DATETIME:0:8}"
if [[ "$DATETIME" == "all" ]]; then
    SAVE_NAME="${MODEL_NAME}_all"
elif [[ "${MODEL_NAME}" == *"${DATETIME}"* || "${MODEL_NAME}" == *"${DATE_ONLY}"* ]]; then
    SAVE_NAME="${MODEL_NAME}"
else
    SAVE_NAME="${MODEL_NAME}_${DATETIME}"
fi

echo "------------------------------------------------"
echo "Wikipedia View Prediction - Evaluation Session"
echo "------------------------------------------------"
echo "Checkpoint:     ${CHECKPOINT}"
echo "DateTime:       ${DATETIME}"
echo "Save Name:      ${SAVE_NAME}"
echo "Test Files:     ${#TEST_FILES[@]}"
echo "Seed:           ${SEED}"
echo "Deterministic:  ${DETERMINISTIC}"
echo "Checkpoints:    ${CHECKPOINT_ROOT}"
echo "------------------------------------------------"

TOTAL_FILES="${#TEST_FILES[@]}"
CURRENT_INDEX=0

for TEST_FILE in "${TEST_FILES[@]}"; do
    CURRENT_INDEX=$((CURRENT_INDEX + 1))
    TEST_FILE_BASENAME="$(basename "${TEST_FILE}" .npz)"
    SAVE_NAME_FILE="${SAVE_NAME}/${TEST_FILE_BASENAME}"

    echo "[${CURRENT_INDEX}/${TOTAL_FILES}] Evaluating ${TEST_FILE_BASENAME}.npz"

    PYTHON_ARGS=(
        --test "${TEST_FILE}"
        --checkpoint "${CHECKPOINT}"
        --evaluate
        --batch_size "${BATCH_SIZE}"
        --max_len "${MAX_LEN}"
        --embed_dim "${EMBED_DIM}"
        --rnn_dim "${HIDDEN_DIM}"
        --num_workers "${NUM_WORKERS}"
        --seed "${SEED}"
        "${DETERMINISTIC_FLAG[@]}"
        --model_dir "${CHECKPOINT_ROOT}"
        --log_dir "${LOG_ROOT}"
        --predictions_dir "${PREDICTIONS_ROOT}"
        --summary_dir "${SUMMARY_ROOT}"
        --save_name "${SAVE_NAME_FILE}"
    )

    python -u "$SCRIPT_DIR/model.py" "${PYTHON_ARGS[@]}"
done

echo "------------------------------------------------"
echo "Evaluation finished successfully."
echo "Results saved in ${PREDICTIONS_ROOT}/${SAVE_NAME}/*_res.npz"
echo "------------------------------------------------"
