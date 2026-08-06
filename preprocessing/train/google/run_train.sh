#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"

usage() {
    echo "Usage: ./run_train.sh [YEAR] [SEED] [LOSS] [SAMPLING] [DETERMINISTIC]"
    echo "Example: ./run_train.sh 2019 42 standard random true"
}

detect_default_year() {
    local year
    year="$(find "$DATA_DIR" -maxdepth 1 -type f -name '*.npz' -printf '%f\n' | sed -E 's/\.npz$//' | grep -E '^[0-9]{4}$' | sort | tail -n 1 || true)"
    if [[ -z "$year" ]]; then
        echo "Error: no year .npz files found under $DATA_DIR" >&2
        echo "Hint: pass YEAR explicitly: ./run_train.sh <YEAR> [SEED] [LOSS] [SAMPLING] [DETERMINISTIC]" >&2
        exit 1
    fi
    printf '%s\n' "$year"
}

if [[ "$#" -gt 5 ]]; then
    usage
    exit 1
fi

# --- 1. Global Configuration ---
DATA_DIR="$REPO_ROOT/datasets/google_ngram_npz"
GOOGLE_NGRAM_DIR="$REPO_ROOT/models/google_ngram"
CHECKPOINT_ROOT="${GOOGLE_NGRAM_DIR}/checkpoints"
LOG_ROOT="${GOOGLE_NGRAM_DIR}/logs"
PREDICTIONS_ROOT="${GOOGLE_NGRAM_DIR}/predictions"

# ハイパーパラメータ
MAX_LEN=64
EMBED_DIM=128
RNN_DIM=512
N_LAYERS=3
FC_DIMS=(512 256 128)
BATCH_SIZE=1024
LR=0.001
N_EPOCHS=30
NUM_WORKERS=4
SAMPLE_SIZE=3000000 # 3M サンプリング（val は model.py 側で 1/10 = 300k）
# Positional parameters
YEAR_INPUT="${1:-}"
SEED="${2:-42}"
LOSS_ARG="${3:-standard}" # weighted | standard
SAMPLING="${4:-stratified}" # random | stratified
DETERMINISTIC="${5:-true}"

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

# --- 3. Data Setup ---
# Usage:
#   ./run_train.sh [YEAR] [SEED] [LOSS] [SAMPLING] [DETERMINISTIC]
# Example:
#   ./run_train.sh 2019 42 standard stratified true
YEAR="${YEAR_INPUT}"
if [[ -z "${YEAR}" ]]; then
    YEAR="$(detect_default_year)"
fi
TRAIN_DATA="${DATA_DIR}/${YEAR}.npz"
TEST_DATA="${DATA_DIR}/${YEAR}.npz" # スクリプト内で学習用とは別にサンプリングされる

if [[ "${SAMPLING}" == "stratified" ]]; then
    STRATIFIED=true
elif [[ "${SAMPLING}" == "random" ]]; then
    STRATIFIED=false
else
    echo "Error: SAMPLING must be 'random' or 'stratified' (got: ${SAMPLING})"
    exit 1
fi

if [[ "${LOSS_ARG}" != "weighted" && "${LOSS_ARG}" != "standard" ]]; then
    echo "Error: LOSS must be 'weighted' or 'standard' (got: ${LOSS_ARG})"
    exit 1
fi

# --- 4. Execution ---
# SAVE_NAME は Python 側で自動生成（タイムスタンプ付き）されますが、
# 明示的に指定したい場合はここで設定可能です。
TIMESTAMP=$(date +%Y%m%d-%H%M%S)
SAVE_NAME="google_${YEAR}_${TIMESTAMP}"

echo "------------------------------------------------"
echo "Google Ngram Frequency Prediction (Training)"
echo "------------------------------------------------"
echo "Year:         ${YEAR}"
echo "Save Name:    ${SAVE_NAME}"
echo "Batch Size:   ${BATCH_SIZE}"
echo "Epochs:       ${N_EPOCHS}"
echo "Sample Size:  ${SAMPLE_SIZE}"
echo "Loss:         ${LOSS_ARG}"
echo "Sampling:     ${SAMPLING}"
echo "Deterministic:  ${DETERMINISTIC}"
echo "Seed:           ${SEED}"
echo "Checkpoints:  ${CHECKPOINT_ROOT}"
echo "------------------------------------------------"

# model.py の実行
PYTHON_ARGS=(
    --train "${TRAIN_DATA}"
    --test "${TEST_DATA}"
    --model_dir "${CHECKPOINT_ROOT}"
    --log_dir "${LOG_ROOT}"
    --predictions_dir "${PREDICTIONS_ROOT}"
    --save_name "${SAVE_NAME}"
    --batch_size "${BATCH_SIZE}"
    --n_epochs "${N_EPOCHS}"
    --lr "${LR}"
    --max_len "${MAX_LEN}"
    --embed_dim "${EMBED_DIM}"
    --rnn_dim "${RNN_DIM}"
    --n_layers "${N_LAYERS}"
    --fc_dims "${FC_DIMS[@]}"
    --num_workers "${NUM_WORKERS}"
    --sample_size "${SAMPLE_SIZE}"
    --loss "${LOSS_ARG}"
    --seed "${SEED}"
    "${DETERMINISTIC_FLAG[@]}"
)

if [[ "${STRATIFIED}" == true ]]; then
    PYTHON_ARGS+=(--stratified)
fi

python -u "$SCRIPT_DIR/model.py" "${PYTHON_ARGS[@]}"

echo "------------------------------------------------"
echo "Training finished successfully."
echo "------------------------------------------------"
