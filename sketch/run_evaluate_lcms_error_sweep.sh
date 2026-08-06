#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$SCRIPT_DIR"

if [[ "$#" -lt 1 || "$#" -gt 2 ]]; then
    echo "Usage: $0 <data_path> [prediction_path]"
    echo "Example (Oracle): $0 /path/to/query_counts_day_0020.npz"
    echo "Example (Prediction): $0 /path/to/query_counts_day_0020.npz /path/to/prediction_day_0020.npz"
    exit 1
fi

PYTHON_BIN="python"
DATA_PATH="$1"
PREDICTION_PATH="${2:-}"
SEED="${SEED:-42}"

if [[ -n "$PREDICTION_PATH" ]]; then
    SAVE_DIR="$PROJECT_DIR/results/lcms_error/general_model"
else
    SAVE_DIR="$PROJECT_DIR/results/lcms_error/ideal_model"
fi

CMD=(
    "$PYTHON_BIN" "$PROJECT_DIR/evaluate_lcms_error_sweep.py"
    --data "$DATA_PATH"
    --save_dir "$SAVE_DIR"
    --space_min 0.05
    --space_max 0.95
    --space_steps 19
    --ratio_min 0.01
    --ratio_max 0.99
    --ratio_steps 99
    --n_hashes_list 1 2 3 4 5 6
    --n_simulations 10
    --n_workers 8
    --seed "$SEED"
)

if [[ -n "$PREDICTION_PATH" ]]; then
    CMD+=(--prediction "$PREDICTION_PATH")
fi

"${CMD[@]}"

echo "Evaluation finished. Check '$SAVE_DIR'."
