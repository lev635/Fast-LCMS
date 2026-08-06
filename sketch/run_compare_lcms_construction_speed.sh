#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo "Usage (Ideal Model):   $0 <valid_data> <test_data>"
    echo "Usage (General Model): $0 <valid_data> <test_data> <valid_score> <test_score>"
    echo "Example (Ideal):       $0 /path/to/valid.npz /path/to/test.npz"
    echo "Example (General):     $0 /path/to/valid.npz /path/to/test.npz /path/to/valid_score.npz /path/to/test_score.npz"
}

(( $# == 2 || $# == 4 )) || { usage; exit 1; }

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="python"
VALID_DATA="$1"
TEST_DATA="$2"
SEED="${SEED:-42}"

MODEL_LABEL="Ideal Model"
MODEL_DIR="ideal_model"
EXTRA_ARGS=()

if (( $# == 4 )); then
    MODEL_LABEL="General Model"
    MODEL_DIR="general_model"
    EXTRA_ARGS=(--valid_score "$3" --test_score "$4" --prediction)
fi

SAVE_DIR_BASE="$SCRIPT_DIR/results/lcms_construction_speed/$MODEL_DIR"

echo "Starting evaluation ($MODEL_LABEL)..."
echo "Valid Data: $VALID_DATA"
echo "Test Data: $TEST_DATA"
if (( $# == 4 )); then
    echo "Valid Score: $3"
    echo "Test Score: $4"
fi

"$PYTHON_BIN" "$SCRIPT_DIR/compare_lcms_construction_speed.py" \
    --save_dir "$SAVE_DIR_BASE" \
    --valid_data "$VALID_DATA" \
    --test_data "$TEST_DATA" \
    "${EXTRA_ARGS[@]}" \
    --space_ratio_min 0.01 \
    --space_ratio_max 0.99 \
    --space_steps 99 \
    --ratio_min 0.1 \
    --ratio_max 0.9 \
    --ratio_steps 9 \
    --n_hashes_list 1 2 3 4 \
    --n_workers 6 \
    --seed "$SEED"

echo "Evaluation finished. Check '$SAVE_DIR_BASE'."
