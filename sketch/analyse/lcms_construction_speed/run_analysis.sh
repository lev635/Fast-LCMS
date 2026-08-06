#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then
  echo "Usage: $0 <results_dir> [all|accuracy|time|plot]"
  echo "Example: $0 results/lcms_construction_speed/general_model/<timestamp> all"
  exit 1
fi

RESULTS_DIR_INPUT="$1"
MODE="${2:-all}"

if [[ "$RESULTS_DIR_INPUT" = /* ]]; then
  RESULTS_DIR="$RESULTS_DIR_INPUT"
else
  RESULTS_DIR="$(realpath -m "$PWD/$RESULTS_DIR_INPUT")"
fi

PYTHON_BIN="${PYTHON_BIN:-python}"

run_accuracy() {
  (cd "$PROJECT_DIR" && "$PYTHON_BIN" "lcms_construction_speed/calculate_accuracy_diff.py" --results_dir "$RESULTS_DIR")
}

run_time() {
  (cd "$PROJECT_DIR" && "$PYTHON_BIN" "lcms_construction_speed/calculate_time_ratio.py" --results_dir "$RESULTS_DIR")
}

run_plot() {
  (cd "$PROJECT_DIR" && MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib}" "$PYTHON_BIN" "lcms_construction_speed/regenerate_plots.py" --results_dir "$RESULTS_DIR")
}

case "$MODE" in
  all)
    run_accuracy
    echo
    run_time
    echo
    run_plot
    ;;
  accuracy)
    run_accuracy
    ;;
  time)
    run_time
    ;;
  plot)
    run_plot
    ;;
  *)
    echo "Usage: $0 <results_dir> [all|accuracy|time|plot]"
    exit 1
    ;;
esac
