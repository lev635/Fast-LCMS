#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ "$#" -lt 1 ] || [ "$#" -gt 3 ]; then
  echo "Usage: $0 <results_dir> [pdf|png] [output_dir]"
  echo "Example: $0 sketch/results/lcms_error/ideal_model/<timestamp>"
  echo "Example: $0 sketch/results/lcms_error/ideal_model/<timestamp> png /tmp/lcms_error_plots"
  exit 1
fi

RESULTS_DIR_INPUT="$1"
FIG_EXT="${2:-pdf}"
OUTPUT_DIR_INPUT="${3:-}"

if [[ "$FIG_EXT" != "pdf" && "$FIG_EXT" != "png" ]]; then
  echo "[ERROR] fig_ext must be either 'pdf' or 'png': $FIG_EXT"
  exit 1
fi

if [[ "$RESULTS_DIR_INPUT" = /* ]]; then
  RESULTS_DIR="$RESULTS_DIR_INPUT"
else
  RESULTS_DIR="$(realpath -m "$PWD/$RESULTS_DIR_INPUT")"
fi

OUTPUT_ARGS=()
if [[ -n "$OUTPUT_DIR_INPUT" ]]; then
  if [[ "$OUTPUT_DIR_INPUT" = /* ]]; then
    OUTPUT_DIR="$OUTPUT_DIR_INPUT"
  else
    OUTPUT_DIR="$(realpath -m "$PWD/$OUTPUT_DIR_INPUT")"
  fi
  OUTPUT_ARGS=(--output_dir "$OUTPUT_DIR")
fi

PYTHON_BIN="${PYTHON_BIN:-python}"

(cd "$SCRIPT_DIR" && MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib}" "$PYTHON_BIN" "regenerate_plots.py" \
  --results_dir "$RESULTS_DIR" \
  --fig_ext "$FIG_EXT" \
  "${OUTPUT_ARGS[@]}")

