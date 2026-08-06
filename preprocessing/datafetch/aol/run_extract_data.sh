#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"

ARCHIVE_DIR="${1:-$REPO_ROOT/datasets_raw/aol}"
OUTPUT_DIR="${2:-$REPO_ROOT/datasets/aol}"

if [[ "$ARCHIVE_DIR" != /* ]]; then
    ARCHIVE_DIR="$PWD/$ARCHIVE_DIR"
fi
if [[ "$OUTPUT_DIR" != /* ]]; then
    OUTPUT_DIR="$PWD/$OUTPUT_DIR"
fi

if [[ ! -d "$ARCHIVE_DIR" ]]; then
    echo "[ERROR] Archive directory not found: $ARCHIVE_DIR" >&2
    echo "Usage: ./run_extract_data.sh [ARCHIVE_DIR] [OUTPUT_DIR]" >&2
    exit 1
fi

mkdir -p "$OUTPUT_DIR"

shopt -s nullglob
archives=("$ARCHIVE_DIR"/*.tar.gz)
shopt -u nullglob

if [[ "${#archives[@]}" -eq 0 ]]; then
    echo "[ERROR] No .tar.gz files found in: $ARCHIVE_DIR" >&2
    exit 1
fi

for archive_path in "${archives[@]}"; do
    archive_name="$(basename "$archive_path")"
    echo "[INFO] Extracting: $archive_name"
    tar --skip-old-files -xzf "$archive_path" -C "$OUTPUT_DIR"
done

echo "[INFO] Extraction finished: $OUTPUT_DIR"
