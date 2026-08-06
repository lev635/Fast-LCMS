#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"

DEFAULT_DATE_UTC="$(date -u -d 'yesterday' +%Y-%m-%d)"
YEAR="${1:-$(date -u -d "$DEFAULT_DATE_UTC" +%Y)}"
MONTH="${2:-$(date -u -d "$DEFAULT_DATE_UTC" +%m)}"
DAY="${3:-$(date -u -d "$DEFAULT_DATE_UTC" +%d)}"
TARGET_DIR="${4:-$REPO_ROOT/datasets_raw/wikipedia/${YEAR}-${MONTH}}"

if ! date -u -d "${YEAR}-${MONTH}-${DAY}" +%F >/dev/null 2>&1; then
    echo "Error: invalid date: ${YEAR}-${MONTH}-${DAY}" >&2
    echo "Usage: ./run_download_pageviews.sh [YEAR] [MONTH] [DAY] [TARGET_DIR]" >&2
    exit 1
fi

BASE_URL="https://dumps.wikimedia.org/other/pageviews/${YEAR}/${YEAR}-${MONTH}"
if [[ "$TARGET_DIR" != /* ]]; then
    TARGET_DIR="$PWD/$TARGET_DIR"
fi

# Create target directory
mkdir -p "${TARGET_DIR}"

echo "Starting download for ${YEAR}-${MONTH}-${DAY} to ${TARGET_DIR}..."

for hour in $(seq -f "%02g" 0 23); do
    FILENAME="pageviews-${YEAR}${MONTH}${DAY}-${hour}0000.gz"
    URL="${BASE_URL}/${FILENAME}"

    OUTPUT_PATH="${TARGET_DIR}/${FILENAME}"

    if [[ -f "${OUTPUT_PATH}" ]]; then
        echo "Skipping ${FILENAME} (already exists)"
        continue
    fi

    echo "Downloading ${FILENAME}..."
    # -f fail fast on HTTP errors
    # -L follow redirects, -C - continue if partial, -O use original name
    curl -fL -C - -o "${OUTPUT_PATH}" "${URL}"

    # Optional: Small sleep to be polite to Wikimedia servers
    # sleep 1
done

echo "Finished downloading ${YEAR}-${MONTH}-${DAY}."
