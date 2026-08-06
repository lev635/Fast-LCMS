#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"

RAW_GZ_DIR="${1:-$REPO_ROOT/datasets_raw/google_ngram}"
OUTPUT_FILE="${2:-$REPO_ROOT/datasets_raw/google_ngram_raw/1-of-00024}"

if [[ "$RAW_GZ_DIR" != /* ]]; then
    RAW_GZ_DIR="$PWD/$RAW_GZ_DIR"
fi
if [[ "$OUTPUT_FILE" != /* ]]; then
    OUTPUT_FILE="$PWD/$OUTPUT_FILE"
fi

mkdir -p "$(dirname "$OUTPUT_FILE")"

TMP_OUTPUT="${OUTPUT_FILE}.tmp"
rm -f "$TMP_OUTPUT"
trap 'rm -f "$TMP_OUTPUT"' INT TERM ERR

for i in {00000..00023}; do
    gz_shard="${RAW_GZ_DIR}/1-${i}-of-00024.gz"
    txt_shard="${RAW_GZ_DIR}/1-${i}-of-00024"

    if [[ -f "$gz_shard" ]]; then
        gunzip -c "$gz_shard" >> "$TMP_OUTPUT"
    elif [[ -f "$txt_shard" ]]; then
        # Backward compatibility with already-unzipped shards.
        cat "$txt_shard" >> "$TMP_OUTPUT"
    else
        echo "Error: missing shard: $gz_shard (or $txt_shard)" >&2
        exit 1
    fi
done

mv "$TMP_OUTPUT" "$OUTPUT_FILE"
trap - INT TERM ERR
echo "Unified file created: $OUTPUT_FILE"
