#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"

RAW_GZ_DIR="${1:-$REPO_ROOT/datasets_raw/google_ngram}"

if [[ "$RAW_GZ_DIR" != /* ]]; then
    RAW_GZ_DIR="$PWD/$RAW_GZ_DIR"
fi

mkdir -p "${RAW_GZ_DIR}"

download_one() {
    local shard_id="$1"
    local output_path="${RAW_GZ_DIR}/1-${shard_id}-of-00024.gz"
    local url="http://storage.googleapis.com/books/ngrams/books/20200217/eng/1-${shard_id}-of-00024.gz"

    if [[ -f "$output_path" ]]; then
        echo "Skip existing: $output_path"
        return 0
    fi
    
    if command -v curl >/dev/null 2>&1; then
        curl -fsSL "$url" -o "$output_path"
    elif command -v wget >/dev/null 2>&1; then
        wget -q -O "$output_path" "$url"
    else
        echo "Error: neither wget nor curl is available." >&2
        exit 1
    fi

    echo "Downloaded: $output_path"
}

for i in {00000..00023}; do
    download_one "$i"
done

echo "All shards are downloaded in: ${RAW_GZ_DIR}"
