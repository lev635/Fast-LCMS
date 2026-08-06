#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"

DEFAULT_FILE_ID="1RclH6mFvbGKm5aB4MQT9HVgQO94GLNmd"
SECOND_FILE_ID="1jWot63TJY8WHk5_bQPgIz-EPV0a6BDVX"
DEFAULT_FILE_URL="https://drive.usercontent.google.com/download?id=1RclH6mFvbGKm5aB4MQT9HVgQO94GLNmd&export=download&authuser=0"
SECOND_FILE_URL="https://drive.usercontent.google.com/download?id=1jWot63TJY8WHk5_bQPgIz-EPV0a6BDVX&export=download&authuser=0"
DEFAULT_OUTPUT_DIR="$REPO_ROOT/datasets_raw/aol"

DEFAULT_FILE_IDS=(
    "$DEFAULT_FILE_ID"
    "$SECOND_FILE_ID"
)

ARG1="${1:-}"

download_file_by_id() {
    local file_id="$1"
    local output_path="$2"
    local direct_url="$3"

    if [[ "$output_path" != /* ]]; then
        output_path="$PWD/$output_path"
    fi

    mkdir -p "$(dirname "$output_path")"

    if [[ -f "$output_path" ]]; then
        echo "[INFO] Skip existing file: $output_path"
        return 0
    fi

    if command -v gdown >/dev/null 2>&1; then
        echo "[INFO] Downloading with gdown... ($file_id)"
        gdown --fuzzy "https://drive.google.com/file/d/${file_id}/view" -O "$output_path"
        echo "[INFO] Downloaded to: $output_path"
        return 0
    fi

    local cookie_file
    local tmp_file
    local retry_file
    cookie_file="$(mktemp)"
    tmp_file="$(mktemp)"
    retry_file="$(mktemp)"

    echo "[INFO] Downloading from Google Drive direct URL... ($file_id)"
    curl -fL -c "$cookie_file" -b "$cookie_file" "$direct_url" -o "$tmp_file"

    local form_action
    local confirm_token
    local uuid_token

    form_action="$(sed -n 's/.*<form[^>]*id="download-form"[^>]*action="\([^"]*\)".*/\1/p' "$tmp_file" | head -n 1 || true)"
    confirm_token="$(sed -n 's/.*name="confirm" value="\([^"]*\)".*/\1/p' "$tmp_file" | head -n 1 || true)"
    uuid_token="$(sed -n 's/.*name="uuid" value="\([^"]*\)".*/\1/p' "$tmp_file" | head -n 1 || true)"

    if [[ -n "$confirm_token" ]]; then
        echo "[INFO] Download confirmation form detected; retrying download... ($file_id)"
        local confirm_url

        if [[ -n "$form_action" ]]; then
            confirm_url="$form_action"
        else
            confirm_url="https://drive.usercontent.google.com/download"
        fi

        if [[ -n "$uuid_token" ]]; then
            curl -fL -b "$cookie_file" \
                "${confirm_url}?id=${file_id}&export=download&confirm=${confirm_token}&uuid=${uuid_token}&authuser=0" \
                -o "$retry_file"
        else
            curl -fL -b "$cookie_file" \
                "${confirm_url}?id=${file_id}&export=download&confirm=${confirm_token}&authuser=0" \
                -o "$retry_file"
        fi

        if [[ ! -s "$retry_file" ]]; then
            echo "[INFO] Empty retry response; trying confirm=t fallback... ($file_id)"
            curl -fL -b "$cookie_file" \
                "https://drive.usercontent.google.com/download?id=${file_id}&export=download&confirm=t&authuser=0" \
                -o "$retry_file"
        fi

        mv "$retry_file" "$output_path"
    else
        mv "$tmp_file" "$output_path"
    fi

    rm -f "$cookie_file" "$tmp_file" "$retry_file"

    if [[ ! -s "$output_path" ]]; then
        echo "[ERROR] Downloaded file is empty: $output_path" >&2
        return 1
    fi

    if head -c 512 "$output_path" | grep -qi '<!DOCTYPE html\|<html'; then
        echo "[ERROR] Download result is HTML, not the data file: $output_path" >&2
        echo "[ERROR] Google Drive confirmation may have failed for file id: $file_id" >&2
        return 1
    fi

    echo "[INFO] Downloaded to: $output_path"
}

OUTPUT_INPUT=""

if [[ "$#" -gt 1 ]]; then
    echo "[ERROR] Too many arguments." >&2
    echo "Usage: ./run_download_data.sh [OUTPUT_DIR]" >&2
    exit 1
fi

if [[ -n "$ARG1" ]]; then
    OUTPUT_INPUT="$ARG1"
fi

output_dir="${OUTPUT_INPUT:-$DEFAULT_OUTPUT_DIR}"

for index in "${!DEFAULT_FILE_IDS[@]}"; do
    file_id="${DEFAULT_FILE_IDS[$index]}"
    output_path="${output_dir%/}/${file_id}.tar.gz"
    if [[ "$index" -eq 0 ]]; then
        direct_url="$DEFAULT_FILE_URL"
    else
        direct_url="$SECOND_FILE_URL"
    fi

    download_file_by_id "$file_id" "$output_path" "$direct_url"
done
