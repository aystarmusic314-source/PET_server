#!/bin/sh
set -eu

model_path="${PET_MODEL_PATH:-/tmp/PET_Finetuned.safetensors}"

if [ ! -s "$model_path" ]; then
    if [ -z "${PET_MODEL_URL:-}" ]; then
        echo "Model checkpoint missing at $model_path; set PET_MODEL_URL or place the checkpoint at that path." >&2
        exit 1
    fi

    mkdir -p "$(dirname "$model_path")"
    temp_path="${model_path}.download"
    trap 'rm -f "$temp_path"' EXIT HUP INT TERM

    if ! curl --fail --location --silent "$PET_MODEL_URL" --output "$temp_path"; then
        echo "Failed to download the checkpoint from PET_MODEL_URL." >&2
        exit 1
    fi
    if [ ! -s "$temp_path" ]; then
        echo "The download from PET_MODEL_URL was empty." >&2
        exit 1
    fi

    mv "$temp_path" "$model_path"
    trap - EXIT HUP INT TERM
fi

exec crowd-count-pet
