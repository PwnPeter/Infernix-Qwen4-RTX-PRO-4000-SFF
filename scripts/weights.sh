#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
source scripts/pins.sh
weights=${INFERNIX_WEIGHTS:-$PWD/weights}

case ${1:-download} in
    download)
        mkdir -p -- "$weights"
        hf download "$MODEL_REPO" "$MODEL_FILE" "$PLE_FILE" \
            --revision "$MODEL_REV" --local-dir "$weights"
        hf download "$DRAFT_REPO" "$DRAFT_FILE" \
            --revision "$DRAFT_REV" --local-dir "$weights"
        ;;
    verify) ;;
    *) printf 'Usage: %s [download|verify]\n' "$0" >&2; exit 64 ;;
esac

cd -- "$weights"
printf '%s  %s\n' "$MODEL_SHA256" "$MODEL_FILE" "$PLE_SHA256" "$PLE_FILE" \
    "$DRAFT_SHA256" "$DRAFT_FILE" | sha256sum --check --strict
