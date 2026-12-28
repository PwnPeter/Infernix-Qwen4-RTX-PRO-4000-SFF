#!/usr/bin/env bash
# Shared by the actual parser/Engine contract test and the network-isolated live procedure.
model=Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix.infernix
ple=Qwen4-35B-A3B-NVFP4-Infernix.infernix.ngram
draft=Qwen4-35B-A3B-DFlash2-Infernix.infernix
serve_args=(
    "/weights/$model" --ngram-volume "/weights/$ple" --ngram-residency volume --ngram-cache-mib 0
    --max-context 163840 --max-concurrency 2 --kv-capacity 163840 --kv-dtype nvfp4
    --prefill-chunk 1536 --vram-headroom-mib 0 --expert-state off --no-thinking --ngram-draft-tokens 0
    --host 127.0.0.1 --port 18017 --model-id qwen4-35b-a3b --expert-a4-activations --media-cache-mib 0
    --vision --host-context-mib 4096 --spec dflash2 --draft-tokens auto --lm-head-draft
    --draft-model "/weights/$draft"
)
if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
    set -euo pipefail
    exec "$1" "${serve_args[@]}"
fi
