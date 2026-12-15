#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
source scripts/pins.sh

name=infernix-qwen4-sm120
base=http://127.0.0.1:8080
if [[ $(id -u) == 0 ]]; then
    printf 'Run this recipe as a rootless Podman user\n' >&2
    exit 1
fi

case ${1:-} in
    start)
        if [[ $# -gt 2 || ( $# == 2 && $2 != --dry-run ) ]]; then exit 64; fi
        dry_run=${2:-}
        weights=${INFERNIX_WEIGHTS:-$PWD/weights}
        gpu=${INFERNIX_GPU:-0}
        context=${INFERNIX_CONTEXT:-163840}
        prefix=${INFERNIX_HOST_CONTEXT_MIB:-4096}
        memory=${INFERNIX_MEMORY_MIB:-7168}
        label_disabled=${INFERNIX_DISABLE_SELINUX_LABEL:-0}
        if [[ ! "$gpu" =~ ^[0-9]+$ || ! "$context" =~ ^[1-9][0-9]{0,5}$ \
            || ! "$prefix" =~ ^(0|1024|2048|4096)$ || ! "$memory" =~ ^[1-9][0-9]{2,4}$ \
            || ! "$label_disabled" =~ ^[01]$ ]] || ((context > 163840)); then
            printf 'Invalid GPU index, context, memory or SELinux mode\n' >&2
            exit 64
        fi
        if ((memory < prefix + 1536)); then
            printf 'Container memory must leave at least 1536 MiB beyond the host prefix tier\n' >&2
            exit 64
        fi

        args=(podman run --detach --rm --name "$name" --pull=never --init
            --userns=keep-id --user "$(id -u):$(id -g)" --group-add=keep-groups
            --network=none --device "nvidia.com/gpu=$gpu"
            --cap-drop=ALL --security-opt=no-new-privileges
            --read-only --read-only-tmpfs=false --pids-limit=256
            "--memory=${memory}m" "--memory-swap=${memory}m"
            --ulimit=memlock=-1:-1 --ulimit=core=0:0
            --tmpfs=/tmp:rw,nosuid,nodev,size=128m,mode=1777
            --env=HOME=/tmp --env=CUDA_CACHE_PATH=/tmp/cuda-cache
            --env=INFERNIX_EXPERTS_ON_GPU=1 --env=INFERNIX_VISION_HEADROOM_MIB=64
            --env=INFERNIX_TMP_NO_UNIVER_TREES=1
            --env=INFERNIX_DRAFT_EXPERT_PRUNE=0 --env=INFERNIX_SSD_ONLY_WEIGHTS=1)
        mount_opts=ro,Z
        if [[ $label_disabled == 1 ]]; then
            args+=(--security-opt=label=disable)
            mount_opts=ro
        fi

        files=("$MODEL_FILE" "$PLE_FILE" "$DRAFT_FILE")
        sizes=("$MODEL_BYTES" "$PLE_BYTES" "$DRAFT_BYTES")
        mount_names=(model.infernix ple.ngram draft.infernix)
        for i in "${!files[@]}"; do
            file="$weights/${files[i]}"
            if [[ -z $dry_run ]]; then
                file=$(realpath -e -- "$file")
                if [[ ! -f $file || $(stat -c '%s' -- "$file") != "${sizes[i]}" ]]; then
                    printf 'Missing or incomplete artifact: %s\n' "${files[i]}" >&2
                    exit 1
                fi
            fi
            if [[ $file == *:* ]]; then
                printf 'Weights paths cannot contain a colon\n' >&2
                exit 64
            fi
            args+=(--volume "$file:/weights/${mount_names[i]}:$mount_opts")
        done
        image=$RUNTIME_IMAGE
        if [[ -z $dry_run ]]; then
            image=$(podman image inspect --format '{{.Id}}' "$RUNTIME_IMAGE")
        fi
        args+=("$image" /weights/model.infernix
            --ngram-volume /weights/ple.ngram --ngram-residency volume --ngram-cache-mib 0
            --max-context "$context" --max-concurrency 2 --kv-capacity "$context" --kv-dtype nvfp4
            --prefill-chunk 1536 --vram-headroom-mib 0 --expert-state off --no-thinking
            --ngram-draft-tokens 0 --host 127.0.0.1 --port 8080 --model-id qwen4-35b-a3b
            --expert-a4-activations --media-cache-mib 0 --vision
            --spec dflash2 --draft-tokens auto --lm-head-draft --draft-model /weights/draft.infernix)
        if [[ $prefix == 0 ]]; then
            args+=(--no-prefix-reuse)
        else
            args+=(--host-context-mib "$prefix")
        fi
        if [[ -n $dry_run ]]; then
            printf '%q ' "${args[@]}"
            printf '\n'
        else
            exec "${args[@]}"
        fi
        ;;
    stop) [[ $# == 1 ]] || exit 64; exec podman stop "$name" ;;
    logs) [[ $# == 1 ]] || exit 64; exec podman logs "$name" ;;
    health|models|metrics)
        [[ $# == 1 ]] || exit 64
        case $1 in
            health) route=/health ;;
            models) route=/v1/models ;;
            metrics) route='/metrics?format=json' ;;
        esac
        exec podman exec "$name" curl --noproxy '*' --fail-with-body --silent --show-error \
            --max-time 10 "$base$route"
        ;;
    chat|responses)
        [[ $# == 1 ]] || exit 64
        route=/v1/chat/completions
        if [[ $1 == responses ]]; then route=/v1/responses; fi
        exec podman exec -i "$name" curl --noproxy '*' --fail-with-body --silent --show-error \
            --max-time 300 --header 'Content-Type: application/json' --data-binary @- "$base$route"
        ;;
    *) printf 'Usage: %s start [--dry-run] | stop | logs | health | models | metrics | chat | responses\n' "$0" >&2; exit 64 ;;
esac
