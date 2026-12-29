#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
root=$PWD
source scripts/pins.sh

mode=${1:-build}
if [[ $# -gt 1 || ( "$mode" != build && "$mode" != --check ) ]]; then
    printf 'Usage: %s [build|--check]\n' "$0" >&2
    exit 64
fi
jobs=${INFERNIX_BUILD_JOBS:-4}
if [[ ! "$jobs" =~ ^[1-9][0-9]?$ ]]; then
    printf 'INFERNIX_BUILD_JOBS must be between 1 and 99\n' >&2
    exit 64
fi
if [[ $mode == build && $(id -u) == 0 ]]; then
    printf 'Build with rootless Podman from an unprivileged user account\n' >&2
    exit 1
fi

for required in Containerfile CMakeLists.txt tests/offline/configure.sh tests/offline/cubins.sh; do
    if [[ ! -f "$root/$required" ]]; then
        printf 'Missing required build input: %s\n' "$required" >&2
        exit 1
    fi
done
for script in scripts/*.sh tests/offline/*.sh; do
    bash -n "$script"
done

revision=$ENGINE_COMMIT
if git -C "$root" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    rev=$(git -C "$root" log -1 --format=%H -- src include apps cmake third_party CMakeLists.txt 2>/dev/null || true)
    if [[ -n $rev ]]; then
        revision=$rev
    fi
fi

printf 'SM 12.0a v1.1.0 in-repo source tree verified (revision %s)\n' "${revision:0:12}"
if [[ $mode == --check ]]; then
    exit 0
fi

podman build --pull=missing --platform=linux/amd64 \
    --build-arg "ENGINE_COMMIT=$revision" --build-arg "BUILD_JOBS=$jobs" \
    --tag "$RUNTIME_IMAGE" --file "$root/Containerfile" "$root"
