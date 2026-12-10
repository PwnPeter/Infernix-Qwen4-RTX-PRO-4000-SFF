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
jobs=${INFERNIX_BUILD_JOBS:-3}
if [[ ! "$jobs" =~ ^[1-9][0-9]?$ ]]; then
    printf 'INFERNIX_BUILD_JOBS must be between 1 and 99\n' >&2
    exit 64
fi
if [[ $mode == build && $(id -u) == 0 ]]; then
    printf 'Build with rootless Podman from an unprivileged user account\n' >&2
    exit 1
fi

printf '%s  %s\n' "$PATCH_SHA256" patches/sm120-ssd.patch | sha256sum --check --status
staging=$(mktemp -d "${TMPDIR:-/tmp}/infernix-qwen4-build.XXXXXXXX")
trap 'rm -rf -- "$staging"' EXIT
mkdir "$staging/source"
if [[ -n ${INFERNIX_SOURCE:-} ]]; then
    upstream=$(realpath -- "$INFERNIX_SOURCE")
else
    upstream="$staging/upstream"
    git init --quiet "$upstream"
    git -C "$upstream" fetch --quiet --depth=1 "$ENGINE_REPO" "$ENGINE_COMMIT"
fi
[[ $(git -C "$upstream" rev-parse --verify "$ENGINE_COMMIT^{commit}") == "$ENGINE_COMMIT" ]]
git -C "$upstream" archive "$ENGINE_COMMIT" | tar -xf - -C "$staging/source"
git -C "$staging/source" apply --check --whitespace=error "$root/patches/sm120-ssd.patch"
git -C "$staging/source" apply --whitespace=error "$root/patches/sm120-ssd.patch"
printf 'Pinned upstream %s and SM120/SSD patch verified\n' "$ENGINE_COMMIT"
if [[ $mode == --check ]]; then
    exit 0
fi
if [[ -e "$staging/upstream/.git" ]]; then
    # Keep upstream history outside the image build context.
    mv -- "$staging/upstream" "$staging/.upstream"
    printf '%s\n' .upstream > "$staging/.containerignore"
fi
podman build --pull=missing --platform=linux/amd64 \
    --build-arg "ENGINE_COMMIT=$ENGINE_COMMIT" --build-arg "BUILD_JOBS=$jobs" \
    --tag "$RUNTIME_IMAGE" --file "$root/Containerfile" "$staging"
