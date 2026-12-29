#!/usr/bin/env bash
# Rootless offline build. --plan verifies all local inputs without creating an image.
set -euo pipefail
cd "$(dirname "$0")"
source tests/offline/images.sh
[[ $# == 0 || ( $# == 1 && $1 == --plan ) ]] || { echo "usage: $0 [--plan]" >&2; exit 2; }
[[ $(podman info --format '{{.Host.Security.Rootless}}') == true ]]
root=$(podman info --format '{{.Store.GraphRoot}}')
revision=$(astra_revision)
jobs=${BUILD_JOBS:-4}
[[ $jobs =~ ^[1-4]$ ]] || { echo "BUILD_JOBS must be 1..4" >&2; exit 2; }
umask 077
mkdir -p .local/astra build-astra
log="$PWD/.local/astra/build-$$.log"
{
    date -u
    echo "Infernix build $revision, no internal or published port"
    df -h / "$root"
    podman images --no-trunc --format '{{.Repository}}:{{.Tag}} {{.ID}} {{.Digest}}'
    podman ps -a --format '{{.Names}} {{.Image}} {{.Status}}'
} >"$log"
for image in "$ASTRA_DEVEL" "$ASTRA_RUNTIME"; do
    [[ $image =~ ^.+@sha256:[0-9a-f]{64}$ ]]
    [[ $(podman image inspect --format '{{.Digest}}' "$image") == "${image##*@}" ]]
    podman image inspect --format "$image {{.Id}}" "$image" | tee -a "$log"
done
[[ $(awk '$1 == "FROM" { print $2 }' Containerfile) == "$ASTRA_DEVEL"$'\n'"$ASTRA_RUNTIME" ]]
# The read-only bind preserves source mtimes for the same Ninja tree as run_offline.sh.
# COPY directives also allow a clean build without either bind mount.
build=(podman build --network=none --pull=never --layers=false --force-rm --rm
       --security-opt=label=disable --memory=6800m --memory-swap=6800m
       --volume "$PWD:/src:ro" --volume "$PWD/build-astra:/build:rw"
       --build-arg "ENGINE_COMMIT=$revision" --build-arg "BUILD_JOBS=$jobs"
       --tag "$ASTRA_TAG" --file Containerfile .)
printf '%q ' "${build[@]}"; printf '\n'
if [[ ${1:-} == --plan ]]; then exit 0; fi
finish() {
    local rc=$?
    { date -u; echo "exit $rc"; df -h / "$root"; podman ps -a --format '{{.Names}} {{.Image}}'; } >>"$log"
}
trap finish EXIT
printf '%s -> /src ro\n%s/build-astra -> /build rw\n' "$PWD" "$PWD" >>"$log"
"${build[@]}"
digest=$(podman image inspect --format '{{.Digest}}' "$ASTRA_TAG")
pinned="${ASTRA_TAG%:*}@$digest"
[[ $digest =~ ^sha256:[0-9a-f]{64}$ ]]
[[ $(podman image inspect --format '{{.Digest}}' "$pinned") == "$digest" ]]
podman image inspect --format "$ASTRA_TAG $pinned {{.Id}}" "$pinned" | tee -a "$log"
