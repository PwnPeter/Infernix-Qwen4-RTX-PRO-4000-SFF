#!/usr/bin/env bash
# Run only offline build/test commands. The toolchain is also the first stage of Containerfile.
set -euo pipefail
cd "$(dirname "$0")/../.."
source tests/offline/images.sh
[[ $(podman info --format '{{.Host.Security.Rootless}}') == true ]]
root=$(podman info --format '{{.Store.GraphRoot}}')
image=$ASTRA_DEVEL
[[ ${2:-} != clang ]] || image=$ASTRA_CLANG
mounts=(--tmpfs=/tmp:rw,exec,nosuid,nodev,size=3g -v "$PWD:/src:ro" -v "$PWD/build-astra:/build:rw" --workdir /src)
if [[ ${2:-} == runtime ]]; then
    digest=$(podman image inspect --format '{{.Digest}}' "$ASTRA_TAG")
    image="${ASTRA_TAG%:*}@$digest"
    mounts=(--tmpfs=/tmp:rw,nosuid,nodev,size=128m --user=1000:1000 --pids-limit=256 --ulimit=memlock=-1:-1
            -v "$PWD/build-astra/apps:/built:ro" --workdir /tmp)
fi
# Resolve linked host symbols with the real driver DSO. Never expose a device
# or run a CDI hook. The image itself contains no driver or runtime stubs.
if [[ ${2:-} == runtime || ${2:-} == host ]]; then
    driver=$(readlink -e /usr/lib64/libcuda.so.1)
    [[ -f $driver ]]
    mounts+=(-v "$driver:/offline-driver/libcuda.so.1:ro")
fi
[[ $image =~ ^.+@sha256:[0-9a-f]{64}$ ]]
[[ $(podman image inspect --format '{{.Digest}}' "$image") == "${image##*@}" ]]
id=$(podman image inspect --format '{{.Id}}' "$image")
name=infernix-astra-offline-$$
umask 077
mkdir -p .local/astra build-astra
log="$PWD/.local/astra/$name.log"
{
    date -u
    echo "Infernix offline validation $name $image $id"
    df -h / "$root"
    podman images --no-trunc --format '{{.Repository}}:{{.Tag}} {{.ID}} {{.Digest}}'
    podman ps -a --format '{{.Names}} {{.Image}} {{.Status}}'
} > "$log"
cleanup() {
    local rc=$?
    trap - EXIT
    if [[ -n ${cid:-} ]]; then
        podman rm -f "$cid" >>"$log" || rc=1
        if podman container exists "$cid"; then rc=1; fi
    fi
    { date -u; echo "exit $rc, shared images and deliverable retained, no images created"; df -h / "$root"; } >> "$log"
    exit "$rc"
}
trap cleanup EXIT
cid=$(podman create --name "$name" --pull=never --network=none --read-only --memory=6800m --memory-swap=6800m \
    --security-opt=label=disable --security-opt=no-new-privileges --cap-drop=ALL \
    "${mounts[@]}" --entrypoint /bin/bash "$image" -euo pipefail -c "$1")
{
    podman inspect --format '{{.Id}} {{range .Mounts}}{{.Source}} -> {{.Destination}} rw={{.RW}} {{end}}' "$cid"
    echo "tmpfs /tmp rw, internal port none, host publication none"
    publication=$(podman port "$cid")
    [[ -z $publication ]]
} >> "$log"
podman start --attach "$cid"
[[ $(podman inspect --format '{{.State.ExitCode}}' "$cid") == 0 ]]
