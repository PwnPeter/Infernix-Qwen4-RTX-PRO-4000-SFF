# Digest-pinned CUDA 13.3.1 Ubuntu 24.04 images (override via env for air-gapped local mirrors).
ASTRA_DEVEL=${ASTRA_DEVEL:-docker.io/nvidia/cuda:13.3.1-devel-ubuntu24.04@sha256:03c372fd9c65fe7739279f8c65473b315dc61efaaffab03e1e65bc7be7aee61e}
ASTRA_RUNTIME=${ASTRA_RUNTIME:-docker.io/nvidia/cuda:13.3.1-runtime-ubuntu24.04@sha256:6155abf10c038d0daf166932f2b83865341ee1e9c92b452a6fae01c6ce31a5ac}
# Optional Clang fixture for offline syntax checks (does not enter the CUDA build or runtime).
ASTRA_CLANG=${ASTRA_CLANG:-}
ASTRA_TAG=${ASTRA_TAG:-localhost/infernix-qwen4-sm120:wave10}
# Only changes that affect the product belong in the compiled build ID.
astra_revision() {
    local revision
    revision=$(git log -1 --format=%H -- src include apps cmake third_party CMakeLists.txt)
    [[ -n $revision ]] || return 1
    if [[ -n $(git status --porcelain -- src include apps cmake third_party CMakeLists.txt) ]]; then
        revision+=-dirty
    fi
    printf '%s\n' "$revision"
}
