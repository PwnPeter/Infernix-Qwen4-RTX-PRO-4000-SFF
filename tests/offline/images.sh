# Pre-provisioned 13.3.1 Ubuntu 24.04 images, including the recipe's apt dependencies.
ASTRA_DEVEL=localhost/qwen4-ninfer-build@sha256:e67aac983f1ecd84f889f00708bc26f67a2b8f079d84827d75455f9e479cd754
ASTRA_RUNTIME=localhost/qwen4-ninfer-runtime@sha256:5cd22e69b9e322e14dd67b58f46e6f701a47a2544b599de3300075b8fa65510b
# The local offline test fixture supplies LLVM 24. It does not enter the CUDA build or runtime.
ASTRA_CLANG=localhost/mistral5-nano-astra@sha256:86d3907d8c529cab80dc1dc10f1e429a58ce4c8ea00a6d285c0c94093bf782e5
ASTRA_TAG=localhost/infernix-qwen4-astra:wave13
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
