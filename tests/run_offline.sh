#!/usr/bin/env bash
# No GPU devices, CDI hooks, checkpoints, package downloads or network.
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
source tests/offline/images.sh
for script in build_fedora.sh tests/run_offline.sh tests/offline/*.sh; do bash -n "$script"; done
git diff --check
git diff --cached --check
./build_fedora.sh --plan
revision=$(astra_revision)
if ! podman image exists "$ASTRA_TAG" ||
   [[ $(podman image inspect --format '{{index .Config.Labels "org.opencontainers.image.revision"}}' "$ASTRA_TAG") != "$revision" ||
      $revision == *-dirty ]]; then
    ./build_fedora.sh
fi
[[ $(podman image inspect --format '{{.Config.Entrypoint}}' "$ASTRA_TAG") == '[/usr/local/bin/infernix-serve]' ]]
tests/offline/container.sh '
    cc=/opt/rocm/core-10.2/lib/llvm/bin/clang++
    "$cc" --no-default-config --version
    "$cc" --no-default-config -std=c++20 -Wall -Wextra -Werror -I src -fsyntax-only \
        tests/models/qwen4_exp/test_pair_width.cpp tests/runtime/test_draft_length.cpp' clang
tests/offline/container.sh "
    export INFERNIX_BUILD_ID=$revision-astra-wave13
    export LIBRARY_PATH=/usr/local/cuda/lib64/stubs
    g++ -std=c++20 -Wall -Wextra -Werror -I src -fsyntax-only src/core/read_only_file_posix.cpp
    nvcc --version
    bash tests/offline/configure.sh -DINFERNIX_RTX_OFFLINE_TESTS=ON
    nice -n 10 ninja -C /build -j${BUILD_JOBS:-4} infernix-serve infernix-perplexity astra_checks
    bash tests/offline/cubins.sh
    bash tests/offline/gdn_order.sh"
# Only parse the linked ELF resource reports here. No CUDA library or
# executable is loaded by the host interpreter.
PYTHONPATH=tools/cuda_stack python3.11 -B tests/offline/stack.py build-astra
python3.11 -B tests/offline/test_needle_audit.py
tests/offline/container.sh '
    export TMPDIR=/build LD_LIBRARY_PATH=/offline-driver:/usr/local/cuda/lib64
    if compgen -G "/dev/nvidia*" >/dev/null; then exit 1; fi
    grep -Eq "^Seccomp:[[:space:]]+2$" /proc/self/status
    linked=$(ldd /build/tests/offline/astra_profile)
    [[ $linked != *"not found"* && $linked != *"/stubs/"* ]]
    ctest --test-dir /build --no-tests=error -j3 --output-on-failure | tee /build/astra-ctest.log
    grep -Fxq "100% tests passed, 0 tests failed out of 41" /build/astra-ctest.log
    if grep -Eiq "skipped|not run|disabled" /build/astra-ctest.log; then exit 1; fi' host
# Resolve the real driver DSO for dynamic linking only. There is no GPU
# passthrough. --help exits before creating the model or the device context.
tests/offline/container.sh '
    export LD_LIBRARY_PATH=/offline-driver:/usr/local/cuda/lib64
    if compgen -G "/dev/nvidia*" >/dev/null; then exit 1; fi
    grep -Eq "^Seccomp:[[:space:]]+2$" /proc/self/status
    [[ $INFERNIX_DRAFT_EXPERT_PRUNE == 0 && $INFERNIX_SSD_ONLY_WEIGHTS == 1 && $INFERNIX_EXPERTS_ON_GPU == 1 ]]
    [[ ${INFERNIX_RTX_GDN_CONTROL:-1} == 1 && ${INFERNIX_RTX_GDN_CONTROL_PAIR:-1} == 1 ]]
    for tool in infernix-serve infernix-perplexity; do
        binary=/usr/local/bin/$tool
        linked=$(ldd "$binary")
        [[ $linked != *"not found"* && $linked == *"libcuda.so.1 => /offline-driver/"* && $linked != *"/stubs/"* ]]
        built=$(sha256sum "/built/$tool")
        installed=$(sha256sum "$binary")
        [[ ${installed%% *} == "${built%% *}" ]]
        "$binary" --help > "/tmp/$tool" 2>&1
        grep -q "usage:.*$tool" "/tmp/$tool"
        echo "$tool packaged binary, libraries and help verified"
    done
    for option in --max-context --kv-capacity --draft-model --lm-head-draft --ngram-volume --vision --expert-a4-activations INFERNIX_SSD_GPU_PLE_CACHE_MIB; do
        grep -q -- "$option" /tmp/infernix-serve
    done
    grep -q "defaults to 832 MiB on the host" /tmp/infernix-serve
    grep -q -- --kl-reference /tmp/infernix-perplexity' runtime
echo 'PASS offline verification. 41 host tests, 0 failed, 0 skipped. Native SM120a server, scorer, SASS gates and needle audit verified.'
