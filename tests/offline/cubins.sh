#!/usr/bin/env bash
# Inspect each linked product, not an arbitrary .cu.o. Never dump a whole binary's SASS.
set -euo pipefail
grep -Eq '^CMAKE_CUDA_ARCHITECTURES:[^=]+=120a-real$' /build/CMakeCache.txt
for product in infernix-serve infernix-perplexity; do
    list=/build/$product.elf-list
    cuobjdump --list-elf "/build/apps/$product" >"$list"
    count=$(grep -cE 'sm_120a([.]|$)' "$list")
    [[ $count -eq 74 && $count == "$(grep -c '^ELF file' "$list")" ]]
    ptx=/build/$product.ptx-list
    cuobjdump --list-ptx "/build/apps/$product" >"$ptx" 2>&1
    if grep -Eiq 'PTX file[[:space:]]+[0-9]+|[.]ptx([[:space:]]|$)' "$ptx"; then exit 1; fi
    if grep -E 'sm_[0-9]+' "$list" | grep -vE 'sm_120a([.]|$)'; then exit 1; fi
    echo "$product verified $count sm_120a cubins, no PTX or other architecture"
done
