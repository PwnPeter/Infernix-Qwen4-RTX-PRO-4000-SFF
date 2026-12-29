#!/usr/bin/env bash
# Exact symbols only. cuobjdump can succeed with empty SASS on a missing symbol.
set -euo pipefail
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
for product in infernix-serve infernix-perplexity; do
    binary=/build/apps/$product
    resources=/build/$product.res
    cuobjdump -res-usage "$binary" >"$resources"
    for t in {2..8}; do
        symbol=$(awk -v needle="gdn_control_rotate_skinnyILi${t}E" '
            $1 == "Function" && index($2, needle) { sub(/:$/, "", $2); print $2; matches++ }
            END { if (matches != 1) exit 1 }' "$resources")
        # Other cubins lack this per-file symbol. Keep diagnostics on failure.
        if ! cuobjdump -sass -fun "$symbol" "$binary" >"$tmp/asm" 2>"$tmp/errors" ||
           ! awk -v t="$t" -f tests/offline/gdn_order.awk "$tmp/asm"; then
            tail -3 "$tmp/errors" >&2
            exit 1
        fi
    done
    mma_symbol=$(awk '
        $1 == "Function" && index($2, "gdn_control_rotate_mma") { sub(/:$/, "", $2); print $2; matches++ }
        END { if (matches != 1) exit 1 }' "$resources")
    if ! cuobjdump -sass -fun "$mma_symbol" "$binary" >"$tmp/asm_mma" 2>"$tmp/errors_mma" ||
       ! awk -f tests/offline/gdn_order_mma.awk "$tmp/asm_mma"; then
        tail -3 "$tmp/errors_mma" >&2
        exit 1
    fi
    echo "$product verified GDN T=2..8 skinny AND T=9..16 MMA activation loads strictly after ACQBULK (0 spills, 0 LDG.E.CONSTANT)"
done
