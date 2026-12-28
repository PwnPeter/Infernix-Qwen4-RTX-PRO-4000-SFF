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
    echo "$product verified GDN T=2..8 activation loads after each path's dependency wait"
done
