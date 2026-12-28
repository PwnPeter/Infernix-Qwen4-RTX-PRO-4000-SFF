#!/usr/bin/env bash
set -euo pipefail
export INFERNIX_SSD_ONLY_WEIGHTS=1
old=$(INFERNIX_RTX_WORKSPACE=0 "$1")
new=$(INFERNIX_RTX_WORKSPACE=1 "$1")
[[ "$old" =~ ^[0-9]+$ && "$new" =~ ^[0-9]+$ ]]
((new < old))
printf 'H=2048 T=1536 synthetic forward arena in bytes, additive %s, scoped %s, saved %s\n' "$old" "$new" "$((old-new))"
