#!/usr/bin/env bash
# One fresh process per layout, the same 832 MiB Clock and 262,144
# distinct synthetic 128-byte rows. Include the entire host process in
# the peak, including the packed layout's additional mapping metadata.
set -euo pipefail
export INFERNIX_TEST_DIRECT_IO_DIR
INFERNIX_TEST_DIRECT_IO_DIR=$(mktemp -d)
trap 'rm -rf "$INFERNIX_TEST_DIRECT_IO_DIR"' EXIT
export INFERNIX_SSD_PLE_CACHE_MIB=832 INFERNIX_RTX_PLE_SPARSE_CLOCK=1
export INFERNIX_RTX_PLE_WARM=0 INFERNIX_RTX_PLE_PREAD_THREADS=16
control=$(INFERNIX_RTX_PLE_PACK_CLOCK=0 "$1" --cache-footprint)
packed=$(INFERNIX_RTX_PLE_PACK_CLOCK=1 "$1" --cache-footprint)
printf 'way-major %s\npacked %s\n' "$control" "$packed"
[[ $control == 'slots=6815744 rows=262154 reads='* && ${control% peak_rss_kib=*} == "${packed% peak_rss_kib=*}" ]]
# A regression to scattered first writes faults most of a 208 MiB way.
# Leave ample room for process startup variation and the extra metadata.
(( ${control##*=} - ${packed##*=} >= 65536 ))
