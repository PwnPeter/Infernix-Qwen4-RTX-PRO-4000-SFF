#!/usr/bin/env bash
# nvlink each CUDA operator family, then combine only the generated host stubs.
set -euo pipefail
args=("$@")
start=-1
end=-1
for i in "${!args[@]}"; do
  case "${args[i]}" in
    -dlink) start=$((i + 1)) ;;
    -o) end=$i ;;
  esac
done
if ((start < 0)); then exec "$@"; fi
if ((end <= start)); then exit 2; fi
target=${args[end+1]}
temp=$(mktemp -d -- "$(dirname "$target")/infernix-cuda-link-XXXXXX")
trap 'rm -rf -- "$temp"' EXIT
inputs=()
for object in "${args[@]:start:end-start}"; do
  case "$object" in
    *.cu.o) inputs+=("$object") ;;
    *.o) ;;
    *) echo "Unexpected CUDA linker input $object" >&2; exit 2 ;;
  esac
done

declare -A need_codebook
owner=
ninja -t deps "${inputs[@]}" > "$temp/deps"
while IFS= read -r line; do
  case "$line" in
    *': #deps '*) owner=${line%%: #deps *} ;;
    */ops/kv_cache/vq2_codec.cuh) need_codebook["$owner"]=1 ;;
  esac
done < "$temp/deps"
codebook_seen=
for object in "${inputs[@]}"; do
  relative=${object#*infernix_ops.dir/}
  family=${relative%%/*}
  rest=${relative#*/}
  if [[ -v 'need_codebook[$object]' ]]; then
    # The VQ2 codebook has external device symbols shared by these translation units.
    family=vq2-codebook
    if [[ $object == */vq2_codebook.cu.o ]]; then codebook_seen=1; fi
  elif [[ $rest == */* ]]; then
    family+=-${rest%%/*}
  fi
  printf '%s\0' "$object" >> "$temp/$family.list"
done
if [[ -z $codebook_seen ]]; then echo "Missing VQ2 device symbol group" >&2; exit 2; fi
outputs=()
for list in "$temp"/*.list; do
  mapfile -d '' -t files < "$list"
  output=${list%.list}.o
  "${args[@]:0:start}" "${files[@]}" -o "$output" "${args[@]:end+2}"
  outputs+=("$output")
  echo "CUDA module $(basename "$output") with ${#files[@]} compilation units" >&2
done
ld -r -o "$target" "${outputs[@]}"
