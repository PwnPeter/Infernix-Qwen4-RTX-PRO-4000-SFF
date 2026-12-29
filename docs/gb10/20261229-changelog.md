# 2026-12-29 · Opus Wave 12 and GB10 rebase notes

## Range and scope

The upstream base is `origin/main` at `cdb0b6a2be4c2d8b653a0e0d56c3074d4749a91c`. The Wave 12 seed is the
Gemini Wave 11 head `0beb36f4`. The packaged product revision is
`83fc0b1515697c0545bdddf976e9014d47cfb883`. The documentation commit that adds this entry follows it.

* Upstream through the product revision, excluding `cuda-kernel-toolkit/`: 191 files changed, 13988 insertions(+), 1122 deletions(-).
* Wave 11 seed through the product revision: 12 files changed, 449 insertions(+), 144 deletions(-).
* The integrated `cuda-kernel-toolkit/` is intentionally excluded from file enumeration. It has no changes in
  this range or relative to upstream. A, M and D refer to this wave's range. The earlier entries remain
  intact. The policy at the start of each subsystem is the default for resolving rebase conflicts.

The [release record](../waves/WAVE_12_FINAL_SUMMARY.md) separates offline evidence from open live gates. The
[design](../waves/WAVE_12_ARCHITECTURE.md) covers the two-tile QSA descriptor, the dense-pass clear skip and
the bounded hybrid PLE AIO policy.

## Why retain architecture-specific choices

GB10 uses 48 SMs and a unified 128 GiB LPDDR5X pool. Keep its wave sizing, zero-staging mapped paths and
fully device-resident MoE over upstream 170-SM constants and host offloading. Grace has 20 big.LITTLE
ARMv9.2 cores; measure CPU threading independently. Keep 1:1 FP32 accumulation Tensor Core parity, `__vsub4`
emulation and FMA contraction safeguards, plus GB10's bandwidth-bound decode amortization and speculative
widths.

The Wave 12 QSA changes contain no SM-count, L2 or clock constant. They apply to SM121a unchanged. The PLE
policy only affects the SSD-only RTX profile (`INFERNIX_SSD_ONLY_WEIGHTS=1`). GB10's resident tables do not
use it.

## Models, experts and PLE

Preserve GB10 resident PLE tables and device-resident MoE. Accept upstream math or config fixes with
adaptations. Keep the bounded RTX issue policy confined to the SSD-only volume.

| Action and path | Mechanism |
|---|---|
| M `src/models/qwen4_exp/program/ngram_volume.h`, M `src/models/qwen4_exp/program/ngram_volume.cpp` | Hybrid sends prompt scans and 24+-block groups to the pool unmonitored. A slow small warm group opens a 10 s cooldown that doubles on repeats (max 16×) instead of a lifetime latch. `INFERNIX_RTX_PLE_AIO_COOLDOWN_MS=0` restores the latch. |

## Ops and quantization

Preserve GB10 sliced-K, launch bounds and FP32 accumulation. The QSA change keeps the arithmetic and only
specializes the launch descriptor.

| Action and path | Mechanism |
|---|---|
| M `src/ops/qsa/qsa_select.cu`, A `src/ops/qsa/score_map.cuh` | Two-tile `ScorePair` descriptor, `MmaWorkMap<2>` and `2 * Tile` shared columns under `INFERNIX_RTX_QSA_MAP`. The state clear is skipped on all-dense passes. Descriptor and work-map types are host-callable. |

## Build, serving and tests

| Action and path | Mechanism |
|---|---|
| M `Containerfile`, M `tests/offline/images.sh`, M `tests/run_offline.sh` | Tag `localhost/infernix-qwen4-opus:wave12`, stamp `-opus-wave12` and expect 38 host tests. |
| M `docs/serving.md` | Document the bounded PLE AIO contract and its controls. |
| A `tests/offline/test_wave12_host.cpp`, M `tests/offline/CMakeLists.txt` | Check the pair descriptor and two-entry work map against the general forms, plus burst, scan and cooldown routing. |
| M `tests/models/qwen4_exp/test_ngram_volume_ssd_cache.cpp`, M `tests/offline/test_wave11_host.cpp` | Check the bounded cooldown with injected clocks: backoff cap, reset, stale stamps, lifetime causes, the 24-block boundary on a real volume, and env validation. |
