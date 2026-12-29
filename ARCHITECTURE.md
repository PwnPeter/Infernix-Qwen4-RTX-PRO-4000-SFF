# Architecture — Infernix Qwen4 35B A3B on NVIDIA RTX PRO 4000 Blackwell SFF (`SM 12.0a`, v1.1.0)

**Target:** `Qwen4-35B-A3B` (`NVFP4-FastQ-RHT16` + `DFlash2` + `20.48 GB` SSD PLE volume) · **Silicon:** NVIDIA RTX PRO 4000 Blackwell SFF (`SM 12.0a`, `70 SMs`, `48 MiB` L2, `24,467 MiB` GDDR7 ECC) · **Power/Clock Cap:** `60 W` TDP, `180–2,100 MHz` lock · **Container:** Rootless Podman, stock seccomp (`Seccomp: 2`), `--read-only`, `--network=none`

## 1. Core `v1.1.0` Runtime & Kernel Upgrades

### 1.1 Default-ON GDN Control & Paired Decode (`GDN_CONTROL=1`, `GDN_CONTROL_PAIR=1`)
- Enables the fused Gated DeltaNet speculative control matrix (`T=2..16`) and paired-lane control path (`gdn_control.h`) by default across solo and concurrent lanes (`0` NaNs, `0` pre-wait activation loads, `0` `LDG.E.CONSTANT`, `0` spills verified by both `gdn_order.awk` and `gdn_order_mma.awk` SASS gates).
- Delivers **+21.1% to +26.8% prompt prefill gains** (up to **5,916 tok/s** at 4K) and **+11.8% dual-lane `2× 75K` decode** (**196.7 tok/s**) while running strictly under a 60 W power cap.

### 1.2 Two-Tile QSA Descriptor Specialization (`src/ops/qsa/score_map.cuh`, `qsa_select.cu`)
- Templates `qsa_score_mma_kernel` on descriptor type: when `INFERNIX_RTX_QSA_MAP=1` and `<= 2` row tiles are active, launches with an 8-byte `ScorePair` descriptor, `MmaWorkMap<2>` (single-compare job lookup instead of binary search), and `2 * Tile` shared columns (compiling out the second 32-column read for `Tile <= 32`).
- Moves cooperative histogram/arrival clearing past the CTA-uniform dense vote so all-dense prefill passes skip clearing completely with bit-identical arithmetic.

### 1.3 Burst-Safe Bounded Hybrid SSD PLE I/O (`src/models/qwen4_exp/program/ngram_volume.{h,cpp}`)
- Routes prompt scans (`PleAccess::Scan`) and bursts of `>= 24` blocks (`INFERNIX_RTX_PLE_POOL_MIN=24`) directly to the 16-thread `ReaderPool` without monitoring, preventing cold prefill bursts from tripping a stall latch.
- Uses async Linux `libaio` for `1–23`-block warm decode reads (`644` async calls / `9,711` blocks observed live under stock Podman seccomp). On a transient slow group (`> 2 ms + 40 µs/block`), enters a bounded **10 s cooldown** (escalating up to 160 s on repeated spikes, resetting to 10 s after quiet recovery) instead of permanently disabling AIO for the process lifetime.
- Rollback knobs preserved: `INFERNIX_RTX_PLE_POOL_MIN=64`, `INFERNIX_RTX_PLE_AIO_COOLDOWN_MS=0`.

### 1.4 SM 12.0a Stack Hygiene, Boot & Memory Footprint
- Eliminates 3 SM 12.0a register/stack spills (`40 → 37` over project allowlist across `11,583` linked symbols, `0` new spills from `ScorePair` instantiations, `74 × sm_120a` cubins, `0` PTX).
- Cuts cold boot time to **`15 s`** (`-53%` vs `32 s` in v1.0.0) and trims peak container RSS to **`5,588 MiB`** (down from `5,771 MiB`), while keeping `24 GiB` VRAM residency intact with **`--vision` active (`1.20 s`)**.

## 2. Dual-Lane Long-Context Needle Audit (`bench/rtx_needle_audit.py`)
- Separates retrieval recall, garbled tokens, misses, and cross-lane bleed across `solo-A`, `solo-B`, `pair-AB`, and `pair-BA` arms at `2×75K` context with barrier-synchronized dual release.
- Verified **`0` cross-lane bleed** live on `v1.1.0` (`2×75K` dual-lane throughput **196.7 tok/s**, 5,229 tok/s prefill).

## 3. Offline Verification Gates
- `74 × sm_120a` native cubins, `0` PTX, `0` foreign architectures on both `infernix-serve` and `infernix-perplexity`.
- Both `gdn_order.awk` (`T=2..8`) and `gdn_order_mma.awk` (`T=9..16`) SASS dependency-wait gates PASS.
- `38/38` offline host CTests PASS (`0` failed, `0` skipped) under `Seccomp: 2` with no GPU devices exposed.
