# Architecture — Infernix Qwen4 35B A3B on NVIDIA RTX PRO 4000 Blackwell SFF (`SM 12.0a`, v1.2.0)

**Target:** `Qwen4-35B-A3B` (`NVFP4-FastQ-RHT16` + `DFlash2` + `20.48 GB` SSD PLE volume) · **Silicon:** NVIDIA RTX PRO 4000 Blackwell SFF (`SM 12.0a`, `70 SMs`, `48 MiB` L2, `24,467 MiB` GDDR7 ECC, `432 GB/s`) · **Power/Clock Cap:** `60 W` TDP, `180–2,100 MHz` lock · **Container:** Rootless Podman, stock seccomp (`Seccomp: 2`), `--read-only`, `--network=none`

## 1. Core `v1.2.0` Runtime & Kernel Upgrades

### 1.1 Batched QSA Prefill, Live Slices & Compact 512-Bin Histograms
*Files: `src/ops/qsa/score_map.cuh`, `src/ops/qsa/qsa_select.cu`, `src/models/qwen4_exp/execution/forward.cpp`*
- **Paired 256-column sparse MMA launches:** For sparse single-lane chunks divisible by 256, two grid planes score 128 columns each in a single launch paired with one 256-column selector, borrowing temporary unused arena space through attention while preserving per-column slice capacity and exact arithmetic.
- **Eager dense prompt bypass:** Single-lane uncaptured prompts whose logical key bound proves every column is dense (`floor(keys / ratio) <= budget / ratio`, up to 2,051 keys at ratio 4 / budget 2,048) write only dense sentinels with zero score or index kernel work.
- **Live-slice grid trimming & 512-bin histograms:** Trims inactive CTAs per live block count and maps nonnegative ordered FP32 score prefixes into 512 monotone bins (`1 MiB → 256 KiB` global histogram payload at 128 columns, full 64-bit tie resolution in the threshold bin).
- Delivers **6,158 tok/s** at 4K (+31.3% vs stock), **5,743 tok/s** at 100K (+30.2% vs stock, +7.6% vs v1.1), and **5,761 tok/s** at 2× 75K (+10.2% vs v1.1).

### 1.2 Default-ON GDN Control & Paired Decode (`GDN_CONTROL=1`, `GDN_CONTROL_PAIR=1`)
- Keeps the fused Gated DeltaNet speculative control matrix (`T=2..16`) and paired-lane control path (`gdn_control.h`) enabled by default across solo and concurrent lanes (`0` NaNs, `0` pre-wait activation loads, `0` `LDG.E.CONSTANT`, `0` spills verified by both `gdn_order.awk` and `gdn_order_mma.awk` SASS gates).

### 1.3 GPU and Host Cache Policy
- The SSD profile uses a **768 MiB** two-way GPU PLE payload (6,291,456 × 128-byte E4M3FN rows) and an **832 MiB** four-way host Clock payload under `--ngram-residency volume --ngram-cache-mib 0`.
- An eight-worker startup metadata walk warms file-system metadata once before requests; an incomplete walk keeps automatic reads safely on the positional pool.

### 1.4 PLE I/O Policy & Counters
*Files: `src/models/qwen4_exp/program/ple_issue.h`, `src/models/qwen4_exp/program/ngram_volume.{h,cpp}`*
- Routes startup, scans, confirmed leads, paired lanes, bursts (`>= 24` distinct blocks before subtracting retained offsets), and long solo decode (`>= 65,536` committed tokens via `INFERNIX_RTX_PLE_LONG_POOL_FROM=65536`) directly to the parallel `pread` pool without tripping AIO stalls.
- Warm solo decode groups below 24 blocks and below 65,536 tokens use monitored async Linux `libaio` under stock Podman seccomp. On a slow group (`> 2,000 µs + 40 µs/block`) or I/O error (always propagated), cooldown bounds retries by both time (`10 s → 20 s → 40 s`) and eligible group count (`64 → 128 → 256`), resetting cleanly on an on-time probe.
- Snapshot deltas (`SSD_aio_calls`, `SSD_aio_blocks`, `SSD_aio_stalls`, `SSD_aio_errors`, `SSD_aio_cooldowns`, `SSD_aio_busy`, `SSD_aio_cooled`, `SSD_long_pool`, `SSD_aio_resumes`, `SSD_pool_reason`) are reported volume-wide so shared I/O is never double-counted across lanes.

### 1.5 Fused VisionTower & SM-Aware MoE Combine
*Files: `src/models/qwen3_5/execution/vision_tower.cpp`, `src/ops/common/vision_qkv.h`, `src/ops/kernel/add_bias.cuh`, `src/ops/offloaded_sparse_moe/cuda/combine_plan.h`*
- Fuses BF16 bias + residual, BF16 bias + GELU (tanh FC1 / exact merger), and packed 16×72 axial QKV RoPE into single kernels, removing **109 kernel launches per image** (218 across 2 images) while preserving `1.20 s` two-image vision and `4/4` live contract pass.
- Scales unfused 2,048-wide MoE combine partitions to the observed 70-SM occupancy budget (`combine_plan.h`).

### 1.6 SM 12.0a Stack Hygiene
- Cuts SM 12.0a stack/local exceptions across `11,553` linked symbols from **`37 → 13`** (`-65%` vs v1.1, `-67.5%` vs stock) by narrowing unroll depth on Q5/FP8/BF16-P12/attention schedules, pruning unreachable Q8 pair tail instantiations, and sharing z-indexed VQ attention tiles.
- Preserves 74 native `sm_120a` cubins (`0` PTX) and `5.60 GiB` (`5,730 MiB`) peak host RAM inside the 24 GiB VRAM budget.

## 2. Runtime Knobs

All switches below carry the `INFERNIX_RTX_` prefix and default to the qualified `v1.2.0` SSD profile:

| Switch Suffix | Default | Effect |
| :--- | ---: | :--- |
| `QSA_PROMPT` / `QSA_BINS` / `QSA_MAP` / `QSA_QUERY` | 1 / 1 / 1 / 1 | Paired QSA prompt grouping, 512-bin histogram, compact score map, prepared split queries |
| `GDN_CONTROL` / `GDN_CONTROL_PAIR` | 1 / 1 | Fused GDN speculative control for widths 2–8 and paired 9–16 |
| `VISION_FUSE` / `VISION_QKV` | 1 / 1 | Fused VisionTower bias+residual/GELU and packed axial QKV RoPE |
| `COMBINE_WAVE` | 1 | SM-aware 70-SM MoE combine grid scheduling |
| `PLE_LONG_POOL_FROM` / `PLE_POOL_MIN` | 65,536 / 24 | Long-context solo pool cutoff (0 disables) and burst block threshold |
| `PLE_AIO_COOLDOWN_MS` / `PLE_AIO_COOLDOWN_ROUNDS` | 10,000 / 64 | Bounded AIO retry cooldown by elapsed ms and eligible group count |
| `PLE_PREAD_THREADS` | unset | Override automatic reader (`0` forces AIO; `8–16` forces positional workers) |

## 3. Verification Gates
- `74 × sm_120a` native cubins, `0` PTX, `0` foreign architectures, `<= 13` stack/local exceptions on both `infernix-serve` and `infernix-perplexity`.
- Both `gdn_order.awk` (`T=2..8`) and `gdn_order_mma.awk` (`T=9..16`) SASS dependency-wait gates PASS.
- `41/41` offline host CTests PASS (`0` failed, `0` skipped) under `Seccomp: 2` with no GPU devices exposed.
- Verified live `100K` needle recall (`136.3 tok/s`), `0` cross-lane bleed at `2× 75K` (`193.6 tok/s`, `bench/rtx_needle_audit.py`), and `4/4` live contract including two-image vision (`1.20 s`).
