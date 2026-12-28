# Astra Wave 4 release record

**Offline build and host verification passed on Fedora x86-64 on 27 December 2026. Live qualification remains open.** No RTX access, GPU query, model invocation, checkpoint change or deployment occurred. The candidate is on `wave4-astra`, based on Astra Wave 3 `9f980e40`. The [architecture](WAVE_4_ARCHITECTURE.md) describes the execution path. Model paths beginning with `program/` or `execution/` below are relative to `src/models/qwen4_exp/`. The [live runbook](../../VERIFY_RTX.md) defines the acceptance gates.

| Delivered item | Identity |
|---|---|
| Local tag | `localhost/infernix-qwen4-astra:wave4` |
| Verified manifest | `localhost/infernix-qwen4-astra@sha256:d6c3cb52b48c91f6a9a93c59c769b0d082cba4be8552902af91c96180079cc66` |
| Immutable local image ID | `bfdaff32dcfb6538950d5f5338f0d6515da2cdd23b120ff2b70fc062f362f3d4` |
| Product revision in image | `7e3938fd686968be38734ffa57448f6bd091e881` |
| Packaging revision | `8d0b51fa` |
| Installed | `/usr/local/bin/infernix-serve` and `/usr/local/bin/infernix-perplexity` |

The package selects SSD mode, resident experts, flat speculation and zero expert pruning. The [production argument vector](../../tests/offline/profile.sh) keeps the pinned FastQ RHT16, PLE and DFlash2 artifacts, vision, 4,096 MiB host prefix budget, two lanes, 163,840 shared NVFP4 KV tokens, W4A4 experts and chunk 1,536. No recipe, protocol or model parameter changed. The image revision tracks the last product code change separately from build scripts and documentation.

## What changed and why

### 1. Guard packed DFlash2 with current confidence and per-lane cost

**Pourquoi.** The Wave 3 leaderboard shows 49.6% short C1 acceptance against Opus's 60.9%, a loss of 11.3 percentage points. Packed server C2 reached 466.69 tok/s (+15.0% over the 406.02 Wave 2 control), yet wall throughput fell from 175.53 to 168.74 tok/s. At 100K Astra accepted 269/687 offers against 290/485. That is about 42% more offers, with 418 versus 195 unaccepted. Source inspection identified a concrete mismatch. `PairAcceptance::forecast` fixed verification width before seeing this round's confidence. It started with three full rounds, optimistic 0.9 priors for rarely reached ranks, probes and shared rank history. The proposal still used the correct lane slot, current `state_tokens` frontier and last anchor in the inspected code. Aggregate telemetry cannot prove a stale ring or quantify the part caused by width alone.

**Comment.** `ProgramImpl::chained_verify` in `program/dflash2_program.cpp` and `PleDraftPrice` in `program/pair_width.h` separately calibrate C1 and C2. A second greedy walk in `candidate_selector_path.cu` provides a draw-independent confidence plane. Uncertain lanes select a prefix by expected tokens per priced step before target PLE hydration. After three observations, under 50% decayed acceptance with ≥40% misses or ≥250 µs read time per column caps the lane at two. Two consecutive rounds accepting six or more and ≥80% decayed acceptance allow full-width pipelining. The peer and next solo round have independent allowances. The selector still computes the full block. Its extra walk and a guarded synchronization can cost time.

When width order reverses, `speculative_swap_pair` moves IDs and complete sparse laws together. The original slot, sampling and commit permutation remains authoritative. The existing 42 graph keys already cover 2+7, 3+7, 2+2 and 4+7 drafts in 11, 12, 6 and 13 columns. No duplicate graphs were added. `INFERNIX_RTX_DRAFT_GUARD=0` restores the prior forecast, `INFERNIX_RTX_DRAFT_IO=0` removes the I/O premium and cap, and `INFERNIX_RTX_CHAIN=0` selects rectangular verification. Reproducible sampling, lossless, constrained and incompatible routes bypass this adaptive chain. Ordinary sampled fast trajectories can vary with chosen width.

**Transférabilité.** GB10 and Strix Halo can reuse independent confidence, per-concurrency histories and exact prefix packing. Refit marginal costs under each UMA bandwidth ceiling and omit disk pricing for resident data.

### 2. Overlap known anchors with drafting

**Pourquoi.** Wave 3 request 11 logged 249 chained rounds, 9,863 SSD reads and 500.36 ms attributed to reads for 384 generated tokens. Elapsed reader time includes work that may overlap the GPU.

**Comment.** `PleReader::Round` in `program/ple_reader.h` serializes a known-anchor read and the exact selected prefix on one persistent worker. `prefetch_ple_anchors` skips device hits. Verification submission can proceed while anchors are still on disk. A pinned sequence word, safe failure publication and a drain on exception preserve ordering. The extra lookup or split batch may hurt. Set `INFERNIX_RTX_PLE_PRIME=0` to disable guarded priming. Unselected tails make no target PLE requests. Selected ranks can still be rejected.

**Transférabilité.** On GB10 or Strix, overlap independent CPU preparation only where it reduces exposed latency. Preserve one owner per mutable staging area and measure shared-memory contention.

### 3. Protect demand and count first touches

**Pourquoi.** Request 11 had 1,001 GPU and 544 host hits from 11,408 accesses, about 13.5%. The preceding prompt's 796,864 lookups were fewer than the 6,291,456 device slots, and long prefills hit the GPU 99.52–99.93% of the time. A complete flush is unproven. Contextual hashes can produce compulsory misses even for common words. Opus Wave 3 showed that a 768 MiB GPU and 1,024 MiB host payload was viable on its implementation.

**Comment.** `PleDirectory` in `program/ple_directory.h` protects the last demand way in each pair during scans. The four-way `NgramVolume` Clock in `program/ngram_volume.cpp` prefers an unprotected victim. Pinned readers, duplicate staging, writer exclusion and abort invalidation preserve raw bytes. This policy can displace useful prompt rows and protects selected drafts even if later rejected. Reusing the tag for a pending writer cuts the GPU shadow from 51 to 27 MiB on the host. A 19.07 MiB bitmap counts first directory touches and distinguishes them from revisits. `INFERNIX_RTX_PLE_GPU_PROTECT`, `INFERNIX_RTX_PLE_HOST_PROTECT` and `INFERNIX_RTX_PLE_CENSUS` default to 1. Set each to 0 independently. Compare `INFERNIX_SSD_PLE_CACHE_MIB=768` with the new 1,024 at fixed GPU 768.

With an 8 MiB synthetic Clock and a scan of 196,608 different rows, the eight demand rows survived with protection. The post-scan query issued zero reads versus one 4 KiB block without protection. This verifies a replacement rule on a controlled fixture. The real trace may have insufficient reuse to reach 60–85%.

**Transférabilité.** Use a single demand-aware table on GB10's unified LPDDR5X or Strix's shared memory. Measure compulsory misses before reserving space for a second copy.

### 4. Test smaller parallel SSD bursts

**Pourquoi.** Cold 16-row token lookups often fall below the existing 64-block threshold. **Comment.** `NgramVolume::read_rows` can divide 8–63 physical blocks among the existing eight readers, approximately four blocks per worker. The direct-I/O test checks every returned byte and equal block counts. `INFERNIX_RTX_PLE_FANOUT=0` remains the default because timing was inconclusive and tails sometimes worsened. **Transférabilité.** Measure queue depth, wakeups and power sharing independently on Grace and Strix when actual storage reads are necessary.

### 5. Fuse GDN prefill convolution and preparation

**Pourquoi.** Under the 60 W limit Wave 3 reached 72.1 °C peak and 952 MHz median versus Opus at 78.9 °C and 930 MHz. Initial temperatures differed, 46 °C versus 62 °C. Removing a large intermediate is a testable energy hypothesis.

**Comment.** `Forward::gdn` in `execution/forward.cpp` calls `gated_delta_net_prefill_conv` at complete 16-position chunks of ≥512 tokens, single row, 16 Q/K and 32 V heads of width 128, outside verification and lossless. `convolve_group` in `src/ops/linear_attention/gated_delta_net/chunked/prepare.cu` feeds swizzled shared Q/K and contiguous V with the same four-tap FP32 FMA order, SiLU, BF16 rounding and original recurrence policy. History is copied only after every reader finishes. `INFERNIX_RTX_GDN_PREFILL=0` restores composition. At 1,536 tokens this avoids 12 MiB of Q/K intermediates and 24 MiB of logical reads plus writes per GDN layer. Actual DRAM savings, workspace peak and speed require measurement. Halo loads, a barrier and two additional registers are costs.

**Transférabilité.** Retest producer/consumer fusion on GB10 with FP32 accumulation and 48-SM wave sizing. Rebuild the tile in LDS for gfx1151. Preserve represented rounding, history and independent oracles.

### 6. Widen pinned PLE transactions

**Pourquoi.** Even on a hot long prefill, each row needs a control lookup and BF16 expansion. **Comment.** `cached_embed_fp8_kernel<true,true>` in `src/ops/ple/ple.cu` combines two volatile command loads into one 64-bit load and two 128-bit output stores into one 256-bit store. It keeps publication ordering, alignment checks, E4M3FN bytes, scale and rounding. `INFERNIX_RTX_PLE_VECTOR=0` selects the prior path. SASS confirmed the widths at the same 30 registers. The byte count remains the same. **Transférabilité.** Check native command coherence and wide stores on GB10. Use HIP and inspect AMD ISA on Strix before drawing a throughput conclusion.

## Offline evidence

| Check | Result and scope |
|---|---|
| `./build_fedora.sh --plan` and `./build_fedora.sh` | Passed with preloaded, digest-verified CUDA 13.3.1 images, nvcc 13.3.73 and GCC 13.3. Rootless Podman, no network, `--pull=never`, stock seccomp. The build reused the configured Ninja tree and relinked the products. |
| `./tests/run_offline.sh` | 32/32 host CTest cases passed, zero failed, disabled or skipped. GCC and Clang 24 syntax checks passed. Both image binaries matched inspected builds byte for byte, resolved libraries and passed `--help`. Only the host driver DSO was bound read-only for linking, with no NVIDIA device or CDI hook. |
| CUDA image contents | Each linked product has **74 SM120a cubins, zero PTX and zero other architectures**. The build now rejects any count other than 74. |
| Policy and cache semantics | 2,000 independent first-rejection enumerations, weak/strong lanes, recovery, NaNs, censored tails, all graph layouts, partial commits, arbitrary directory execution order, aborts, duplicates, first touches, concurrent reader sequencing and stock multi-buffer direct I/O. Standalone pair and directory tests also passed ASan and UBSan. |
| Static resource comparison | Both products have the same 11,535 symbol records. The Wave 3 server had 11,531. The same 152 names and stack/local byte counts remain nonzero. **Zero new stack/local symbols.** |
| Device qualification | The selector, swap, GDN and PLE oracles plus inherited packed, embedding, KV, QSA, MoE, vision and arena checks compiled. Device execution and graph capture were outside this run. They are separate from the 32 host cases. |

The old Clang fixture was unavailable. The [offline pins](../../tests/offline/images.sh) now select an available LLVM 24 fixture for syntax checks only. The checkout lacked the referenced GitHub GPU playbooks and the full toolkit CLI environment lacked NumPy. The checks used the in-tree `ckt` resource, SASS and paired-statistics modules directly under Python 3.11. Per-function inspection required nonempty instructions for every exact stored symbol.

| Linked SM120a function | Wave 3 or composed registers → candidate | Candidate stack / local bytes | SASS local loads / stores |
|---|---:|---:|---:|
| Selector lattice walk | 48 → 56 | 0 / 0 | 0 / 0 |
| Selector direct walk | 64 → 66 | 0 / 0 | 0 / 0 |
| Swap complete proposal pair | new → 22 | 0 / 0 | 0 / 0 |
| Convolved GDN prepare, BF16 and FP16 packets | 62 → 64 each | 0 / 0 | 0 / 0 |
| Pinned PLE, original and wide | 30 → 30 | 0 / 0 | 0 / 0 |

## SSD reader experiment

The `--reader-samples` mode of [the volume test](../../tests/models/qwen4_exp/test_ngram_volume_ssd_cache.cpp) compared the production single-issuer threshold with early fanout in the pinned container. The fixture used 32 MiB of synthetic 128-byte rows, Clock disabled, distinct shuffled 4 KiB blocks, four warmup pairs and 32 alternating measured pairs per size. Each pair checked both physical work and payload. The counter covers read dispatch, gather and scatter after host lookup. At 64 blocks both arms already use eight readers. The table gives microseconds, with lower times better. Δ is the change in median time. Wins count pairs with a faster candidate.

| Blocks | Median A / B | Δ | p90 A / B | Worst A / B | B wins |
|---:|---:|---:|---:|---:|---:|
| 8 | 3,001 / 1,630 | −45.69% | 5,190 / 5,282 | 5,886 / 8,120 | 18/32 |
| 16 | 4,493 / 3,124 | −30.47% | 5,337 / 6,072 | 8,227 / 8,030 | 18/32 |
| 24 | 4,994 / 3,976 | −20.38% | 5,544 / 5,944 | 10,633 / 8,442 | 19/32 |
| 32 | 5,236 / 3,991 | −23.79% | 6,504 / 6,515 | 8,492 / 12,193 | 20/32 |
| 48 | 4,904 / 4,959 | +1.12% | 6,748 / 5,958 | 9,094 / 7,709 | 18/32 |
| 63 | 5,543 / 5,553 | +0.18% | 6,442 / 7,936 | 7,720 / 13,436 | 18/32 |
| 64 | 5,254 / 5,390 | +2.60% | 6,547 / 7,604 | 9,178 / 12,101 | 16/32 |

The first fixture was highly compressible on the local compressed Btrfs filesystem. Its median changes in the same size order were +15.23%, −14.67%, +8.47%, +5.09%, −7.47%, −11.52% and −1.90%, with 4, 21, 10, 12, 19, 22 and 23 wins. The second fixture used mixed integer bytes, file-specific sync and cache advice to improve storage realism. Both series were inconclusive for all seven sizes under the toolkit's A/B criterion. Neither directly predicts model latency. The original threshold stays enabled.

## Live performance and safety gates

These historical observations come from the supplied 27 December Wave 3 leaderboard. The columns differ in initial thermal state and implementation. No Wave 4 rates were measured. Use the same work in [matched live comparisons](../../VERIFY_RTX.md#matched-performance-comparison).

| Metric | Astra W3 | Opus W3 | W4 objective |
|---|---:|---:|---|
| Cold prefill 4K / 25.6K / 51.2K, tok/s | 6,062.7 / 5,946.3 / 5,784.1 | 5,770.4 / 5,809.8 / 5,666.7 | ≥6,200 / 6,100 / 5,950 |
| Short C1 prose / code, tok/s | 116.30 / 222.70 | 126.87 / 240.04 | ≥140 / 260 |
| Short C1 acceptance | 49.6% | 60.9% | ≥61%, stretch 64% |
| Short C2 wall / server decode, tok/s | 168.74 / 466.69 | 183.43 / 426.33 | ≥220 wall, stretch 250+, report server separately |
| 100K prefill / generation, tok/s | 5,690.7 / 128.68 | 5,356.1 / 143.65 | ≥5,800 prefill, exact greedy needle |
| Two 75K prompts, aggregate prefill / wall generation, tok/s | 5,601.2 / 189.15 | 5,259.3 / 193.13 | ≥220 generation and both needles |
| Boot / two-image latency | 17 / 1.02 s | 15 / 0.96 s | Report both with matched starts |
| VRAM / container peak, MiB | 23,452 / 6,452 | 23,324 / 6,393 | ≤23,650 / 6,800 |

The Wave 3 100K needle failed on both arms at temperature 0.6 with a length stop. Both got 2/2 on paired needles. Repeat 100K at zero temperature and keep sampled results separate. Wave 3 parity, tool, vision and reasoning results do not qualify this build.

The new host Clock including metadata is 1,066 MiB, up from 799.5 MiB. Adjusting the historical peak for this, the shadow reduction and bitmap alone yields about **6,714 MiB**. Driver memory, pinned buffers, graph storage, concurrency and vision can move the peak. Measure actual peaks and check the cgroup for OOM events. The 768 MiB GPU payload and graph key count stay fixed.

**Open gates** include the device oracles, bit-exact `/v1/decide` at 1e-16 reporting precision, full-corpus PPL drift ≤+0.15% against approved production `9891ac7`, vision, tools, reasoning, both memory caps, cold and warm PLE reuse at 60–85% on short work, acceptance, throughput, joules per token and sustained clock under 60 W. Keep this image separate from production until the live checks pass. The immutable Wave 4 records and verbatim prior waves are under `docs/waves/`.
