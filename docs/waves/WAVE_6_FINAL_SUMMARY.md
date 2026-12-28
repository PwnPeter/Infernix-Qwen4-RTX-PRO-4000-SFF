# Astra Wave 6 release record

**28 December 2026 · offline candidate for the MS-S1 Max, RTX PRO 4000 Blackwell SFF, 60 W.** The package passed 33/33 offline tests with zero skips. Each product contains 74 native SM120a cubins, zero PTX and zero other architectures. The full linked comparison found zero new or increased stack or local allocations. The production-size CPU directory retained every protected synthetic row through 796,816 scan accesses. Live speed, cache hit rates, quality and server memory remain unverified. No engine served requests, no GPU was accessed and no production artifact was loaded.

| Package | Identity |
|---|---|
| Branch and baseline | `wave6-astra` from Astra Wave 5 `3834604a` |
| Compiled product revision | `a6ec09270de6a715e69ce1c8b9ba4956f2d61ae6` |
| Tag | `localhost/infernix-qwen4-astra:wave6` |
| Verified manifest | `localhost/infernix-qwen4-astra@sha256:eef9add552e1ade95e58f6e3fb876d8555d3716f71f737b0febdd0a4c97f1a06` |
| Local image ID | `d92a69a6f0750edb35d3be42cb6c946074d0592951096f27d096e2dd6ad36b5f` |
| Installed binaries | `/usr/local/bin/infernix-serve` and `/usr/local/bin/infernix-perplexity` |

`ARCHITECTURE.md` describes the implementation and counters. `VERIFY_RTX.md` specifies the live gates. `docs/waves/WAVE_6_FINAL_SUMMARY.md` and `docs/waves/WAVE_6_ARCHITECTURE.md` preserve this release. Historical numbers below come from the owner's `WAVE_5_LEADERBOARD.md` and Wave 6 brief. The hardware playbooks and read-only Opus comparison informed the design.

## Changes and rationale

The production profile retains NVFP4-FastQ-RHT16, the 20.48 GB SSD PLE table, DFlash2, `INFERNIX_DRAFT_EXPERT_PRUNE=0`, resident W4A4 experts, 1,536-token prefill, a shared 163,840-token NVFP4 KV pool, two lanes, 4,096 MiB host prefix budget, vision, tools and reasoning. There are no artifact, recipe or protocol changes. The RTX controls below require `INFERNIX_SSD_ONLY_WEIGHTS=1`. Switches use the `INFERNIX_RTX_` prefix unless given in full. Model files are under `src/models/qwen4_exp/`.

| Change | Pourquoi | Comment and isolation | Transférabilité |
|---|---|---|---|
| GPU PLE admission | Prose GPU hits were about 8% after the 51.2K scan. A single recency marker cannot protect two useful ways. | `program/ple_directory.h`, `PleDirectory::prepare` protects decode and second references independently. Scans bypass fully protected sets. Exact current-batch source checks coalesce bypasses. Abort invalidates writers. `PLE_GPU_PROTECT=0` selects ordinary replacement. | Reuse scan isolation on GB10 or Strix for bounded, nonresident tables. Prefer direct UMA access where possible. |
| Exact compact directories | Host capacity fell from 1,024 to 640 MiB. Request 13 lost 2,095 reported host hits. | `PleDirectory` stores a 15-bit hash suffix when the bucket bound proves uniqueness. `program/ngram_volume.h::tag_flags` combines row low bits and two product bits in Clock flags. `src/core/ssd_weights.h` sets `INFERNIX_SSD_PLE_CACHE_MIB=832`. `PLE_CENSUS=1` restores the optional lifetime bitmap. | Both UMA targets can use exact bucket bounds without accepting probabilistic hits. |
| Sparse Clock | Astra peaked at 6,558.4 MiB. Prefaulting a larger payload pays for all four ways immediately. | `src/core/host_memory.cpp` and `NgramVolume::cache_row` populate small pages on demand in way-major order. Full capacity is charged. `PLE_SPARSE_CLOCK=0` prefaults, `PLE_HOST_PROTECT=0` removes demand protection. | Retest page sizes on Grace and Strix. Keep direct mapped layouts dense. |
| Cross-round reads | Wave 5 lowered cold request 9/11 times from 345/307 to 204/174 ms. First touches still wait for storage. | `program_impl.h::commit_verified` and `dflash2_program.cpp::post_next_anchors` use only actual survivors. `NgramVolume::start_anchors` rechecks the sorted cold block set, drains mismatches and publishes only on demand. `PLE_AHEAD=0` retains Wave 5 split timing. | Use committed hints on either UMA system only for a storage-backed path. |
| Retained AIO pages | Copying complete 4 KiB blocks twice consumes CPU bandwidth for 128-byte rows. | `src/core/read_only_file_posix.cpp::read_direct_blocks` retains input-indexed destinations for bounded no-callback batches. Streaming still recycles slots. `PLE_OVERLAP=0` selects serial priming. | Transfer the ownership rule to Grace or Strix. Measure queue and memory contention independently. |
| Weak-lane timing | C2 wall declined from 195.3 in cold Wave 4 to 184.2 in Wave 5 even as C1 set records. | `program/pair_width.h::PleDraftPrice::cold_repeat` reuses one finite short cut after two fresh equal cuts reached their last comparison. Requires weak, expensive traffic and both lanes able to pipeline. No self-training or budget change. Disable with `COLD_REPEAT=0`. | Refit synchronization and bandwidth costs on GB10 and gfx1151. |
| GDN and shared-down tails | Wave 5 still materialized eligible 52…255-column inputs. | `src/ops/linear/nvfp4/nvfp4_dispatch.cpp` and `launch_nvfp4_pair_panel` select the existing panel at the 128/129 split and preserve two terms and BF16 casts. `PACK_TAIL=0` restores ≥256, `GDN_PACK` and `SHARED_PACK` isolate the producers. | Keep GB10 FP32 accumulation and measured tile geometry. Revalidate native gfx1151 packing. |
| Shared SwiGLU | The previous producer staged a BF16 product and synchronized at every row. | `nvfp4_a4_quantize.cuh::nvfp4_swiglu_pair_quantize_kernel` forms BF16 pairs in registers before exchanging K16 halves. Two independent warp rows per block cover all padded rows. Use the Wave 5 binary for the earlier schedule. | Retune warp occupancy on SM121a and subgroup exchange and VGPR pressure on Strix. |
| Verification MoE plan | Short DFlash2 targets paid for a separate job walk. | `src/ops/offloaded_sparse_moe/cuda/moe_layer.cu::resident_route_plan_kernel` combines routing, counts, ascending expert scan, jobs and inverse entries for 2…16 columns. Require all ranks resident and unmasked, no staging, skips or pruning. Disable with `VERIFY_PLAN=0`. | Reuse a single resident pass on GB10. Recheck subgroup scans on gfx1151. |
| Prefill scatter and quantization | Large dispatches passed an inverse map through GDDR7 before packing. | `wide_expert.cu::scatter_quantize` assigns each rank once, stores its logical entry and packs equal gate/up scales directly. Unequal scales keep their BF16 input. `SCATTER_PACK=0` separates the operations. `FUSE_ROUTE` gates both plans. | On either UMA device measure atomics, native low-bit arithmetic and shared DRAM savings. |
| DFlash2 preparation | The same rotations were calculated across successive draft layers. | `execution/dflash2.cpp::propose`, `embed_gather_masked_kernel` and `rmsnorm_rope_cached_kernel` gather aligned BF16 H=2,048 rows, clamp positions and reuse FP32 rotations across 16 Q and two K heads. Preserve range reduction, RMS and cast. `DFLASH_EMBED=0` composes the prior calls. | Compare table bandwidth with trigonometric cost on GB10 and Strix. Check each range reducer. |
| Long-context diagnostic | The 2×75K result varied from 2/2 to 0/2 even within Wave 4. | `execution/forward.cpp::Forward::moe` offers `ORDERED_MOE=1` to replace the inherited relaxed BF16 atomic combine at eligible T≥256 with per-rank BF16 outputs and ordered FP32 combine. Default off. Rounding and traffic both change. | Isolate accumulation order before attributing a recall difference to scheduling on either architecture. |

Timing-dependent widths exclude reproducible requests, replay, tree mode, frozen costs, constraints and unsupported calls. Every offered prefix is still verified. Fast sampling can follow a different trajectory. Cross-round hints never select tokens or install a speculative row. Existing semantic rounding boundaries remain the intended contract. Device validation is outstanding.

## What the scan actually established

The live Wave 4 control reported GPU 10.17%, host 34.07% (3,191) on request 13. Wave 5 reported GPU 8.19%, host 14.33% (1,096), SSD 77.48% (5,926 rows), 136.5 ms and 94.5 prose tok/s. The Wave 4 serial primer can turn a miss into a second host lookup. Wave 5's split read counts each staged row once. The request counts, starting temperatures and timing differ. The aggregate drop alone cannot distinguish eviction from new hashed n-grams or establish the causal contribution of capacity.

The CPU fixture exercised the production directory on the same row streams with protection off and on. Off is a within-build control. A saturated 4,096-slot conflict case retained 0/4,096 versus 4,096/4,096. At 6,291,456 slots the test primed 8,192 decode rows and 8,192 second-reference rows, then scanned 796,816 accesses.

| Full-size scan | Replacements off / on | Decode retained off / on | Second-reference retained off / on |
|---|---:|---:|---:|
| Cold contiguous | 0 / 0 | 8,192 / 8,192 | 8,192 / 8,192 |
| Cold strided | 7,193 / 7,184 | 7,988 / 8,192 | 7,991 / 8,192 |
| Warm contiguous | 0 / 0 | 8,192 / 8,192 | 8,192 / 8,192 |
| Warm strided | 0 / 0 | 8,192 / 8,192 | 8,192 / 8,192 |

Cold scans had zero hits. Both warm streams had 796,418 hits, close to the observed 99.95%. Neither warm control lost rows. A 50–70% prose hit rate requires substantial actual reuse. Record `scan_replaced`, `scan_bypass`, `decode_first` with census on, and matched warmed repeats with and without a sweep. Bypass can lower subsequent scan hit rates. Demand conflicts remain possible.

## Memory evidence

Opus Wave 5 had the same 640 MiB host payload and comparable GPU directory, with census off. Census alone cannot explain its 6,242.8 MiB peak, 315.6 MiB below Astra. Wave 6 adds 1,572,864 host slots. Its dense-capacity estimate holds other Wave 5 charges fixed, starting at 6,558.4 MiB, adding 853.125 − 666.25 MiB, subtracting 19.07 MiB of census and 12 MiB of GPU directory, and adding 132 KiB of anchor storage. **About 6,714.3 MiB** would leave about 453.7 MiB under 7,168. This is a scenario, with only about 36 MiB to the requested 6,750 target. It omits changes in page residency, graph and driver allocations, small control structures and simultaneous peaks. The draft rotation workspace adds 512 bytes per proposal column plus alignment allowance. The production card and container peaks must be measured.

Six fresh rootless containers ran `--cache-footprint` in forward then reverse order. Each checked five rows twice and all 262,144 sequential synthetic rows of 128 bytes. These are isolated process and cgroup high-water marks.

| Payload and backing | Earlier full-width tags, RSS KiB | Final compact tags, RSS KiB | Final cgroup peak bytes |
|---|---:|---:|---:|
| 640 MiB dense | 687,668 / 688,032 | 677,592 / 677,752 | 729,563,136 / 728,539,136 |
| 832 MiB dense | 892,716 / 892,760 | 879,188 / 879,364 | 935,419,904 / 934,801,408 |
| 832 MiB sparse | 253,104 / 252,908 | 238,052 / 236,804 | 280,928,256 / 280,289,280 |

Dense 832 costs more than dense 640 in both orders. Sparse 832 touches fewer pages on this partially populated fixture. Savings can disappear near saturation and first faults can cost latency. A separate 8 MiB four-way test loads 131,072 demand and 131,072 scan rows, checks demand survival in both layouts and verifies subsequent demand replacement.

## SSD reader experiment

The narrow A/B compares an intermediate Wave 6 split reader copying each completed page with the final retained destinations. Both used the same compact tags, 32 MiB sparse Clock, synthetic 32 MiB volume and Linux direct I/O under stock seccomp. Four fresh processes ran ABBA. `--anchor-samples` alternates serial and split internally. Compare only `split_ns` across builds, seed 400061, four warmups and 48 measured pairs per process per depth. Pair identical offsets within AB and BA, giving 96 pairs per row. Every burst checks block count and bytes. Time includes issue, selection worker, scatter, Clock and join. There is no GPU compute window.

| Early + late blocks | Copy median / p90 / max µs | Retain median / p90 / max µs | Retain wins | Median change |
|---|---:|---:|---:|---:|
| 4 + 8 | 111.42 / 146.33 / 6,232.01 | 110.06 / 129.70 / 2,954.96 | 53/96 | −1.223% |
| 8 + 16 | 147.17 / 236.68 / 6,439.31 | 142.88 / 163.01 / 188.90 | 60/96 | −2.910% |
| 16 + 32 | 235.37 / 333.53 / 6,756.28 | 231.98 / 252.58 / 276.78 | 57/96 | −1.443% |
| 16 + 64 | 321.56 / 385.97 / 8,700.87 | 315.27 / 346.86 / 387.87 | 55/96 | −1.957% |
| 32 + 96 | 424.42 / 511.09 / 6,984.28 | 414.21 / 454.82 / 523.41 | 56/96 | −2.407% |
| 32 + 192 | 595.71 / 759.97 / 7,665.97 | 596.23 / 643.04 / 759.45 | 49/96 | +0.088% |

The offline Python 3.11 environment lacked NumPy for the toolkit CLI, so the checks used the in-tree modules directly. The toolkit’s `calculate_ab_stats` classified all six differences as `WITHIN_NOISE`. Five medians fell and the deepest rose. No latency gain is established. Retained pages avoid an extra copy and bound ownership. A displaced hint may waste I/O. Count aggregate issued minus used hints in addition to consumed reads. Worker time overlaps the selected gather, and the final wait is already included in `read_ms`. The ≤100 ms cold target remains open.

## Offline verification and spill audit

* Fedora x86-64, rootless Podman, verified local manifest pins, `--pull=never`, no network or device passthrough, stock seccomp. `BUILD_JOBS=5 ./build_fedora.sh` and `BUILD_JOBS=5 ./tests/run_offline.sh` used CUDA 13.3.73. The unavailable prior compiler-only fixture was replaced with a verified local Clang 24 manifest. The host driver library was bound read-only for dynamic linking. Both installed executable hashes, dependencies and help passed. No listener or published port. Private records cover image IDs, mounts, space and removal.
* All 33 host cases passed with zero failures, skips or disabled cases. The suite includes native multi-buffer Linux AIO, retained offsets, the additional direct queue test, failed reads, hint mismatch, both cache tiers, width decisions, profile and artifact tests. Separate ASan and UBSan runs passed for the directory, price policy and SSD volume with default and opt-in small-burst fanout.
* Both final linked products have 11,543 resource records against 11,538 each in Wave 5. There are seven added and two dropped names. Both generations have 148 nonzero STACK records, zero LOCAL records and **40 over the existing allowance** per product. The absolute ratchet still fails. The delta is zero new, increased or removed stack allocations. Opus Wave 5 reported the 43 count in the brief. The Astra baseline has 40. The allowance was left intact.
* The 40 cover two lossless, one MXFP4, two alternate sigmoid routers, one segmented Q8 K/V, nine VQ, three BF16 KV, three INT8 KV, one I8 prompt attention, five Q5, one BF16 P12, one FP8, five GGML/A8 and six Inkling specializations. The segmented 1,024+1,024 K/V shape differs from the draft's 256+256. None was established as a hot kernel of this exact profile. Dynamic coverage requires the live trace.
* The in-tree toolkit Python APIs parsed per-symbol resource reports and 11 exact, nonempty SASS functions per product. All 22 had zero stack, local, LDL and STL. The SwiGLU schedule moved from 42 to 43 registers, 2,056 to zero shared bytes, 824 to 1,016 static instructions, eight to four LDG and four/five to zero/zero LDS/STS. A rejected one-warp CTA modeled at 50% occupancy. Two rows in a 64-thread CTA restore the 87.5% modeled ceiling. Route plans use 36 registers, masked gather 16, cached rotation 23, GDN 56, and token quantizers 73–75 with a 50% modeled ceiling. Static instruction counts cannot predict dynamic time. Of the other 120 common-symbol resource changes, 110 reduced reported shared storage by 1,024 bytes and ten GGML symbols increased by 384–1,008 bytes. Registers and STACK/LOCAL for these 120 match the baseline.
* The CUDA tests compiled only. They cover FP64 routing and exact scatter codes, decoded-weight and composed NVFP4 pair oracles, and exact masked embeddings and positions with FP64 Q/K rotation limits of 6.9e−3 per pair and 1.85e−3 relative L2. Shortening the tail cases required correcting an out-of-range oracle sample index. Packed graph replays change anchors and frontiers for all 42 layouts, including paired 75K positions. The offline count excludes all device and checkpoint checks.

## Required live decision

Use matched ABBA and reversed order at ≤54.0 °C start, 60 W, identical artifacts, actual token work, lane ordering, seed, sampler, prefix and page-cache conditions. Report paired medians, range, wins, worst losses and failures. Separate capture, warm and cold phases. C2 wall divides total completed output tokens by common start to last finish. Track server decode separately. Wave 5 Astra started at 45.9 °C and reached 71.3 °C / 960 MHz. Opus reached 79.3 °C / 918.5 MHz and 186.51 C2 wall. The warm Wave 4 control reached 80.1 °C and 187.1 wall. These historical runs do not establish matched gains.

| Metric | Astra Wave 5 history | Wave 6 gate, all open |
|---|---|---|
| Prefill 4K / 25.6K / 51.2K, tok/s | 6,131.6 / 6,016.9 / 5,857.8 | ≥6,250 / 6,120 / 5,950, stretch 6,150 / 6,000 at longer lengths |
| C1 prose / code, tok/s | 134.37 / 257.74, peak code 283.67, 63.61% acceptance | ≥145 / 268, report accepted and offered counts |
| Short C2 wall / server, tok/s | 184.2 / 530.6 | ≥208 wall, aim for 220+ |
| 100K prefill / generation | 5,750.3 / 135.98, True | ≥5,850 prefill and True |
| 2×75K prefill / generation | 5,697.2 / 194.05, 1/2 | ≥5,800 / 210 and 2/2 |
| Prose GPU hits and cold time | ~8%, 204 / 174 ms | 50–70%, ≤100 ms each |
| Peak VRAM / cgroup, MiB | 23,452 / 6,558.4 | ≤23,550 / 6,750 under 7,168 |
| SM clock and power | 960 MHz median | ≥1,000 MHz, measure energy per token |
| Decision and behavior | 1e-16, tools, reasoning and vision passed | Bit-identical choices and probabilities, report at 1e-16, all behavior gates and full scorer comparison |

The packed width controls verification work. Review found no direct cross-lane publication or completion-budget fault. The older cold arm reached 2/2 at 204.16 tok/s, the same revision's warm control reached 0/2, and both Wave 5 arms reached 1/2. The supplied records lack per-token divergences and stop reasons. Test greedy solo, paired and reversed lanes, compare with rectangular verification, then isolate the ordered reduction diagnostic. A numerical or scheduling cause remains unproven. Deployment is pending all live gates.
