# Astra Wave 7 final summary

**28 December 2026 · offline candidate built and verified on Fedora 44 x86-64.** The server and scorer passed package inspection. All **33 host tests passed, zero skipped**. This wave never accessed the RTX, launched a server, mounted production weights or ran inference. The 150 ms cold-read target, throughput, needles, probability parity, vision, energy and memory limits remain **unverified**. The build is ready for the owner's separately authorized device checks in `VERIFY_RTX.md`.

| Deliverable | Identity |
|---|---|
| Branch and product | `wave7-astra`, `3ecca4dc9a796e1b73ef1ea6fc38b9c407e089ce`, including `443e00f1` |
| Prior checkpoint | `13d4cefd`, packaged Wave 6 engine `a6ec0927` |
| Tag | `localhost/infernix-qwen4-astra:wave7` |
| Verified manifest | `localhost/infernix-qwen4-astra@sha256:16a3f80eac76bf4b547dc0712d7b770eaefd36110f9429e3969420d91d06bf6f` |
| Immutable local image ID | `1458545d7775a3cacc6acb8cc42234a9fa64491d7d26b1f3703f820b0653f3ab` |
| Installed products | `/usr/local/bin/infernix-serve` and `/usr/local/bin/infernix-perplexity` |
| Build and checks | `BUILD_JOBS=5 ./build_fedora.sh` and `BUILD_JOBS=5 ./tests/run_offline.sh`, pinned CUDA 13.3.1 images, NVCC 13.3.73, `120a-real` |
| Preserved profile | Qwen4 35B A3B NVFP4-FastQ-RHT16, 20,480,462,848-byte NVMe PLE, DFlash2, `INFERNIX_DRAFT_EXPERT_PRUNE=0`, 163,840 shared KV tokens, two lanes, 1,536-column chunks, NVFP4 KV, A4, vision |

The build and tests used rootless Podman with verified local manifests, no pull or network, stock seccomp, no CDI, no devices and no ports. CPU linking and help used the read-only driver library. Package hashes were checked against the inspected build outputs. Private run ledgers record identities, mounts, storage, ports and cleanup. The earlier untagged Wave 7 prototype was removed by its immutable ID. Shared, production and rollback images were preserved. No converter, artifact or HTTP schema changed. Production artifact identity must still be checked in the live window.

## What motivated the changes

The Wave 6 leaderboard compares different thermal and storage histories. The following are **prior live results** on the MS-S1 Max, 60 W RTX PRO 4000 Blackwell SFF, 24,467 MiB GDDR7 ECC. They are baselines for a matched rerun. Rates are tok/s unless indicated.

| Measure | Astra W5 control | Opus W6 | Astra W6 | W7 live objective |
|---|---:|---:|---:|---:|
| Boot in seconds | 17 | 16 | 20 | compare with 16 |
| Peak VRAM / container MiB | 23,452 / 6,260.9 | 23,452 / 6,654.7 | 23,450 / 6,009.1 | ≤23,550 / ≤6,650 |
| Peak °C / median MHz | 78.7 / 930 | 77.3 / 937 | 71.6 / 967 | retain 967 at 60 W |
| 4K / 25.6K prefill | 5,858.4 / 5,841.3 | 5,892.7 / 5,791.2 | 6,151.8 / 6,010.9 | >6,250 / 6,120 |
| 51.2K / 100K prefill | 5,764.9 / 5,435.5 | 5,813.5 / 5,515.2 | 5,851.8 / 5,717.5 | >5,950 / 5,850 |
| Short C1 prose / code | 129.0 / 242.5 | 124.0 / 243.5 | 111.8 / 217.7 | ≥145 / 270 |
| Short acceptance | 62.6% | 62.7% | 63.81% | preserve useful yield |
| C2 wall / server decode | 192.38 / 547.48 | 189.09 / 521.69 | 187.65 / 530.66 | ≥208 wall, stretch 222 / ≥555 |
| 100K C1 generation / needle | 144.77 / yes | 127.1 / no | 133.8 / no | ≥148 / yes |
| Two 75K prefill / generation / needles | 5,329.2 / 183.4 / 1 of 2 | 5,397.4 / 193.23 / 2 of 2 | 5,686.1 / 158.9 / 0 of 2 | measure / ≥208 / 2 of 2 |
| Decide error scale / vision seconds | 1e-16 / 1.00 | 1e-16 / 5.97 | 1e-16 / 4.14 | exact at 1e-16 / ≤1.1 |

The read-only inspection of Opus W6 (`135237d4`) found the W5 draft guard, adopted prefill/anchor work, an 832 MiB host tier and added telemetry. Its warm 51.2K and 100K advantage over the W5 control and its paired recall warrant a controlled comparison. The source and single runs do not establish the cause of the 16 s start or 2/2 recall.

**Why warmed requests 11 and 12 improved.** Both arms emitted 384 tokens each. Request 11 rose from 121.04 to 131.27 tok/s with 149/329 versus 164/331 drafts accepted. All 3,318 ahead blocks were used on W6, with a 0.032 ms join. Request 12 rose from 274.49 to 278.69 with 307/399 versus 307/410 accepted and ten chained rounds on both. Total W6 read time was actually higher on each, 196.39 versus 172.54 ms and 100.81 versus 90.65 ms. Prose yield, hidden I/O and higher run-wide clocks are plausible contributors. Code got the same accepted count. These data cannot isolate a single cause.

## Changes and transfer

Paths below use `src/models/qwen4_exp/` as the model root. `ARCHITECTURE.md` details the data dependencies, switches, counters and failure paths. Each row gives the reason, implementation and portability boundary.

| Change | Pourquoi | Comment | Transférabilité |
|---|---|---|---|
| Adaptive positional reads | W6 requests 9, 10 and 18 took 1,880.18, 669.69 and 1,175.28 ms. The reported roughly 11× gap places cold bursts near 165–246 µs per block. | `program/ngram_volume.{h,cpp}` pools all distinct missing 4 KiB blocks by selected window. `ReaderPool` shares up to 16 threads across retained anchors and demand. `PleIssuePolicy` switches on a slow probe or two qualifying stalls, rechecking after eight useful pool batches. `INFERNIX_RTX_PLE_PREAD_THREADS` unset selects auto, 0 AIO, 8–16 forced workers. Join before Clock publication. | Reuse scatter ownership and measured pressure on SSD-backed Grace or Strix. Skip it on resident UMA tables. |
| Exact next-prompt warming | W5 control requests 9 and 11 had 7,767/8,191 and 8,302/8,854 first rows per SSD read, 94.8% and 93.8%. W6 census was off. More replacement protection cannot supply unseen rows. | One PLE layer and hashed bigrams/trigrams rule out a contiguous hot unigram slice. `program/ple_lookahead.h::warm_ple_window` overlaps known rows of the next call with current layers after gate release. Clock only, 1,024 rows per batch, ≤1,536 columns, 128 KiB scratch, GPU filled transactionally on demand. No speculative boot traffic. `INFERNIX_RTX_PLE_LOOKAHEAD=0` disables. | GB10 W8 demonstrated useful independent overlap. On UMA overlap hashing and measure contention before copying payloads. |
| Weak draft control | W6 weak repeats explained 15/16 chained rounds on 9, 26/26 on 11 and 23/24 at 100K. | `program/pair_width.h` and `dflash2_program.cpp` restore the W5 guard. Rejection resets reuse. Only C2 can repeat two equal fully accepted fresh depths once. Independent greedy confidence and separate C1/C2 prices remain. Strong wide successes may still pipeline. Reproducible and replay paths bypass timing decisions. | Refit the price on each UMA platform. Strix W8's confidence-gated extra rows support measuring useful yield alongside round time. |
| Immutable DFlash2 laws | A guarded lane reversal exchanged the entire selector output on the GPU. | `SpecLayout`, `speculative_pack_verify_kernel` and `speculative_sampling_group_finalize_kernel` share one replay-time order word in existing padding. Both sparse rules address the original candidate and probability planes by actual pitch. RNG and commit keep target order. SM120a sparse launch bounds preserve register capacity. | Pass the same permutation to each consumer on both targets. Recheck native wave width and register allocation. |
| GDN convolution and gates | W6 still wrote and reread FP32 gate and beta planes. Partial tiles fell back to separate convolution. | `execution/forward.cpp::Forward::gdn` and GDN `chunked/prepare.cu` compute standard gates from BF16 controls inside live warp lanes, mask partial tiles and preserve history publication. Single sequence ≥512, 16/32 heads, D128. `INFERNIX_RTX_GDN_PREFILL=0` disables. Lossless and direct-A bypass. | Retain GB10's FP32 preference and retune CTA size. Check Strix wave reductions and semantic casts. |
| Draft tap and inverse RMS | A post-MoE tap forced another four-stream residual read. | `Forward::run_range` and `moe_layer.cu::combine_inject_vec8_kernel` share BF16 injection between the pitched suffix mean and all-column FP32 inverse RMS. Eligible 4×2,048 BF16 calls, ≥256 columns, compatible next mixer in range. `INFERNIX_RTX_TAP_RMS=0` disables. No lossless, FP8 or masked verification use. | Keep the represented residual boundary and validate both reductions on SM121a or gfx1151. |
| Vision lease ceiling | The previous bound allowed 23,650 MiB. | `program/vision_window.h::ssd_vision_budget` now uses 23,550 MiB, the free-memory floor and 2 MiB round-down. Large windows can be refused sooner. | Keep admission arithmetic on UMA with a platform-specific reclaimable memory budget. |

The W6 volume was already opened with `O_DIRECT` and used Linux AIO. The observed gap does not prove a buffered page-cache miss or a particular device queue depth. This package makes no `io_uring` requirement for PLE. First-use rows and 4 KiB block reads have different units. Next-prompt warming does not predict previously unseen generated prose, and an in-flight batch may extend a call beyond the soft budget. The pool adds worker stacks and scheduling work. No new GPU cache was allocated.

## SSD reader experiment

The host fixture `infernix_qwen4_exp_ngram_volume_ssd_cache_test --anchor-samples` uses a generated 32 MiB payload, 128-byte rows and a 32 MiB Clock per reader. It synchronizes and advises away the fixture file's buffered pages. The deterministic generator (400061) selects new row IDs and distinct 4 KiB blocks within each burst. Each measurement includes the wakeup, anchor and selected reads, gather, join and Clock admission. Every sample checks bytes, block counts and retained-anchor counts separately. No selector delay or model compute was inserted.

For each design we ran the saved W6 reader and that candidate in ABBA process order. Each process alternated serial and split calls, discarding four warmups per size. The comparison uses `split_ns` only, 48 observations per size per process, 96 per arm. In-tree `ckt.kernel_math.calculate_ab_stats` supplied medians, p90, maxima, paired wins and classification. This is Clock-cold synthetic work on a shared host. There is no controlled hardware-cold arm, physical queue-depth trace or replication of the post-build 20.48 GB stall. Do not compare absolute times across separate ABBA blocks.

### Automatic issue after two slow bursts

Each cell gives W6 → candidate in µs. A win is a shorter candidate time for the same sample index.

| Anchor / selected pages | Median | p90 | Maximum | Wins / 96 | Median change |
|---|---:|---:|---:|---:|---:|
| 4 / 8 | 171.75 → 152.38 | 1,152 → 945 | 3,950 → 4,567 | 55 | −11.28% |
| 8 / 16 | 216.19 → 205.43 | 1,072 → 999 | 2,907 → 5,586 | 57 | −4.98% |
| 16 / 32 | 336.68 → 324.87 | 1,188 → 1,135 | 3,792 → 2,931 | 58 | −3.51% |
| 16 / 64 | 720.99 → 452.78 | 2,530 → 2,359 | 3,403 → 8,250 | 55 | −37.20% |
| 32 / 96 | 723.40 → 610.95 | 2,060 → 2,786 | 4,183 → 34,385 | 56 | −15.55% |
| 32 / 192 | 1,279.17 → 1,007.57 | 3,510 → 4,152 | 5,281 → 8,621 | 54 | −21.23% |

All six median comparisons were classified `WITHIN_NOISE`. Two p90s and five maxima got worse, including the 34.385 ms outlier. The data support **no speed claim** and cannot establish the ≤150 ms cold or ≤70 ms warm request targets. The final policy keeps AIO caller participation and requires repeated steady-state evidence before switching. The fixture lacks startup probing and does not identify which medium dominated any particular burst.

### Rejected reader variants

Each variant has its own W6 baseline. Times are median / p90 / maximum in µs. Counts are paired candidate wins out of 96.

| Pages | W6 → forced pool | Wins | W6 → one-stall automatic, no AIO caller | Wins |
|---|---:|---:|---:|---:|
| 4 / 8 | 123 / 145 / 169 → 135 / 154 / 189 | 34 | 133 / 171 / 4,320 → 142 / 192 / 1,889 | 35 |
| 8 / 16 | 170 / 194 / 239 → 202 / 225 / 257 | 14 | 185 / 224 / 10,414 → 198 / 387 / 6,221 | 39 |
| 16 / 32 | 278 / 307 / 397 → 317 / 334 / 371 | 5 | 291 / 343 / 13,856 → 306 / 608 / 2,905 | 43 |
| 16 / 64 | 375 / 415 / 453 → 469 / 497 / 550 | 0 | 365 / 417 / 16,200 → 404 / 903 / 10,680 | 26 |
| 32 / 96 | 510 / 568 / 685 → 689 / 720 / 751 | 0 | 489 / 554 / 7,484 → 539 / 982 / 3,859 | 20 |
| 32 / 192 | 761 / 868 / 905 → 1,134 / 1,176 / 1,209 | 0 | 702 / 782 / 15,650 → 758 / 1,240 / 4,192 | 26 |

Forced pread cost 9.72–49.12% at the median. The toolkit classified the first two as within noise, the third as marginal or noisy and the largest three as regressions. All p90s rose, and only the 16/32 maximum fell. The first automatic policy had six slower medians (+4.84–10.50%) and p90s with six lower maxima. All its median comparisons were within noise. These results ruled out an unconditional default and discouraged switching on one delayed steady-state batch. Forced settings remain available for controlled live comparisons.

## Verification and costs

* **Host and package.** The final suite passed 33/33 in 4.28 s of CTest wall time. It verified the production argument vector, Linux AIO, SSD caches, hashing, both lane policies, vision budgeting and file reads, API schemas and related runtime contracts. A test-only rendezvous proved 8 and 16 concurrent entries immediately before real `pread`, including concurrent anchor and selected groups. This checks software concurrency only. The reader oracle checked 257 distinct pages, duplicates, partial failures, recovery, expiry and pending GPU writers. An early EOF test failed because the first arm left its synthetic file truncated. Restoring its size before reopening fixed the fixture. The reader, directory and price tests also passed ASan and UBSan during development. The final suite includes the 260-round last-rank rejection case.
* **Native coverage.** Each linked product contains 74 `sm_120a` cubins, zero PTX and zero other architectures. The runner compared installed and inspected files byte-for-byte by hash and checked dynamic libraries and help. No server was started.
* **Stack and local memory.** The in-tree toolkit and the original `tools/cuda_stack/check_cuda_stack.py` allowance were applied to both linked resource reports. Each has 11,544 symbols versus 11,543 in W6, nine added and eight removed. Both generations have 148 nonzero STACK records, zero LOCAL and **40 over allowance**. The unchanged standalone allowance still fails. The wave's ≤43 ratchet and zero new or increased stack/local allocations pass. No allowance was widened.
* **Per-function code.** Exact-symbol `cuobjdump -sass -fun` and toolkit parsing produced 11 nonempty selected functions per product. All 22 have zero STACK, LOCAL, LDL and STL. Convolution prepare uses 64 registers and 16,896 shared bytes for both packet policies. The new joint MoE kernels use 56 and 1,104. Verification packing remains at 18 and 1,024.
* **Register repair.** The first package raised sparse finalization from 64 to 72 registers. At 256 threads the toolkit's SM120a model dropped from four to three blocks per SM. A targeted launch bound restored four, with 62 registers for tokenwise and 64 for block acceptance. Dense variants retained 80. Against that first package, static tokenwise SASS grew from 4,000 to 4,048 instructions for BF16 and 3,984 to 4,032 for FP32. Block counts stayed at 4,264 and 4,248 instructions. Both dense variants grew by eight instructions. Static size and modeled residency do not measure executed instructions, latency or power.
* **Open gates.** CUDA oracles were compiled separately, never counted in the 33 host passes. The packed replay, sparse-law, GDN and MoE oracles still need device execution. Exact `/v1/decide`, reproducibility, lossless state, full-corpus PPL versus `9891ac7`, vision, 100K and paired recall, actual memory peaks and all rates require an authorized live window. The inherited wide BF16 atomic route can change reduction order. Keep the ordered-MoE diagnostic separate. No live result or deployment is claimed.

The current guides and immutable `docs/waves/WAVE_7_FINAL_SUMMARY.md` and `docs/waves/WAVE_7_ARCHITECTURE.md` describe this same product. Earlier wave records remain intact.
