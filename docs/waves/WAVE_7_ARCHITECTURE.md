# Astra Wave 7 architecture

**28 December 2026 · product `3ecca4dc` · MS-S1 Max, RTX PRO 4000 Blackwell SFF.** This is an offline design and verification record. All Wave 7 throughput, temperature, numerical and recall gates on the card are open. `FINAL_SUMMARY.md` records the trials and `VERIFY_RTX.md` defines the separate live procedure.

The fixed route uses SM120a, 24,467 MiB GDDR7 ECC at 60 W, the existing Qwen4 35B A3B NVFP4-FastQ-RHT16 artifact, its 20,480,462,848-byte NVMe volume and DFlash2. Two lanes share a 163,840-token NVFP4 KV pool. The launch uses 1,536-column prefill, resident routed experts, A4 enabled, zero draft pruning, vision enabled and stock rootless Podman seccomp. Nothing changes the weight formats, API schemas or reported token counts.

## What the preceding run establishes

The Wave 6 leaderboard and the corresponding aggregate lane logs have different controls. The following distinctions drive the design.

* **First use.** In the Wave 5 control, requests 9 and 11 had 7,767 and 8,302 first-use rows against 8,191 and 8,854 SSD block reads (94.8% and 93.8% as reported). Row IDs and physical reads count different units. Multiple rows may share a block. This is strong evidence for compulsory demand, without an exact classification of each physical miss. Astra Wave 6 had the census off and recorded zero scan replacements on the relevant prefill. Replacing more cache ways cannot supply a never-seen row.
* **Timing.** Astra Wave 6 request 9 incurred 1,880.18 ms for 7,639 reads. There were 7,119 reads behind the gate, 204 waits averaging 8,724 µs and 37.866 ms of anchor join. Request 10 took 669.69 ms for 6,086 reads. The two 75K lanes reported 1,089.30 and 1,175.28 ms for 6,772 and 7,133 reads. The reported roughly 11× gap compares 165–246 µs per read with a warm 19–21 µs band. These are elapsed batch costs divided by block counts. A slow block can hold up the whole gate.
* **Attribution.** The post-build slowdown was real. `src/core/read_only_file_posix.cpp` opens `O_DIRECT` and disallows buffered fallback in SSD-only mode. Wave 6 already used native Linux AIO with batches of up to 64 and parallel rings for large requests. When context creation is unavailable the core can fall back to serial direct reads. The logs do not measure block-device queue depth, service time, filesystem metadata pressure or device cache residency. They cannot isolate Linux page-cache eviction or establish that the descriptor ran at QD1.
* **Warm execution.** At equal 384-token completion budgets, Astra Wave 6 versus the Wave 5 control ran request 11 at 131.27 versus 121.04 tok/s, with 164/331 versus 149/329 accepted drafts. Request 12 reached 278.69 versus 274.49 with 307/410 versus 307/399. Wave 6 read times were higher on both (196.39 versus 172.54 ms and 100.81 versus 90.65 ms). On 11 the 3,318 ahead reads were used, join was 0.032 ms and 216 gate waits averaged 647 µs. Better prose yield, overlap and the run-wide 967 versus 930 MHz median help explain the outcome. Code had equal accepted counts and ten pipelined rounds in each arm. These observations cannot assign a causal speedup to a specific kernel.
* **Independent control.** The read-only Opus Wave 6 tree at product `135237d4` retains the Wave 5 acceptance guard, adopted its packing and overlap work, uses an 832 MiB host tier and adds occupancy telemetry. Its live 16 s boot, 5,813.5 and 5,515.2 tok/s warm 51.2K and 100K prefill, and 193.23 tok/s with 2/2 paired needles are useful comparisons. Its 100K single needle failed and vision took 5.97 s. Neither inspection nor one run establishes a new boot algorithm or a general recall fix.

## 1. Issue direct reads under pressure

**Pourquoi** — At 60 W, a blocked PLE gate leaves the GPU waiting even when all weights and the KV pool fit. Independent positional reads can overlap slow completions without `io_uring`. On this host the existing AIO path won all six median comparisons against unconditional parallel `pread` on synthetic blocks. The two mechanisms therefore remain available, with a measured-pressure switch.

**Comment** — `NgramVolume` in `src/models/qwen4_exp/program/ngram_volume.{h,cpp}` owns the volume, Clock, rings, `ReaderPool` and `PleIssuePolicy`. `src/core/ssd_weights.h` parses the integer control. The engine reports available workers in `src/runtime/engine/qwen4_exp_instance.cpp`. The sequence is as follows.

1. Form every row for the selected columns of all participating lanes. The two-way GPU directory supplies committed hits and unique staging sources. The four-way CPU Clock removes host hits. Sort the remaining (physical block, destination index) pairs and build offsets and ranges. A page serves every requested row within it, including duplicates and cross-lane aliases.
2. A previous commit may already have launched a retained read for surviving anchors. Revalidate the sorted block set, separate those offsets from selected demand and use disjoint storage. A mismatch retires the hint. A selected block shared by an anchor and a draft is gathered once. Anchors may run during proposal selection. No unlicensed draft changes state or enters a future anchor.
3. In automatic mode start on AIO. The existing startup probe requests up to 256 random blocks in waves of at most 64. One slow probe or two consecutive qualifying slow AIO observations arm the pool. Qualifying work has at least eight blocks. Slow means at least 1 ms total and at least 60 µs per block. Ignore smaller bursts. On a split with fewer than eight remaining blocks use the anchor measurement if large enough. Time issue and gather, excluding selector, join and cache publication. After eight substantial pool batches, retry AIO on demand. A continuing slow sample immediately rearms the pool. A healthy sample clears the streak. No synthetic reads are added in steady state.
4. An unset `INFERNIX_RTX_PLE_PREAD_THREADS` provisions 16 workers on the SSD route. Explicit `0` selects the existing AIO path, `8` through `16` force that pool size. Other nonempty values fail validation. AIO can use the caller and seven helpers for at least 64 pages, with 16 in flight per ring. Worker counts are software limits. The driver and SSD determine hardware concurrency.
5. The FIFO holds caller-owned groups. A worker claims a shard under a mutex and runs it outside the lock. Each pread shard takes one initial page and then claims the next index atomically. Both submitters share the worker cap. Streaming shards reuse one aligned page each in the existing parallel ring. Retained pages keep their index until join. `ReadOnlyFile::read_direct` handles interrupted and partial positional reads. Results scatter into distinct destinations regardless of completion order. Group lifetime extends through the final callback, including on failure. Startup unwinds partial thread creation. Both read sets must succeed before publishing new Clock entries. Existing ready-word and device-directory abort handling still releases the waiting GPU safely.

**Transférabilité** — Reuse physical de-duplication, bounded groups and observed issue time on any storage-backed tier. Grace's 20 heterogeneous cores and Strix's shared DRAM require their own thresholds. Skip SSD work entirely on a resident UMA table. A 16-thread cap here says nothing about the best concurrency on those machines.

## 2. Warm exact rows while later layers execute

**Pourquoi** — `src/models/qwen4_exp/config.cpp` requires exactly one PLE-bearing layer. There is no sequence of 16 PLE layers to read. The target's 16 heads are eight bigrams and eight trigrams. `frontend/ngram_hash.cpp::NgramHash::row_ids` mixes token products with XOR, resets history across EOS and reduces into disjoint head ranges with distinct moduli. A 128-byte row occupies one of 32 positions in a 4 KiB page. The volume has no lexical unigram prefix. Marginal token rankings cannot determine a representative joint n-gram distribution. A blind 256–512 MiB post-ready scan could displace useful rows, increase RAM and consume SSD bandwidth during first requests. No such scan or background GPU writer runs.

**Comment** — `ProgramImpl::run_rows_behind` in `program_impl.h` publishes the current pinned ready word, then uses that same helper to run `detail::warm_ple_window` in `ple_lookahead.h`. The next known prompt window can now overlap the remaining GPU layers of the current call. Eligibility requires the device directory, a cache, a following call, at least 512 current columns and no vision, replay or frozen-cost path. The limit is the smaller of the remaining known next call, the current width and 1,536. Hash with the original context, sort unique rows and exclude committed and pending device sources via `PleDirectory::covers`. A pending writer remains invisible to demand until committed.

Use ordinary scan admission with protected decode ways, batching up to 1,024 IDs without splitting a physical page. Stop starting batches after 60 µs per current column, capped at 1,536 columns. The final batch drains before the owner can reuse the volume. This is a soft budget. The helper uses existing ID storage and up to 128 KiB of row scratch charged by the runtime. No separate cache, pinned payload or GPU allocation is added. A hint error increments its own counter, and ordinary demand retries. Cancellation or rescheduling can waste a read. Demand revalidates the row and uses the existing transactional transfer to populate the GPU. New output-token n-grams remain unknowable until proposal or commit. `INFERNIX_RTX_PLE_LOOKAHEAD=0` disables prompt hints.

**Transférabilité** — The useful dependency is known future input plus exclusive scratch ownership. GB10 Wave 8 overlapped independent shared-expert work with communication. A UMA port can similarly overlap hash preparation without staging another payload. On Strix measure bandwidth contention against the main prefill before enabling extra reads.

## GPU and host cache policy

The SSD-only profile uses `--ngram-residency volume --ngram-cache-mib 0`. Set the payload budgets before startup with `INFERNIX_SSD_GPU_PLE_CACHE_MIB` and `INFERNIX_SSD_PLE_CACHE_MIB`. Sparse backing faults pages as they are written, so the reserved host capacity and peak resident memory can differ.

The GPU tier keeps 6,291,456 two-way slots, 768 MiB of row payload. The sparse host Clock reserves 832 MiB of payload, 853.125 MiB including its compact metadata. A scan can replace probationary entries or bypass a protected set. `scan_replaced` counts occupied GPU victims, `scan_bypass` counts bypass sources. Decode and repeated references receive protection. Directory transactions reserve slots and deduplicate writers, commit tags after successful submission and invalidate them on abort.

## Reading a request's PLE line

`ProgramImpl::charge_ple` charges a shared page to its first staged physical consumer. Check `GPU + host + coalesced + SSD_rows = rows`.

* `first_rows` and `decode_first` require `INFERNIX_RTX_PLE_CENSUS=1`. They track Program-lifetime first demand at the staging boundary. Hints do not train the census. Separate `decode_rows`, `decode_GPU`, `decode_host`, `decode_reads` and `decode_ms` from prefill. The serial primer has its own `prime_misses` and can cause another lookup.
* `SSD_reads` counts demand blocks, including consumed early reads. `pread_reads` is the subset served by the pool. `anchor_reads` and `ahead_used` describe overlapping subsets. `warm_reads` and `warm_pread` measure successful prompt-hint blocks, including the pool subset. `warm_errors` counts failed hints. For a fully drained successful run, sum `SSD_reads + warm_reads + ahead_issued - ahead_used` across lanes. A hint can cross requests. Failed or canceled work may need independent I/O accounting.
* `anchor_ms` is elapsed worker time. `anchor_join_ms` is exposed wait inside the selected gather. `warm_ms` includes hashing, filtering and issue. These intervals overlap GPU work. Never add them to `read_ms` as serial stalls. Measure gate waits, wall time and physical work per output token separately.

## 3. Price each weak draft again

**Pourquoi** — In Astra Wave 6 the shortcut for a weak expensive history explained 15 of 16 pipelined rounds on request 9, 26 of 26 on 11 and 23 of 24 at 100K. The 75K lanes reported 13 and 15 pipelined rounds, including eight and nine weak repeats. The Wave 5 control had one at 100K and two per 75K lane. A near miss at the last comparison had been allowed to justify another full cut. That bypass is particularly expensive when an unused column requires new 4 KiB reads.

**Comment** — `program/pair_width.h::PleDraftPrice` and `program/dflash2_program.cpp::ProgramImpl::chained_verify` restore the Wave 5 rule. Remove the weak-repeat history, switch and counter. Calibration uses a greedy confidence trace independent of the sampled draw, censored at first rejection, and separate C1 and C2 evidence. After three observations, under 50% discounted acceptance increases the column price. When miss fraction reaches 40% or read cost reaches 250 µs per column, a weak lane with I/O pricing enabled caps its fresh offer at two. A repeat is C2-only and requires two equal fully accepted finite fresh cuts within the available extent. A rejection or unpriced repeat resets eligibility. If either lane needs the selector, both get fresh evidence. Strong lanes may still pipeline after two consecutive runs taking at least six drafts and at least 80% discounted acceptance. The historical 0–2 range is a workload target, never a request cap.

`chain_enabled` and `can_chain` restrict this to compatible flat automatic DFlash2, device PLE, round graphs, at most seven drafts and at most two eligible lanes. Replay, constraints, DRY, trees, frozen-cost or reproducible sampling and incompatible layouts bypass the controller. Timing can change fast sampling trajectories. The selected verification result alone licenses a prefix. A pair collapsing to C1 uses the solo allowance.

**Transférabilité** — Separate solo and paired observations on either UMA target. Fit a new cost for memory traffic and discard the NVMe premium on resident tables. Strix Wave 8's confidence-gated extra work improved useful yield with only a small increase in rows. Track accepted tokens per verified column alongside time per round.

## 4. Read the proposal in selector order

**Pourquoi** — A guarded C2 cut can put the longer row second. Wave 6 then launched a kernel to exchange all proposed IDs, candidate IDs and probabilities, including unused ranks. Moving two complete laws on the 60 W card adds traffic at the exact point where guarded work waits on the selector.

**Comment** — `SpecLayout::pair_reversed` occupies one word at `extents + 16` inside an existing padded 64-word slab. Extents occupy at most eight words, and valid counts start at +32. `chained_verify` uploads `guarded && shape.swapped` with every round. A proposal launched directly in physical order and regular verification both write zero. Graphs capture addresses, leaving the choice dynamic. CPU hash inputs and observations follow the physical lanes.

`speculative_pack_verify_kernel` in `src/ops/kernel/speculative_round.cuh` maps the source of each live draft to `1 - b` on reversal. Anchors, positions, output stride and packed lengths remain physical. The finishing warp of `speculative_sampling_group_finalize_kernel` takes the same permutation times the actual proposal pitch for both sparse planes. Tokenwise rejection and residual correction and block verification all use that base. Shortened laws can have a different pitch from the output. Greedy work needs no law. Tight tree chains retain their own `row * k` base. Entropy, token counts, history, target logits and commit stay in target order. Engine publication restores logical request order. The obsolete pair-swap Op and its launch are gone. The internal APIs in `include/infernix/ops/speculative_round.h` and their wrapper and launcher validate and forward the optional B=2 device word.

Unbounded compilation raised four sparse variants from 64 to 72 registers. At 256 threads the toolkit modeled a drop from four to three resident blocks on SM120a. The sparse specialization now requests a four-block launch bound only on compute capability 12.0. Other architectures keep their original bound. Direct pitch and compact laws use the same reversal rule. The extra lookup and possible instruction scheduling cost require timing even with no spills.

**Transférabilité** — Treat the draw and its distribution as an immutable pair on GB10 and Strix. Carry a permutation to every consumer. Re-evaluate the register bound on SM121a and the wavefront and VGPR allocation on gfx1151. Strix's controlled 128-bit layout result is a reason to compare bytes moved as well as dispatch counts.

## 5. Produce GDN gates at the consuming warp

**Pourquoi** — The 6,151.8 tok/s Wave 6 4K run already combined causal convolution with chunk preparation on whole tiles. It still materialized two FP32 planes, then reread them once, and used separate convolution for an incomplete tile. Removing those passes is relevant even when the 51.2K scan hits 99.94% of its PLE references on the GPU.

**Comment** — `execution/forward.cpp::Forward::gdn` passes the native BF16 `[a;b]` projection and FP32 `A_log` and `dt_bias` directly to `ops::gated_delta_net_prefill_conv`. It takes a single non-verification sequence of at least 512 columns, 16 key heads, 32 value heads, both dimensions 128, standard log-A and non-lossless execution. `gated_delta_net.cpp` validates disjoint aligned operands, including `[8192,T]` input, four-tap weights, three columns of history and `[64,T]` controls. `chunked/launch.h` binds these views without a new allocation.

In `src/ops/linear_attention/gated_delta_net/chunked/prepare.cu` the 256-thread `prepare_group_kernel` covers one key group and a 16-position tile. Four warps stage Q/K, four write V. Convolution consumes oldest-first history in the existing FMA order and retains the BF16 SiLU boundary. Live lanes of the two active control warps call `gdn_gate_values` for their value heads. Inputs use the original bias, softplus branch and sigmoid. Inactive rows contribute zeros to the control and Q/K calculations, skip projection loads and V stores, and still participate in barriers. The grid rounds up to cover the tail. Publish the last three raw columns to history only after all prepares. Keep the existing recurrence, packet arithmetic choice and state casts. Direct-A, replay and lossless routes retain their own handling.

**Transférabilité** — Preserve the convolution and gate semantics on GB10, with its FP32 accumulation preference and 48-SM launch tuning. The same producer and consumer can share time lanes on Strix after rechecking wave reductions, contraction and register pressure.

## 6. Compute the draft tap and next inverse RMS together

**Pourquoi** — An eligible post-MoE tap needs a mean across four represented residual streams. The next hyper-connection mixer needs each stream's inverse RMS. The earlier tap path suppressed the latter fusion, forcing another full residual read between layers.

**Comment** — `Forward::run_range` selects the combined path for unmasked, non-verification BF16 work, H=2,048, S=4 and T≥256 when a post-MoE tap is in range and the following layer in that same range supports precomputed inverse RMS. FP8 transitions, lossless, PLE or incompatible next mixers, split boundaries and attention-source taps retain existing handling. Actual coverage depends on the draft feature source and selected mixer. `src/ops/offloaded_sparse_moe/cuda/moe_layer.cu::moe_combine_inject` validates alignment and dispatches `combine_inject_vec8_kernel` with mean and inverse RMS enabled for both top-eight and precombined BF16 inputs.

All 256 threads own eight hidden values each. Preserve the represented BF16 routed-plus-shared result and each BF16 residual injection. The FP32 mean sums those stored values across streams and writes only the requested suffix at the tap pitch. All columns participate in the existing per-stream FP32 square reduction and inverse RMS, even before the suffix. This avoids rereading the four streams and reuses the next mixer's existing scratch. The established relaxed atomic accumulation on eligible wide MoE calls remains a separate source of numerical variability. `INFERNIX_RTX_ORDERED_MOE=1` is an isolation experiment with different rounding and traffic. No needle fix can be inferred from its availability.

**Transférabilité** — Fuse reductions around the represented residual on either UMA target. Keep the semantic cast before the mean and sum of squares. Requalify the reduction tree and epsilon against an independent oracle. Match GB10 FP32 parity and check Strix LDS and VGPR use.

## 7. Limit temporary vision memory

**Pourquoi** — Wave 6 reached 23,450 MiB on a 24,467 MiB card. The inherited temporary allocation ceiling was 23,650 MiB. The new cap is 23,550 MiB. Wave 6 vision latency of 4.14 s also missed the 1.1 s target.

**Comment** — `vision_window.h::ssd_vision_budget` limits an SSD-only discrete resident-expert lease to the smaller of free memory minus the operator floor and the gap to 23,550 MiB. Round down to a 2 MiB multiple and reject inconsistent or exhausted snapshots. `ProgramImpl::vision_lendable` retains the 64 MiB package floor, the existing handoff, workspace and double-buffered direct SSD overlay. A tighter limit can refuse a large window earlier. The bound controls this allocation only. Graphs, other allocations and concurrent memory changes still require peak measurement. It supplies no latency guarantee.

**Transférabilité** — Keep the explicit allocation floor and round-down invariant. Use reclaimable unified memory and actual admission pressure on GB10 and Strix instead of the discrete card ceiling.

## Ablations

Start a fresh process for each contrast. Unless given in full, prepend `INFERNIX_RTX_` to these names. An explicit Boolean value of `1` enables a feature in the SSD profile. Normalize by useful work, log each selected route and keep both lanes, the fixed artifacts, vision and zero pruning. The archived Wave 6 image is the baseline for removed implementations.

| Control | Default | Question |
|---|---:|---|
| `PLE_PREAD_THREADS` | unset, auto 16 | Does pressure feedback beat forced AIO (0), 8 or 16 workers under matched cold and warm conditions? |
| `PLE_LOOKAHEAD` | 1 | Does next-window warming hide demand time without excessive extra reads or trailing waits? |
| `INFERNIX_SSD_GPU_PLE_CACHE_MIB` / `INFERNIX_SSD_PLE_CACHE_MIB` | 768 / 832 | Hold the other tier fixed when studying capacity. |
| `PLE_GPU_PROTECT` / `PLE_HOST_PROTECT` | 1 / 1 | Which protected tier prevents a lost decode hit? |
| `PLE_SPARSE_CLOCK` / `PLE_CENSUS` | 1 / 0 | Measure dense backing or first-use diagnostics separately. |
| `PLE_AHEAD` / `PLE_OVERLAP` / `PLE_PRIME` | 1 / 1 / 1 | Separate cross-round hints, split issue and the anchor primer. |
| `REPEAT_DEPTH` / `DRAFT_IO` / `DRAFT_GUARD` | 1 / 1 / 1 | Remove one-use C2 reuse, I/O pricing or selector guarding separately. |
| `CHAIN` / `PAIR_ADAPT` / `ROUND_GRAPH` / `DIRECT_LAW` | 1 / 1 / 1 / 1 | Isolate chain eligibility and compare original-pitch with compact law access. |
| `GDN_PREFILL` / `TAP_RMS` | 1 / 1 | Compare standalone gates and convolution, or separate post-tap normalization. |
| `PACK_TAIL` / `GDN_PACK` / `SHARED_PACK` | 1 / 1 / 1 | Control earlier NVFP4 pack fusions at route boundaries. |
| `FUSE_ROUTE` / `VERIFY_PLAN` / `SCATTER_PACK` / `DFLASH_EMBED` | 1 / 1 / 1 / 1 | Keep dispatch, scatter and proposal embedding work distinguishable. |
| `ORDERED_MOE` | 0 | Isolate wide MoE accumulation with paired greedy replays. |
| `INFERNIX_VISION_HEADROOM_MIB` | 64 in image | Verify the tighter available-memory constraint in both directions. |

## Evidence and outstanding gates

`tests/models/qwen4_exp/test_ngram_volume_ssd_cache.cpp` checks exact bytes, page coalescing, concurrent groups, EOF, recovery, policy transitions and true hashed lookahead. `test_pair_width.cpp` checks repeated last-rank rejection, fresh recovery and the independent selector. `test_vision_window.cpp` checks both limits and granularity. The offline suite ran 33 host tests and skipped zero.

The packaged server and scorer each have 74 native SM120a cubins. Each has 11,544 resource records, zero LOCAL, 148 nonzero STACK and 40 inherited allowance violations. No symbol added or increased stack or local use from Wave 6. The 11 inspected functions in each binary have zero LDL/STL and zero stack/local. Final sparse tokenwise and block cases use 62 and 64 registers respectively. Static inspection establishes resource use only.

The device checks are compiled in `tests/offline/astra_ple` under the build tree. `test_packed_device.cpp` replays changing lane orders and poisons tails. `tests/ops/test_speculative_round.cpp` checks both probability rules against a host oracle. `test_gated_delta_net.cpp` checks the 512/513/1,039/1,536 boundary cases, represented BF16 inputs, FP64 reference, exact history and composed result bits. `tests/offline/test_tap_norm.cpp` checks both routing modes at 256/257/1,536 columns against dyadic exact casts and FP64 RMS with 2e-6 relative tolerance. Running these, applying the full quality gates and measuring throughput, peak memory and energy all require the owner's separate device window.
