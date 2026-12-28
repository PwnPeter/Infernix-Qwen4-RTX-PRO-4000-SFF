# Astra Wave 6 · Qwen4 35B A3B on a 60 W RTX PRO 4000 SFF

**28 December 2026 · offline candidate · product `a6ec0927`.** The fixed route is SM120a, 24,467 MiB GDDR7 ECC, NVFP4-FastQ-RHT16, 20,480,462,848 bytes of file-backed PLE, DFlash2, zero draft pruning, resident experts and stock Podman seccomp. Use the exact arguments in `tests/offline/profile.sh`. Two execution lanes share 163,840 NVFP4 KV tokens, with 1,536-token prefill chunks, a 4,096 MiB host prefix budget and vision. Weights, bindings, sampler law, serving protocols and the checkpoint recipe have no edits in this wave.

The reference is Astra Wave 5 at `3834604a`. Its cold prefill at 4K, 25.6K, 51.2K, 100K and 2×75K was 6,131.6, 6,016.9, 5,857.8, 5,750.3 and 5,697.2 tok/s. It reached 960 MHz median at 71.3 °C peak. The sections below distinguish structural work removed from effects that require an RTX measurement. File paths are repository-relative. See `FINAL_SUMMARY.md` for offline results and `VERIFY_RTX.md` for the reserved live procedure.

## 1. Protect both ways of the GPU PLE directory

**Pourquoi** — Request 13 reported only 8.19% GPU hits on prose after 796,816 prefill rows and intervening C1 work. A two-way set with one prior demand marker can discard the older of two valuable rows. The prefill itself reported 99.95% GPU hits. Only misses can install replacements, and even a miss can use an empty way. The history does not identify which rows survived. The model hashes token windows into multiple bigram and trigram rows. A common token alone cannot identify its future rows. No vocabulary preload is used.

**Comment** — In `src/models/qwen4_exp/program/ple_directory.h`, `PleDirectory::prepare` and `touch` implement independent hot bits, one per physical way. The Program in `program_impl.h` distinguishes decode from prefill by purpose. All scan widths, including short tails, observe protection.

1. Insert a first scan reference on probation. A second touch promotes it, including a duplicate of an in-flight writer. Decode admission and decode hits promote immediately. A scan may use an empty or probationary way. Two protected ways force staging without a fill. A later demand may replace an unprotected way first, then the least recently used protected way. This keeps both slots available to decode.
2. Readers and writers reserve disjoint ways for the call. A writer stores the index of its pinned source. A duplicate reuses it. A 256-entry index table also reuses bypassed sources after checking the current source bound and the entire row ID. A collision can cost a lookup or another staged copy, never supply another row's bytes.
3. `finish(true)` installs exact tags after successful submission. Abort invalidates writers and clears their protection, since a writer may already have overwritten old bytes. Read reservations are released. The hot-only fast path needs no writes to payload storage. CUDA command order and byte layout stay fixed.

The GPU still has 6,291,456 slots of 128 bytes each. The CPU shadow uses 15 MiB in place of 27 MiB for tags and state. Hashing with `(row ^ (row >> 16)) * 0x85ebca6b` permutes 32-bit words. Multiply-high indexing into at least 2^17 sets restricts a bucket to at most 2^15 consecutive hash values. The low 15 hash bits are therefore unique within a set. A 16-bit field doubles as a staging index 0…65,534 under the writer bit, reserving 65,535 for empty. Smaller directories or larger batches select 32-bit entries. The optional seen bitmap costs about 19.07 MiB. `rtx_ple_census()` in `src/core/ssd_weights.h` gives planning and execution the same decision.

`tests/models/qwen4_exp/test_ple_directory.cpp` uses row bytes, duplicate fills, conflicts, failed submissions and two consumers, plus cold and mostly warm scans at the production slot count. The policy guarantees scan isolation for admitted protected rows. It cannot deliver a hit on a new n-gram, prevent demand conflicts or guarantee a hit percentage. A fully promoted set can bypass a useful new prefill row.

**Transférabilité** — GB10 SM121a and Strix Halo gfx1151 can reuse exact bucket tags and transaction rules for a genuinely bounded cache. Prefer directly addressable UMA rows when the table fits. Re-evaluate the value of a second tier before reserving shared DRAM for duplicate payloads.

## 2. Restore host capacity while leaving untouched pages free

**Pourquoi** — In the published Wave 4 control, request 13 had 3,191 host hits (34.07%) with 1,024 MiB. Astra Wave 5 recorded 1,096 (14.33%) with 640 MiB and 5,926 SSD rows in 136.5 ms. The host headroom at the 6,558.4 MiB peak made a larger store possible. Opus Wave 5 reached 6,242.8 MiB and 186.51 wall tok/s at 79.3 °C. Its 640 MiB Clock and GPU directory are comparable. Omitting Astra's census accounts for only about 19 MiB of the 315.6 MiB peak difference. Other allocations and peak timing remain unresolved. The old serial primer performs an additional lookup, so the hit-count difference also includes a change in measurement.

**Comment** — `src/core/ssd_weights.h`, `src/runtime/engine/qwen4_exp_instance.cpp`, `src/serve/serve_options.cpp` and `src/models/qwen4_exp/program/ngram_volume.{h,cpp}` agree on 832 MiB of host payload. That is 6,815,744 slots, 1,572,864 more than Wave 5. The ledger charges the full 853.125 MiB with metadata even when pages remain untouched.

* `NgramVolume::set_of` uses multiply-high on the odd product `row * 2654435761`. The minimum 2^14 four-way sets restrict each bucket to at most 2^18 consecutive products. A 16-bit row suffix determines the low 16 product bits bijectively. `tag_flags` stores product bits 16–17 and validity in spare Clock bits. A match checks all fields. Flags for reference, pin and demand remain distinct. The hand costs one byte per four slots. Compact tags apply to both dense and sparse stores.
* `RegisteredHostBuffer::Backing::Sparse` in `src/core/host_memory.{h,cpp}` avoids the full prefault and requests small pages on Linux. Only the CPU SSD store selects it. `cache_row` maps logical set/way to `way * sets + set`. The initially zero hand populates the first way across sets before touching later ways in each set. All CPU payload accesses use this translation. The dense option keeps contiguous set layout and prefault. Demand protection makes scans bypass an all-demand set. Demand can still rotate Clock entries.
* Sparse backing moves page faults onto first use. Benefits decline as more ways fill. The capacity model in the release record is conditional on the rest of the live allocation pattern. No page-accounting assumption substitutes for cgroup measurement.

**Transférabilité** — Exact 18-bit tags are useful for either UMA system. Strix and GB10 may prefer large pages for sustained streaming. Preserve the dense physical mapping for direct device access and measure page faults, TLB pressure and contention on their shared memory controllers.

## 3. Start immutable anchor reads at commit

**Pourquoi** — Wave 5 overlapped the known prefix of a proposal with drafting. Requests 9 and 11 went from 345/307 ms in the older control to 204/174 ms. The remaining 8,255–8,461 first-touch reads make earlier issue worthwhile to test. Native Linux AIO can overlap independent 4 KiB reads under stock seccomp. Guessing a suffix before verification would issue work for rejected tokens.

**Comment** — `ProgramImpl::commit_verified` in `program_impl.h` acts after submitting the commit for a chained round. It passes only actual nonterminal, uncancelled, successful survivors to `post_next_anchors` in `dflash2_program.cpp`. Each history must contain exactly the state prefix plus one anchor. Hash from the committed frontier, drop GPU hits and let `NgramVolume::start_anchors` probe Clock without mutation. This overlaps available commit, publication and next-proposal work. The next anchor is unknowable until the previous result is licensed.

* Up to two lanes of 16 heads supply 32 distinct offsets at most. `AnchorRead` owns independent storage for 32 blocks plus alignment, 132 KiB charged for this table. The worker borrows only the immutable file and its ring. It may outlive a call but drains before either the reader or volume is destroyed.
* In `src/core/read_only_file_posix.cpp`, `ReadOnlyFile::read_direct_blocks` with an empty consumer retains one destination per input index. The batch must fit. Submitted slots remain reserved across partial issue and out-of-order completion. The synchronous fallback obeys the same indexing. This removes the second full-page copy. The streaming callback path can still recycle completed slots.
* At demand, rehash and filter again. Reuse an outstanding hint only for the same volume and exactly equal sorted unique cold block offsets. Swapped lanes and other rows in the same block are valid. A mismatch drains the old work and starts the actual set. No guessed hit updates Clock, GPU tags, model state or the sampler.
* The selected gather issues other blocks on a separate ring before joining. Only successful demand supplies rows and fills Clock. A failed gather drains work, invalidates the directory transaction and releases the gate safely. A displaced hint can add physical reads or a join delay. Single-round overlap remains available with ahead issue disabled.

`test_ngram_volume_ssd_cache.cpp` exercises cold and hot probes, cancellation, failure, shared blocks, permuted consumers, intervening demand and destruction. `tests/offline/test_stock_aio.cpp` rejects a serial-only fallback and verifies retained bytes, repeated offsets and capacity errors.

**Transférabilité** — Committed-frontier issue works on any storage-backed route. Grace and Strix should measure CPU placement and DRAM contention before adding an issuer. Omit block prefetch when UMA can hold the full volume.

## Reading a request's PLE line

`ProgramImpl::charge_ple` assigns shared blocks to the first physical staged consumer. Check `GPU + host + coalesced + SSD_rows = rows`. The serial primer has its own `prime_misses` and may create a second host lookup. Use a primer-off arm to compare logical hit rates. `decode_rows`, `decode_GPU` and `decode_host` separate verification from prefill. Enable the census for Program-lifetime `first_rows` and `decode_first`. Restart each arm to reset it.

`scan_replaced` counts occupied victims and `scan_bypass` counts bypass sources on the successful prefill path. Neither identifies a lost decode row by itself. Compare a warmed decode, unrelated scan and identical decode against a repeat without the scan. Count the same uncached work.

`SSD_reads` includes consumed early blocks. `anchor_reads` is a subset. For a completed, drained workload also count unused hints as aggregate `ahead_issued - ahead_used` across all requests. These may be attributed to different lanes. `anchor_ms` is worker time. `anchor_join_ms` is inside the selected gather's `read_ms` and `decode_ms`. Durations overlap and shared time is apportioned by block count. Report gate waits, publication waits, physical reads per emitted token and end-to-end wall time separately.

## 4. Reuse one cold-lane verification depth

**Pourquoi** — Wave 5 achieved 134.37/257.74 tok/s in C1 at 63.61% acceptance, yet C2 wall was 184.2 against 195.3 in cold Wave 4. Server decode reached 530.6. A weak, expensive prose lane can force a selector wait for the other lane even when its own existing cap is only two drafts.

**Comment** — `PleDraftPrice::cold_repeat` in `program/pair_width.h` requires at least three observed rounds, discounted accepted/offered below 50%, smoothed miss fraction ≥0.40 or read time ≥250 µs per column, and at least two available drafts. Two consecutive independently priced finite cuts of the same length, one or two, must reach their last comparison. The last may reject. The older full-acceptance C2 rule has priority. `ProgramImpl::chained_verify` can omit the selector wait only if every active lane can proceed. A guarded peer forces fresh pricing. Predictions break the streak. The first solo decision after pairing excludes cold reuse. `cold_repeats` is included in `repeated`.

Only eligible automatic flat DFlash2 graph calls with device PLE, NVFP4 KV and at most two lanes use this timing policy. Frozen costs, reproducible sampling, replay, trees, constraints, DRY and unsupported geometry bypass it. The cut may spend one extra draft or forgo one useful draft. It never limits the request's output allowance. The target still verifies each offered prefix. Fast sampling trajectories can change with timing. The independent confidence plane, pitch, complete probability law, RNG ownership and logical commit order remain required.

**Transférabilité** — On GB10 or gfx1151, keep the independent forecast and one-use rule. Measure selector synchronization and actual memory costs before setting a cap. An SSD miss premium makes little sense for fully resident UMA.

## 5. Keep shared products in registers and cover shorter prefill tails

**Pourquoi** — At 60 W, prefill still pays for extra launches and intermediate traffic. Wave 5 removed the materialized GDN and shared-down inputs at ≥256 columns. It still handed the shared product between warps and left shorter eligible tails on the composed path. The recipe uses ordinary NVFP4 for these two projections. RHT16 on the GDN input group and Q8 projections elsewhere are distinct contracts.

**Comment** — `src/ops/linear/nvfp4/nvfp4_dispatch.cpp` checks `uses_pair`, activation permission, supported layout, scales and dimensions. `launch_nvfp4_pair_panel` in the launch headers preserves the shape's 64-row panel through 128 columns and its regular TMA route above it. Eligible GDN [2048,4096] and shared-down [2048,512] add 52…255 columns. Keep one-term overrides unset. Unsupported, column-invariant and rotated cases retain their own execution.

In `nvfp4_a4_quantize.cuh` and `nvfp4_a4.cu`, two independent warps per CTA each cover a full 512-wide row. Each lane loads two vectors from each BF16 half and executes `silu_mul_pair` before the adjacent-lane exchange. The 32 lanes own all 32 K16 groups. The warp reduces the rounded BF16 maximum and writes both existing terms, E4M3 scales and row scale. Tiled128 padding gives an even row count. The grid covers half that many CTAs, with independent padding handling per warp. GDN keeps its original head reduction, cast and gate. No producer bypasses the represented BF16 boundary.

`tests/offline/test_gdn_pair.cpp` independently decodes stored weights and scales, uses FP64 arithmetic with represented casts, and checks composed bits at 52, 127, 128, 129, 255, 256, 257 and 1,536. The host profile also rejects the 51-column case. The new schedule uses one more register and more static instructions. Measurements must include short and odd tails.

**Transférabilité** — Preserve the two-term codec and BF16 boundary on GB10, with native 48-SM wave sizing and FP32 accumulation. On Strix use the native subgroup exchange and recheck VGPRs, scratch and quantizer layout. CUDA TMA descriptors are hardware-specific.

## 6. Build expert jobs during routing and pack while scattering

**Pourquoi** — Small verification batches paid for a separate expert plan. Large prefill passed an inverse map through global memory before token quantization. Both repeat across layers on a card constrained by power and GDDR7 traffic.

**Comment** — In `src/ops/offloaded_sparse_moe/cuda/moe_layer.cu`, `moe_route_dispatch_plan` accepts only aligned, contiguous, fully resident Qwen4 35B BF16 inputs and the supported NVFP4 W4A4 expert layout. Require complete unmasked ranks, at most 16 choices, one pass with `min(experts, T*K)` job capacity, no shared dispatch job, CPU service, fetch, staging, mass override, tail skip or pruning. Caller-owned workspace and scale/frame validation remain mandatory.

* For T=2…16 and at most 256 experts, `resident_route_plan_kernel` routes, counts, scans in expert order, records jobs and emits inverse entries, offsets and logs in one CTA. T≤8 additionally requires the narrow OMMA path. Larger verification shapes use the common resident scan for mixed jobs. `prepare_xplane` and `prepare` consume the completed plan once.
* For prefill with over 1,024 entries, `wide_expert.cu::scatter_quantize` uses `quantize_token_kernel<Qwen4_35BExperts,true>`. A warp owns a token. Each live rank obtains a slot from its expert cursor and writes the original entry index. Equal gate/up input scales use the existing FP32 A4 quantizer. Unequal scales still dispatch and use BF16 directly. No inverse-map store and reload is needed for this path. Arbitrary slot order must preserve the logical entry permutation. All downstream descriptors still prepare on graph capture.

`tests/ops/test_offloaded_moe_layer.cu` checks FP64 routing weights, exact counts and inverse membership, poisoned unequal-scale rows and exact E2M1 codes and scales on representable inputs, including T=2, 16 and 65 with top-16. Route setup can increase CTA work. Scatter uses atomics and the quantizer is register limited.

**Transférabilité** — A fully resident GB10 is a natural candidate for single-pass planning. Keep its narrow/wide thresholds and measure grouping with 48 SMs. On gfx1151 use subgroup scans and native low-bit arithmetic, preserving logical entries and scale exceptions.

## 7. Prepare DFlash2 embeddings and rotations together

**Pourquoi** — A proposal recreated masked IDs and repeated the same position-dependent rotation across draft layers. A short block has little work to hide those launches and trigonometric evaluations.

**Comment** — `src/models/qwen4_exp/execution/dflash2.cpp::DFlash2::propose` selects aligned contiguous BF16 H=2,048, 16 query heads, two KV heads and full D=128 rotary geometry. `src/ops/kernel/embed_gather.cuh::embed_gather_masked_kernel` copies one 16-byte vector per thread in a 256-thread block. Column zero uses the anchor. Others use the mask. Position is the frontier plus the column clamped to the last valid column. The first 64 threads generate FP32 sine/cosine pairs once per column using the native unit-factor 1e7 table or prepared FP64 range reduction and attention scale.

The proposal arena reserves the [64,2,W,B] table with alignment allowance. `src/ops/rmsnorm_rope/kernel.cuh::rmsnorm_rope_cached_kernel` uses six blocks of three warps per token to cover 18 heads. The original D128 normalization, Q/K weights and BF16 casts remain. Other geometry uses the composed path. Reusing the table adds 512 bytes per column plus the planner's 256-byte allowance and layer reads. `tests/offline/test_packed_device.cpp` compares exact embedding bytes and positions, two frequency bases, independent FP64 rotation error and composed Q/K bits.

**Transférabilité** — Both UMA targets can hoist proposal-invariant rotations. Compare table traffic against native sin/cos cost. Revalidate range reduction and vector widths, especially on gfx1151.

## Long-context isolation and numerical limits

Wave 4 cold recovered 2/2 needles, its warm control recovered 0/2, and both Wave 5 candidates recovered 1/2. The supplied aggregate results cannot localize the first error. The packed verifier moves the whole proposal law with the longer row, uses the physical pitch, and restores logical order. `finish_verification` bounds the licensed prefix by offered drafts plus one. Commit applies the permutation to state and context. A smaller speculative width cannot by itself truncate generation. The device graph test changes anchors and frontier positions on its second replay, including 75,013 and 75,001, across all 42 layouts with poisoned suffixes.

One separate source of variability is the inherited relaxed BF16 atomic accumulation in the eligible ≥256-column expert combine. `Forward::moe` in `execution/forward.cpp` offers `INFERNIX_RTX_ORDERED_MOE=1` for a diagnostic rerun using per-rank BF16 outputs and ordered FP32 combine. It changes both rounding and traffic. Default off. GB10 and Strix can use the same isolation experiment with their native reductions. A causal attribution requires paired greedy replays, lane reversal, stop reasons and first divergent token/state. No live quality conclusion follows from source review.

## Ablations

Start a fresh process for each change. The profile sets `INFERNIX_SSD_ONLY_WEIGHTS=1`. Controls in the first column use the prefix `INFERNIX_RTX_` unless spelled out in full. Use the immutable Wave 5 image for the actual baseline. A disabled protection switch is an ordinary replacement control within Wave 6.

| Control | Default | Contrast to measure |
|---|---:|---|
| `INFERNIX_SSD_GPU_PLE_CACHE_MIB` / `INFERNIX_SSD_PLE_CACHE_MIB` | 768 / 832 | Hold GPU fixed and compare host 640 and 832 |
| `PLE_GPU_PROTECT` / `PLE_HOST_PROTECT` | 1 / 1 | Disable one tier at a time |
| `PLE_SPARSE_CLOCK` / `PLE_CENSUS` | 1 / 0 | Dense prefault, then first-touch diagnostics separately |
| `PLE_AHEAD` / `PLE_OVERLAP` / `PLE_PRIME` | 1 / 1 / 1 | Demand-only split, serial primer, no primer |
| `PLE_FANOUT` | 0 | Small-burst concurrency experiment |
| `COLD_REPEAT` / `REPEAT_DEPTH` / `DRAFT_IO` / `DRAFT_GUARD` | all 1 | Remove cold prediction, all reuse, pricing or guarding separately |
| `CHAIN` / `PAIR_ADAPT` / `ROUND_GRAPH` / `DIRECT_LAW` | all 1 | Isolate eligibility and proposal-law pitch |
| `PACK_TAIL` / `GDN_PACK` / `SHARED_PACK` | all 1 | Restore ≥256 cutoff or compose one producer |
| `FUSE_ROUTE` / `VERIFY_PLAN` / `SCATTER_PACK` | all 1 | Disable parent or each supported child |
| `DFLASH_EMBED` | 1 | Composed masked IDs, embedding and RoPE |
| `ORDERED_MOE` | 0 | Isolate long-prefill accumulation order |

No GPU was touched during this wave. These switches support later attribution. The package is pending device oracles, quality, peak-memory and matched performance checks.
