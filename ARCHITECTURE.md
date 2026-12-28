# Astra Wave 10 · PLE demand, admission and paired verification

**Target** is the MS-S1 Max RTX PRO 4000 Blackwell SFF, SM 12.0a, 24,467 MiB ECC GDDR7 at 60 W. This record describes the code delivered on `wave10-astra` for Qwen4 35B A3B NVFP4-FastQ-RHT16. Paths are relative to the repository root. The model files below live under `src/models/qwen4_exp/`.

**[M]** cites the owner's historical leaderboards or comparison notes. **[offline]** describes source, host execution or linked CUDA inspection. **[E]** is a Wave 10 objective. There is no live Wave 10 result here.

## Pourquoi

[M] Request 11 on Astra W9 spent 2,241.73 ms in attributed PLE work and averaged 10,357 µs across 199 GPU waits. The volume's AIO stall count reached 16 there and 68 by request 21. Mean waits for 12, 20 and 21 were 11,915, 13,960 and 12,888 µs. Request 19 had 211.15 ms of reader time and delivered 157.65 tok/s at 100K with correct retrieval. Opus W9 reported 185.97 ms and 595 µs on prose-clock with zero reported stalls, and reached READY in 15 s. Astra W7's parallel reader comparison reported 198 ms and 715 µs. The arms had different clocks, storage histories and execution policies.

[offline] The W9 hybrid controller used a finite count of eligible small groups. Expiry allowed another single-issuer submission even when the file system was still cold. Concurrent anchors, predicted pages and the selected prefix shared the volume. A busy speculative read could be ignored by the caller and still occupy workers or storage. Bypassing the data page cache with `O_DIRECT` leaves filesystem metadata work possible inside `io_submit`.

The owner attributes the long waits to btrfs metadata contention. The source establishes the retry mechanism. The available aggregate evidence does not time the individual metadata operations or establish how much each reader contributed. In particular, a solo-only candidate cannot explain every paired stall. This design removes both the retry and the speculative submission independently.

## Comment

### 1. Startup and the lifetime of a reader choice

`program/ngram_volume.{h,cpp}` owns the open file, policy, host Clock, worker pool and aligned direct-I/O rings. `program/program_impl.h` owns the Program lifetime. The artifact loader, immutable Parameters, NVFP4 weights and DFlash2 upload follow the existing routes.

1. With `PLE_WARM` enabled, eight startup threads sample disjoint 4 KiB pages at 4 MiB intervals through a separate direct descriptor. The samples never become row hits. The open call can return while the walk is in progress.
2. The existing randomized read probe chooses an issuer per batch of at most 64 blocks. A wave of at least eight blocks taking at least 1 ms and at least 60 µs per block records startup pressure. Probe I/O has its own accounting.
3. In `program/dflash2_program.cpp`, `allocate_dflash2` installs the lead reader only on the eligible flat chain with early anchors, a nonresident trigram table and at most 16 heads. Reserving its independent ring normally selects the pool once for **the entire volume**, before foreground generation. This covers C2, prefill, prompt lookahead and singleton reads, even though first-draft leads themselves are solo-only.
4. After graph capture and synchronization, `finish_startup` requests stop if the walk remains active, then joins all workers. A failed walk, an incomplete walk or failure to construct it records startup pressure. No worker from the walk can issue a new page during a vision-first request. An in-progress syscall has to return, which can add to READY latency.

`PleIssuePolicy` stores one atomic reason shared by all submitters. The first successful compare-and-exchange wins. There is no decrement, reset on idle, timer, successful-completion reset or test submission after selection. The decision lasts until the volume is destroyed. Already submitted groups finish on the path they selected. A new process is the clean comparison boundary.

| Decision in priority order | Action |
|---|---|
| Empty group | Issue nothing |
| Explicit `PLE_PREAD_THREADS=0` | Force AIO, outside automatic feedback |
| Explicit `PLE_PREAD_THREADS=8…16` | Force the specified positional worker count |
| Automatic and selected by lead, startup pressure or stall | Pool for every nonempty group |
| Automatic while metadata is warming | Pool for that group |
| Hybrid with at least `PLE_POOL_MIN` distinct blocks | Pool for that group |
| Remaining hybrid groups | One monitored Linux AIO issuer for 1–63 blocks at the default cutoff |
| Remaining nonhybrid control | Monitored AIO, optionally split across 2–4 issuers for eligible 16–63-block verify tails, with the existing large-read sharding |

A monitored group lasting **strictly more than** `PLE_AIO_STALL_US + 40 × blocks` µs selects the pool. At the 300 µs base, two pages taking 380 µs are on the boundary. One page is monitored too. Measurements cover the group, including completion and any inline gathering. The threshold signals group pressure. It cannot isolate syscall residence. Different groups share the latch. A late successful completion cannot undo a slow one.

`ReaderPool` queues bounded groups of shards. An early read owns a page per retained offset. A streaming shard reuses one aligned page after scattering its consumers. All shards finish or propagate their first error before the submitting owner can release its inputs. The pool bounds concurrent positional reads across submitters. A worker finishing an anchor can claim demand immediately. No `io_uring` privilege or seccomp exception is needed.

### 2. Which work may reach storage

| Work | Earliest issue | Lifetime and cancellation |
|---|---|---|
| Next-prompt lookahead | Known next window after successful prefill publication, within the existing time budget | Filters covered rows, deduplicates and warms the host tier as a scan. No GPU tag reservation. |
| Committed next anchor | Surviving lanes after commit | A private ring may cross rounds. Demand rechecks the volume and complete sorted cold block set, including after lane reordering. Drain displaced hints before changing their inputs. |
| First draft | Actual solo selector returns a token | A separate lead ring excludes covered rows, host hits and anchor pages. Its demand joins before the gate. |
| Candidate | **No disk submission** | A lane may hold three token IDs, a hash identity and up to 16 row IDs. The next confirmation consumes it once. Beginning or resuming a lane clears it. |
| Remaining demand | Selected widths, rows and transfer commands are known | Issue only uncovered distinct offsets. Gather every requested row in input order. Missing early blocks or short pages fail the call. |

A check that the queue is idle cannot reserve capacity for a future demand or prevent an in-flight SSD read from delaying vision. The alternative of starting a low-priority candidate on another worker has the same storage limitation. `program/ple_lookahead.h::PleCandidate` therefore has no file, pool, task, transfer buffer or Clock. Its plan is one CPU hash after successful gate publication and deferred admission. It never uses the next proposal's worker slot.

For a solo verification width `W` including the anchor and a selector depth `K`, a possible continuation exists when `2 ≤ W < K`. The three IDs at indices `W−2, W−1, W` represent the last accepted draft, a guessed correction and the possible next first draft. Confidence for the two guesses must be finite and at least 0.75 and 0.50 respectively. After four plans with fewer than one match in four, try only every eighth observed round. The hash can save a little CPU work. This gives up speculative overlap on disk.

`confirm` constructs the current two-token history with EOS padding and appends the actual first draft. It reuses IDs only for the same hash and exact three-token key. Otherwise it computes IDs afresh. Both paths refilter current directory coverage. A pending writer may suppress an early read but never supplies a committed demand hit. The ordinary directory and gather remain authoritative after any aborted writer. Invalid guesses count as candidate errors. A bad confirmed page is a real demand failure.

### 3. Publication, replacement and memory

The publication order from the Opus W8/W9 design remains in the Program. Gated prefill, ordinary gated decode and flat or packed verification use the same ordering.

1. Resolve physical columns, staged row IDs and transfer commands. Sort volume misses by physical block and first output position. Merge disjoint retained groups and issue the remaining pages once.
2. Join all demand producers and check errors. For an eligible cache fill, issue a single-use ticket borrowing the rows, gathered bytes, access class and gather generation.
3. Publish the release word once the staged data is ready. The GPU can proceed with layer work. A demand error publishes safe fallback bytes to unblock the waiter, discards the failed directory transaction and propagates the original error.
4. Admit from the same immutable bytes before reusing scratch or starting subsequent reader work. Foreign, consumed or stale tickets cannot publish new data. A post-release cache error increments `SSD_admit_errors` without retracting a completed transfer. Charge the elapsed time to the same lanes by first-consumer block counts. A GPU write becomes visible only after successful transaction completion.

The host payload covers **6,815,744 rows of 128 bytes** in four-way sets. The GPU directory covers **6,291,456 rows** in two-way sets. Logical tags, pins, demand protection, reference bits, set hands and bypass decisions keep their original meaning. The old sparse layout placed equal ways next to each other. A first pass over random sets could touch most pages of a 208 MiB way despite few valid rows.

`PLE_PACK_CLOCK` divides logical storage into slabs of 8,192 slots, each with a cursor. One set never straddles a slab. On the first transition to valid, assign the next physical position inside that slab and remember it as a 16-bit offset. On eviction, reuse the old physical position. A logical slot receives one assignment over its lifetime. A partial last slab therefore uses at most its own number of slots. Reads translate the slot back through this offset. The parallel insertion partition is by whole slab, which gives each cursor one writer and preserves serial miss order within each set. No atomic allocation, row move or device-visible pointer change is needed.

[offline] The memory plan charges 832 MiB of payload, 21.125 MiB for existing metadata, 13 MiB for the position map and 52 KiB for 832 cache-line-aligned cursors. The total is **866.17578125 MiB** at full occupation. The way-major control uses 853.125 MiB. Sparse packing saves resident pages only for partially occupied layouts. The dense and mapped UMA paths use linear physical slots. CPU RSS from the fixture in `FINAL_SUMMARY.md` cannot establish the container high-water mark.

### 4. Verification order and retained numerical boundaries

The longest row leads. Only the last row can be short. Positions, lane IDs, frontiers, KV page tables, GDN state and sample configuration follow physical verification order. Licensed prefixes, cancellation and commit map back to request order. Unguarded proposals launch in physical order. Guarded proposals are already available when widths become known.

By default, the `SpecLayout` order word travels with the extents. Both device packing and sparse acceptance read the same replay-time value. The selector arrays remain immutable. A non-chained acceptance clears the word before reusing its graph. `PAIR_ORDER=0` omits the word from both consumers and exchanges both rows of draws, candidate IDs and FP32 q words on an actual guarded reversal. Each plane takes three ordered device copies through the unused verification candidate workspace. The planned width is at least `K + 1`, so this workspace holds an entire 16×K law row before any shortening. No new CUDA kernel or device allocation is required. The CPU swaps its drafts and confidence rows in either case.

The current greedy confidence walk is independent of the sampled draw. Solo `DRAFT_TAIL` corrects persistent rank errors from the third draft through the first rejection. `DRAFT_STABLE_IO` uses logical miss fraction for eligible solo work. Pairs use separate calibration, measured elapsed read cost and a one-use repeat after two fully accepted equal cuts. A faster reader can still change a timing-dependent fast route's chosen widths. Check seeded invariance separately on `--reproducible`. The lossless arithmetic and artifact formats have no Wave 10 changes.

| Eligible route, default on | Boundary to preserve |
|---|---|
| `QSA_QUERY` | Round normalized rotated queries to BF16, then prepare the H256 transform once into FP16 for the split NVFP4 path. |
| `ROUTER_SCORE`, `ROUTER_SCORE_PAIR` | Retain the 256 routed scores and separate shared dot for the sigmoid. The shared score never enters top-eight selection. Keep the 9–16 control distinct. |
| `GDN_DIRECT_GROUP` | Keep both terms, BF16 rounding, scales and K16 ordering in eligible output packing from 52 columns. |
| `GDN_PREFILL`, `TAP_RMS` | Preserve partial convolution tails, gate inputs, the saved state, BF16 residual injection, the pitched draft mean and FP32 inverse RMS. |
| `PAIR_ORDER` | Replay the live permutation for draws and both sparse laws at the correct pitch. |

[M] W8 failed warmup with non-finite logits. The W9 investigation found read-only activation loads above the control branch's programmatic dependency wait at T=4–8. The repair uses coherent cached activation loads. W9 ran with zero reported NaNs and the experimental route off. [offline] The linked T=2–8 audit finds two rotation loads and exactly 8T control loads after the corresponding waits in both products. This gives no device-level finite-value proof for any width. Keep `INFERNIX_RTX_GDN_CONTROL=0` by default. An explicit `=1` qualifies only eligible T=2–8 calls. `INFERNIX_RTX_GDN_CONTROL_PAIR=1` additionally admits T=9–16 only if the main flag is on. The opt-ins have no bearing on the separate output or prefill switches.

## Garde-fous

Use the identical v3 model, DFlash2 and external volume named in `tests/offline/profile.sh`. Require `INFERNIX_DRAFT_EXPERT_PRUNE=0`, 163,840 shared NVFP4 KV tokens across two lanes, a 1,536-token prefill chunk, 4,096 MiB host prefixes and the fixed vision profile. Causal scoring uses the public Engine with volume residency and no generation-only GPU directory. No checkpoint conversion, protocol change or inference from a Python model is involved.

[offline] The CPU tests compare gathered bytes with an independent row formula. They exercise overlapping groups, blocked direct reads, healthy and slow automatic issue, forced modes, metadata errors, recovery after short reads, duplicate admission, scan bypass, eviction, partial slabs and EOS. Synthetic paired histories span 75,000 tokens apiece. CPU tests also cover KV addresses, GDN state views, rank boundaries and the control's draw/law exchange. Device oracles were compiled only. Check both lane orders, graph reuse, stale state, partial commit and mixed sampling in the separate authorized live window.

[E] Reject a release with a non-finite logit, a parity or tool failure, full-corpus PPL more than 0.15% above the approved reference, a failed needle, leaked marker or peak above 23,550 MiB VRAM or 5,950 MiB container RAM. The RAM goal is 5,850 MiB. Verify `/v1/decide` at `1e-16`. The full performance targets and live decision procedure are in `FINAL_SUMMARY.md` and `VERIFY_RTX.md`.

### Reading a request's PLE line

* Check `GPU + host + coalesced + SSD_rows = rows` per lane. `SSD_reads` counts consumed blocks including joined anchors and leads. A shared block is charged to its first staged consumer. `pread_reads` and `split_aio_reads` describe subsets.
* For a fully drained successful run, sum `SSD_reads + warm_reads + ahead_issued − ahead_used` across lanes. Add `SSD_warm_reads` once per volume. Account separately for the startup probe, header and any failures or abandoned work. `warm_reads` is prompt lookahead. `candidate_plans`, `candidate_matches` and `candidate_errors` are CPU counts. There is no predicted-page term.
* `SSD_pool_reason` is `none`, `forced`, `lead`, `startup` or `stall`. `forced` denotes explicit positional workers. `none` can include explicit AIO. Only completed monitored automatic submissions count toward `SSD_aio_calls`, `SSD_aio_blocks` and `SSD_aio_stalls`. Use snapshot deltas for these volume totals. Zero monitored stalls with forced AIO says nothing about latency.
* `SSD_admit_rows`, `SSD_admit_ms` and `SSD_admit_errors` are cumulative. Admission time remains in `read_ms` and the applicable decode charge. Measure the actual GPU gate wait separately. `anchor_ms`, `anchor_join_ms` and `lead_join_ms` can overlap with useful work and each other.
* With census enabled inspect `solo_depth`, `solo_reached`, `solo_reject`, `io_saved`, `io_added`, `rank_saved` and `rank_added`. Unreached ranks have no outcome. Keep acceptance per offered draft separate from useful accepted tokens per round.

## Ablations

Start a fresh process for each contrast. Prefix short switch names with `INFERNIX_RTX_`. Values below are SSD defaults for eligible calls. Preserve inputs, token budgets, lane order, stored precision and capture state.

| Switch | Default | Independent comparison or guard |
|---|---|---|
| `PLE_PREAD_THREADS` | unset | 0 forces AIO, 8–16 force a positional pool. These override automatic issue. |
| `PLE_LEAD_POOL` | 1 | 0 allows reactive selection with confirmed leads still active. A slow group still latches. |
| `PLE_HYBRID` / `PLE_SPLIT_AIO` | 1 / 1 | With proactive selection off and no pressure, compare hybrid with automatic split issue. Disable split separately in the nonhybrid arm. |
| `PLE_POOL_MIN` / `PLE_AIO_STALL_US` | 64 / 300 | Cutoff 2–64 blocks. Base threshold 50–100,000,000 µs, plus 40 µs per block. |
| `PLE_WARM` / `PLE_LOOKAHEAD` | 1 / 1 | Disable startup sampling or the next known prompt window independently. |
| `PLE_PRIME` / `PLE_OVERLAP` / `PLE_AHEAD` | 1 / 1 / 1 | Isolate anchors, concurrent anchors and post-commit issue. |
| `PLE_LEAD` / `PLE_CANDIDATE` | 1 / 1 | Disable only planning to retain confirmed leads. Disable lead to remove both. Force 16 workers to keep the reader constant across that comparison. |
| `PLE_DEFER_ADMIT` / `PLE_PACK_CLOCK` | 1 / 1 | Move insertion inline or use way-major sparse pages, one switch at a time. |
| `PLE_SPARSE_CLOCK` / `PLE_GPU_PROTECT` / `PLE_HOST_PROTECT` | 1 / 1 / 1 | Dense backing disables slab packing. Test GPU and host scan protection separately. |
| `PLE_CENSUS` | 0 | Enable on both diagnostic arms. |
| `PAIR_ORDER` / `PAIR_ADAPT` / `DIRECT_LAW` | 1 / 1 / 1 | Exchange selector rows explicitly, disable adaptive pair chaining or shorten the probability pitch. |
| `DRAFT_GUARD` / `DRAFT_IO` / `DRAFT_TAIL` / `DRAFT_STABLE_IO` / `REPEAT_DEPTH` | All 1 | Isolate fresh confidence, I/O pricing, rank correction, logical solo price and paired reuse. |
| `GDN_CONTROL` / `GDN_CONTROL_PAIR` | 0 / 0 | Separate experimental live arms for the small grid, then the wider extension. |
| `QSA_QUERY` / `ROUTER_SCORE` / `ROUTER_SCORE_PAIR` | All 1 | Disable query preparation, the shared score or just its 9–16 variant. |
| `GDN_DIRECT_GROUP` / `GDN_PREFILL` / `TAP_RMS` | All 1 | Isolate output packing, prefill convolution or combined draft tap and RMS. |

Keep `CHAIN`, `ROUND_GRAPH`, `PREFILL_GRAPH`, `PREFILL_BODY`, `VERIFY_PLAN`, `SCATTER_PACK`, `FUSE_ROUTE`, `GDN_PACK`, `SHARED_PACK` and `PACK_TAIL` fixed when comparing the reader. Each has a separate off control. Use `ORDERED_MOE=1` as a separate rounding diagnostic. The W9 image is the only comparison for the retired finite retry and speculative disk behavior.

## Wave 1 → Wave 10

| Wave | Architectural step | What carries forward |
|---|---|---|
| 1 | Direct file access under the stock profile | No dependency on relaxed seccomp |
| 2 | Two-tier PLE and per-lane C2 decisions | Immutable row identity across users of one table |
| 3 | Packed target columns and graph I/O | Physical width follows live work |
| 4 | Independent selector confidence and early anchors | A changing request can get a fresh width |
| 5 | Split anchor issue, direct sparse pitch and fused epilogues | Preserve the complete proposal law and casts |
| 6 | Compact tags, sparse payload and cross-round anchors | Revalidate retained pages, protect demand during scans |
| 7 | ReaderPool, known-prompt warming, SpecLayout, GDN prefill and taps | Bounded parallel pressure relief and replay-time order |
| 8 | Query, router and GDN packing changes plus the failed joint control grid | Inspect each dependency path and keep risky work isolated |
| 9 | Coherent control loads, opt-in grid, deferred admission and hybrid reads | Release the gate promptly and retain the independent CUDA paths |
| 10 | Volume-lifetime selection, CPU-only candidate, packed host rows and pair control | Separate confirmed I/O, cache cost and live hypotheses |

## Transférabilité

**GB10 SM121a.** A resident or mapped table on 128 GiB unified LPDDR5X can remove the storage problem. Prefer zero staging and device-resident experts when the ledger allows them. Preserve linear slots for mapped consumers. For actual SSD spills, retune worker count, CPU affinity and startup sampling for the 20-core big.LITTLE Grace ARMv9.2 host. Retain the 48-SM wave model, 1:1 FP32 accumulation preference, sliced-K choices and native dependency inspection. Remeasure speculative depth against bandwidth-bound decode.

**Strix Halo gfx1151.** Prefer one useful copy of a resident table in UMA. Compare compact CPU backing only if page pressure warrants the extra load. Isolate CPU hashing, storage and GPU activity because all compete for shared bandwidth. Carry over exact histories, physical lane permutations, deferred publication and independent numerical oracles. Rebuild synchronization in HIP, validate wave32 reductions and native formats, and price the drafter against the local MTP option. Use native graph, event and ISA checks on that target. Measure the worker count independently.
