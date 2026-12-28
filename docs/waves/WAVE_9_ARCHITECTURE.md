# Astra Wave 9 · Qwen4 on the 60 W RTX PRO 4000 SFF

**28 December 2026 · branch `wave9-astra` · product `f44e6ba750f0a522712c5a33a91e6d252192622d`.** This record and `WAVE_9_FINAL_SUMMARY.md` live under `docs/waves/` with identical root mirrors. The active procedure is `VERIFY_RTX.md`. [M] denotes prior live results, [offline] covers code, host and binary evidence, and [E] denotes estimates or objectives. No device was queried or used in Wave 9.

The decision is to **ship the separate GDN control projection by default**. The joint grid had an unsafe read in the linked Wave 8 code. The replacement code passes a branch-specific instruction check, but its captured execution has yet to run on the RTX. Keep the three other individually successful routes enabled. Move optional SSD cache work out of the wait for staged data.

## Boundaries and unchanged inputs

The same public Engine serves generation and offline scoring. The pinned Qwen4 35B A3B NVFP4-FastQ-RHT16 v3 container, external n-gram volume and DFlash2 artifacts stay read-only. No format, recipe, registration, protocol, sampling law, parameter, pruning or cache size change is needed. The SSD profile has two lanes sharing 163,840 NVFP4 KV positions, 1,536-column prefill, a 4,096 MiB host context budget, vision, device experts, W4A4 expert activations and zero draft pruning. The profile and file sizes are in `tests/offline/profile.sh` and `VERIFY_RTX.md`.

Ops implement the mathematical kernels. The model checks the actual parameters and policy. The Program owns the stream, replay records, scratch lifetimes, KV views, prediction buffers and the row directories. These options require `INFERNIX_SSD_ONLY_WEIGHTS=1`. An environment switch cannot waive a shape, artifact or precision check. The two new reader policies apply only to the nonresident SSD path. The default GB10 route does not select them.

## 1. GDN control and rotation

### Pourquoi

[M] Astra Wave 8 `5842c80f` reached a non-finite logit in warmup. The five-arm bisect failed only with `GDN_CONTROL` and `GDN_CONTROL_PAIR` jointly enabled. It isolated a route, without isolating a token width or the first invalid value. `PAIR` extends eligibility from 8 to 16 total verification columns. A packed pair can use the small grid, and the number of lanes alone does not choose a kernel.

[offline] `GenerationService::warmup` runs a short request and then staggered requests to exercise eager and captured graphs. In `src/core/pdl.cuh`, `launch_consumer` makes a captured launch a programmatic dependent. It can start before its producer finishes. Triggering a dependent does not publish input bytes. Every path must reach its own `cudaGridDependencySynchronize` before touching producer data.

### Comment

[offline] In `src/ops/linear/nvfp4/shapes/n12288_k2048.cu` the small grid has **two paths**. CTAs 32 and above rotate the input. CTAs below 32 stream eight immutable weight vectors per lane, wait, then call `skinny_accumulate` in `bf16_skinny.cuh`. Its explicit `__ldg` asks the compiler for a read-only activation load. The empty inline assembly in `after_wait_restrict` did not enforce order at the final ptxas stage.

For T=8 in the saved Wave 8 server and scorer, the uniform branch at `0x0050` jumps to `0x08d0`. It skips the rotation wait at `0x0130` and its exit at `0x08c0`. The control path reads weights through parameter offset `0x388`, then loads the activation base at `0x380` into R122. The first `LDG.E.128.CONSTANT` through that base is at `0x0b90`. The control wait is at **`0x0e00`**. Waiting later cannot repair an already loaded register. Stale scratch, including a non-finite BF16 word, can enter either control dot and propagate through recurrence. This is a concrete ordering violation and a plausible mechanism for the observed failure. There is no live first-fault trace.

[offline] The joint call now requests `CoherentX=true` and reads the producer pointer with `__ldca`. It retains immutable `__ldcs` prefetch, lane ownership, FMA order and rounding. The rebuilt T=8 control wait is at `0x0a70` and the first coherent `LDG.E.128.STRONG.SM` at `0x0a90`. Other users keep their existing load selection. The separate 4-warp, one-row, preload-8 BF16 fallback had all activation loads after its own wait for T=1–8 in the pre-repair binaries.

| T | W8 early vectors / total per lane [offline] | W9 early vectors / total [offline] | Registers W8 → W9 [offline] | Blocks per SM W8 → W9 [E] |
|---:|---:|---:|---:|---:|
| 2 | 0 / 16 | 0 / 16 | 96 → 96 | 10 → 10 |
| 3 | 0 / 24 | 0 / 24 | 116 → 116 | 8 → 8 |
| 4 | 14 / 32 | 0 / 32 | 142 → 142 | 7 → 7 |
| 5 | 15 / 40 | 0 / 40 | 143 → 147 | 7 → 6 |
| 6 | 15 / 48 | 0 / 48 | 145 → 144 | 6 → 7 |
| 7 | 15 / 56 | 0 / 56 | 148 → 149 | 6 → 6 |
| 8 | 15 / 64 | 0 / 64 | 151 → 149 | 6 → 6 |

The table counts static vector load instructions in one control path. [E] Residency uses the in-tree CKT model with SM120 limits, CTA geometry and linked resources. The T=5 loss and T=6 gain have no measured time or energy interpretation. `tests/offline/gdn_order.sh` selects each exact symbol from each linked product. The AWK check follows the uniform branch target, clears the earlier wait, recognizes the eight weight loads, requires the full rotation and activation vector counts and rejects early, read-only or local accesses. A different compiler layout requires review. Both archived products reproduce the unfavorable counts. T=2 and 3 also had read-only loads even though none were early.

### Garde-fous

* **Selection.** `execution/gdn_control.h` defaults both switches to zero. `forward.cpp` requires a flat, non-tree verification, H=2,048, C=8,192, V=4,096, 32 value heads, an RHT16 NVFP4 parent and a BF16 control matrix. GGML, lossless and column-invariant routes are excluded. T=1 and T>16 always bypass this experiment. Plain NVFP4 GDN layers 12–27 also bypass it. The default verification route computes the existing parent and control projections separately.
* **Addresses.** Each column reads 2,048 BF16 activations. The BF16 weight has 64 independent rows. The A and B halves occupy indices 0–31 and 32–63 at stride 64. The 8,192 QKV outputs per column go into the current verification replay record. The 4,096 z outputs and 64 controls are separate Program allocations. The wrapper scopes a rotated BF16 matrix to this projection. Its consumer is enqueued before reuse. No graph points at temporary host storage.
* **T=2–8.** Each of 32 control CTAs has two warps. Row `2 × block + warp` covers each row once. Lane l loads eight BF16 elements for each chunk `l + 32i` with i=0…7. Eight ordered FP32 product additions per chunk precede the XOR reduction with offsets 16, 8, 4, 2 and 1. Lane zero stores a BF16 result. There is no shared-memory handoff in this path.
* **T=9–16.** Eight one-warp CTAs cover four row tiles and two token tiles of size 16×8. A single wait precedes both branches. Each of three stages has 16 weight and eight activation rows of 128 BF16 elements. Row parity comes from `lane >> 4`, vector start from `8 × (lane & 15)` with the row-dependent XOR swizzle. Every row receives all 16 vectors. Masked token vectors use an in-bounds dummy address and zero-byte source size for zero fill. Sixteen K tiles run with three initial commits, wait-group 2 while three groups remain, then wait-group 0. Warp barriers protect use and refill. Result j writes row `m + lane/4 + 8(j/2)` and column `t + 2(lane & 3) + (j & 1)` using integer division. Final stores require a valid column. No missing initialization or out-of-range tile was found.
* **RHT16 and the parent.** There are 128 groups per token, covered by 2T extra 64-thread CTAs or 4T extra 32-thread CTAs. Each group reads two BF16 vectors, negates on sign mask `0xB4D2`, applies FP32 butterflies at 1, 2, 4 and 8, scales by 1/4 and rounds to BF16. The control dot reads unrotated x. Packed parent scales and the inverse weight scale divisor stay in the existing A16 sliced-K projection. Its 8- and 16-column variants stage immutable weights before the wait and activation tiles after it.
* **Gates.** The joint kernel emits raw BF16 controls. The downstream recurrent path widens them. For u = a + dt it computes decay log `−exp(a_log) × softplus(u)`, using u above 20 and `log1p(exp(u))` otherwise, and update weight `sigmoid(b)`. No change to the BF16 boundary, exponentials, recurrence precision or non-finite handling masks a failure.

[offline] `astra_gdn_control_host` checks absent, disabled and enabled flags at T=0–17. At every width 1–16 it models complete [64,2048] dots with exactly representable dyadic BF16 data, independent FP64 sums, a signed Walsh matrix, poisoned stage reuse, masked fragments and unique writes. T=1 is an arithmetic reference only. Gate outputs are compared with stable double softplus and tanh forms around 20 and through ±128. Hardware MMA and dependency execution remain untested.

`tests/offline/test_gdn_pair.cpp` also compiles a real RMSNorm producer and an eager pass plus three graph replays per T=2–16. It changes the signs, poisons input, scratch and outputs, checks finiteness, all BF16 control dots, decoded parent samples and every output against composition. This oracle was **compiled only**. No additional residual or attention fusion was introduced. A wider fusion would need independent validation across every affected width, including T>16, with the original multi-stream residual, taps and two-term packing semantics.

### Transférabilité

On GB10 SM121a retain coherent activation reads after the actual dependency edge. Reinspect the generated code with the target toolchain and retune CTA count for 48 SMs and 1:1 FP32 accumulation throughput. On Strix Halo gfx1151 preserve the producer dependency and represented BF16 inputs, derive a native wave and LDS layout for WMMA, and test the HIP graph on that target. The CUDA SASS test applies to this pinned SM120a build only.

## 2. Release the GPU before host Clock admission

**Pourquoi.** On an SSD miss, the GPU needs the gathered immutable rows and transfer commands. Replacing a Clock entry only helps later lookups. Opus Wave 8 `f3422592` and `6d46017d` separated these deadlines and changed how direct reads are issued. [M] That package reached 138.97 tok/s on short prose and started in 15 s. It also trailed the warm Astra control on short C2 wall and server throughput. There was no matched single-factor measurement of either change.

**Comment.** The reader in `ngram_volume.cpp` sorts misses by physical block and first output position, gathers each block once, joins retained groups and checks errors. On successful gated directory reads it can return a noncopyable `NgramVolume::Admission` borrowing the row IDs and staged bytes for the current gather. The volume retains its sorted misses. The ticket also identifies the owner, generation and access class. No second payload, queue or worker is needed.

1. Prepare the device directory transaction and immutable source-to-destination commands. Read host hits and cold rows into the current pinned staging area.
2. Finish all reads, copies and joins. Publish the expected word with `publish_pinned_word`. The GPU can now read the bytes.
3. On the same reader call `finish_ple_admission`. Consume the ticket once, inserting the same rows with the existing scan or decode policy while the GPU can proceed. Both consumers read the same staging bytes.
4. Only then predict the next lead or warm the next prompt window. Join the reader before the owner can recycle staging or the miss list. Device tag publication still follows successful execution of the transfer transaction.

This order applies to ordinary gated decode, verification including the split and full paths, DFlash2 and gated prefill in `program_impl.h` and `dflash2_program.cpp`. Ungated reads, mapped slots, absent caches and resident tables do not require a deferred ticket.

**Garde-fous.** A failed demand publishes the existing safe fallback data to release a waiter, invalidates the failed transfer and propagates the error. It cannot admit bad rows. Reuse after another gather rejects the stale generation. An already consumed or foreign ticket cannot write the Clock. After publication an insertion error is a counted loss of an optional cache fill. It cannot retract a published word or invalidate already copied row bytes. The changed order can contend with the GPU for host memory bandwidth and delay the next prediction. It makes no promise that all insertion time is hidden.

The reader apportions elapsed admission time using the same cumulative first-consumer block counts as the gather. `read_ns` and, on decode, `decode_ns` still include the work. The gate's pre-publication read sample excludes deferred insertion. Do not equate reader time with GPU stall. A solo 16-head round normally prices logical misses. Paired work still observes elapsed I/O. Altered cache decisions or timing can affect the fast draft trajectory. Reproducible selection retains its separate eligibility rules.

**Transférabilité.** The publish-before-maintenance rule applies to immutable data on both UMA systems. On GB10, prefer the existing zero-staging or resident path where possible. On Strix, a deferred CPU copy can compete with the integrated GPU for the same LPDDR channels. With either UMA target, first determine whether a copy or an SSD tier is needed.

## 3. Dispatch each distinct disk group once

**Pourquoi.** A warm, short submit can cost less than waking an entire pool. A cold btrfs extent or checksum lookup can stall inside Linux AIO submission. The reader needs to distinguish those cases even when the anchor, first draft and selected tail have very different sizes.

**Comment.** `PleIssuePolicy` sees the count of distinct missing 4 KiB blocks after exclusions, independently for each issued group. It has no view of logits or proposed IDs. With the default automatic hybrid policy the decision is as follows.

| Condition in priority order | Issue path |
|---|---|
| Empty or one block | No work or the ordinary one-block path |
| Metadata pass still running, or at least 64 blocks | Shared pool of up to 16 direct `pread` workers |
| Small eligible group during backoff | Pool, consuming one credit |
| Warm 2–63 blocks otherwise | One native Linux AIO issuer using the existing ring |

A completed small submission taking **more than** 300 µs plus 40 µs per block arms the next 64 eligible small groups for the pool. Equality does not arm it. A late completion can rearm it, including a prediction that demand discards. Atomic compare-exchange prevents an old decrement from overwriting a rearm. Waiting to join an already issued group does not create another sample. The startup probe, a one-block read and large prefill batches consume no credits. The existing stock-seccomp direct I/O implementation needs no new system call permission.

**Comment on overlap.** The 4,883-offset metadata walk uses eight interleaved direct readers, one discarded 4 KiB page every 4 MiB on the pinned volume. It runs during startup on its own descriptor. A volume without this walk has no pending-walk penalty. `warm_ple_window` separately brings known future prompt rows into the host Clock. When allowed, the next committed anchor starts during proposal. After selection, `PLE_LEAD` uses the previous two tokens, left EOS padding if needed and the confirmed first solo draft. It excludes device and host hits and blocks already in the anchor. `PLE_CANDIDATE` can predict one future lead from a confident unused suffix or updated committed history. It receives no device reservation.

**Garde-fous.** A hint is usable only on the same volume with the same full sorted cold block set after exclusions. The reader extracts the requested row within the block. Busy or mismatched predictions can be bypassed or discarded. Failed candidates fall back to real demand. Retained bytes survive until the join. The remaining sorted offsets map back to their original output indices regardless of completion order. These rules also cover paired requests sharing a physical block. Prediction can waste SSD traffic and one cold submit can redirect good calls for too long. The thresholds are policy settings, without a new timing claim.

[offline] The SSD cache test exercises a held metadata walk, 0–65 block decisions, exact stall thresholds, rearm and recovery, a real 2+2+63 group gather, the 64-block pool boundary, forced modes, duplicate pages, a 3,072-row scan, displaced hints, stale and double admission, and failed reads. Synthetic elapsed values test the controller. They are not measurements of the production SSD.

**Transférabilité.** Refit the queue policy for the 20 heterogeneous Grace cores on GB10 and the actual host file system. For gfx1151, measure simultaneous CPU and GPU contention and native direct I/O costs first. The exact-page and single-owner rules carry across architectures. The worker count, cutover and stall constants do not.

## 4. Retained SM120a paths and scheduling

**Pourquoi.** [M] Each of the following three routes reached READY on its own in the Wave 8 bisect. Their combination with this reader still requires a device run. The profile keeps the following existing work.

* `QSA_QUERY` rounds the normalized, rotated query to BF16, computes the normalized H256 transform once and stores FP16 in the existing query allocation for the eligible split NVFP4 path. The shared K/V plane is reused only across the existing attention barriers. Preserve the BF16 boundary when comparing to a decoded KV oracle.
* `ROUTER_SCORE` and `ROUTER_SCORE_PAIR` retain the 256-expert FP32 MMA scores. The resident route computes the separate 257th shared BF16 dot in the top-eight warp. That scalar goes to the shared sigmoid, outside top-K. The 9–16 and above-128 cases have distinct dispatch plans. Pruning stays zero. Verify ties, ordered weights, counts and inverse entry IDs.
* `GDN_DIRECT_GROUP` puts the gated RMSNorm output in the K16 order required by two-term NVFP4 packing on eligible wide projections from T=52. Preserve both terms, BF16 rounding, scales and padding. It is independent of the experimental GDN input grid. Existing `GDN_PREFILL`, `TAP_RMS` and the C2 permutation word stay on.
* On eligible guarded solo calls, `DRAFT_TAIL` corrects the pooled confidence estimate only on reached ranks from the third draft through the first rejection. It probes the pooled choice periodically. `DRAFT_STABLE_IO` prices a full-miss column at 320,000 ns times the smoothed logical miss fraction. Neither prediction changes which tokens the verifier licenses. Pairs keep their own history, one-use repeat and row permutation.

**Garde-fous.** A passing warmup supplies no per-Op accuracy or energy result. Shortening a cut can increase the acceptance percentage while reducing accepted tokens per round. Keep per-rank counts, elapsed wall time and completed tokens. Compare the packed and rectangular schedules under the same prefix and cache conditions. The experimental ordering fix is inseparable from the opt-in grid. There is no switch to restore unsafe memory access.

**Transférabilité.** GB10 can reuse consumer-local score computation and a once-rounded query. Reprice the saved reads against UMA bandwidth and retune launches for SM121a. Strix can reuse logical permutations, calibrated prefix lengths and the exact cast boundaries. Its wave operations, block codec, LDS swizzle and register limits require a separate implementation.

## 5. What the two-lane needle flag actually tests

**Pourquoi.** [M] The warm Astra Wave 7 control scored 1/2 and Opus Wave 8 scored 0/2. Both recorded `no_cross_lane_bleed=false`. The archived driver `bench_qwen4_rtx.py::measure_c2_long` collects results in input order. For each lane it checks both presence of the own marker and absence of the other marker, then ANDs the two results for the flag. One omitted marker is enough to make it false. Both archives report 72,929 prompt tokens per lane and 1,024 total output tokens. They lack the individual presence bits needed to distinguish a miss from leakage.

**Comment.** In `dflash2_program.cpp` the long row comes first and physical row b maps to `active[shape.row(b)]`. Width, position, slot and history use the same mapping. Guarded proposals already exist in logical order. Their host draft rows are permuted and the graph reads a reversal word when packing IDs and applying either sparse law at its original pitch. An unguarded proposal is launched in physical order. The completion path returns results in logical order and maps accepted column counts back to the physical fold. A cancelled row contributes zero.

| State | Isolation mechanism | [offline] test and limit |
|---|---|---|
| KV and QSA | The Program publishes each lane's page table, with copy-on-write for shared prefixes. QSA chooses the sequence from the packed position and width, resolves the table row, uses position divided by 64 and the in-page remainder, and clips the tail. | The actual table planner and NVFP4 code and scale address helpers on disjoint even and odd leases cover positions 0–75,007 and both heads. This does not execute the allocator, QSA kernels or page restoration. |
| GDN | Live convolution and recurrent slots use the lane's initial slot. Verification records use the physical row and width. Only accepted columns are folded into those slots. | Real state-pool views for three layers, two slots, FP16 and FP32 recurrence, and narrowed replay planes preserve lane sentinels and poisoned short tails. The recurrence and device fold remain unexecuted. |
| PLE | A row ID is immutable within the volume. A shared lookup is valid. Hash history, commands, sequence width, convolution state and commit remain lane-specific. Lead and candidate prediction are solo-only. | Two synthetic 75,000-token histories with a shared prefix, EOS padding and alternating prompt chunks exercise the directory and real page gathers. At 72,929 and 75,000, widths 2–8 × 1–8 in both orders and reverse consumption check row IDs, bytes and cache hits. This is host emulation. |

**Garde-fous.** No alias was found in the covered mappings. The cause of the historical retrieval failures remains open. Run each lane alone and in both orders, with shared and distinct prefixes, fresh and reused KV pages, eager and captured execution, exact same artifacts and token budgets. Record only per-lane own and foreign booleans, lengths, stop reasons and first differing indices. Compare rectangular verification, ordered MoE and reproducible execution separately. A foreign match warrants state tracing. A missing own marker without a foreign match requires checking retrieval, truncation, prefix restoration and fast-path numerical divergence. Neither outcome alone establishes the cause.

**Transférabilité.** Reuse the two-dimensional pass criterion and lane permutation tests on GB10 and Strix. Validate real page allocation, cache reuse, replay and commit on each native memory system.

## GPU and host cache policy

The SSD profile uses `--ngram-residency volume --ngram-cache-mib 0`. Its two-way GPU directory covers 6,291,456 slots and 768 MiB of payload. The sparse host Clock reserves 832 MiB of payload, 853.125 MiB with metadata. These are configuration and layout values. Peak cgroup usage also depends on page faults, graph capture, model upload, thread stacks and workload history.

Decode and reused rows receive protection. Scans may replace probationary entries or bypass a protected set. Predictions reserve neither GPU tags nor host entries. Successful demand can populate both tiers. Device admission is transactional, while post-publication CPU caching is best effort.

## Reading a request's PLE line

* Per lane check `GPU + host + coalesced + SSD_rows = rows`. `SSD_reads` counts consumed blocks including joined anchors and leads. `pread_reads` and `split_aio_reads` describe subsets. `decode_reads` and `decode_ms` separate decode from prompt work. Shared pages belong to their first staged consumer.
* For a fully drained run sum `SSD_reads + warm_reads + ahead_issued − ahead_used + candidate_issued − candidate_used` over lanes. Add `SSD_warm_reads` once per volume after the metadata walk. `warm_reads` covers prompt lookahead. Check errors and separately account for abandonment across request boundaries.
* `SSD_aio_calls`, `SSD_aio_blocks` and `SSD_aio_stalls` are cumulative completed small hybrid submissions, including discarded hints. `SSD_admit_rows`, `SSD_admit_ms` and `SSD_admit_errors` are cumulative deferred work. Take differences between snapshots, or the final snapshot once. These are overlapping classifications of work already counted elsewhere. A completed insertion pass can include scan bypasses.
* `anchor_ms` measures worker time. `anchor_join_ms` and `lead_join_ms` measure exposed joins. `lead_reads` includes useful candidates. These intervals can overlap. Use the actual gate wait to evaluate overlap.
* The optional census reports `solo_depth`, `solo_reached` and `solo_reject` by rank. Only reached positions have labels. `io_saved` and `io_added` compare elapsed and logical prices. `rank_saved` and `rank_added` then isolate the rank adjustment on that same history. They count columns, with no counterfactual throughput implication.

## Ablations

Start a fresh process for each contrast. Prepend `INFERNIX_RTX_` to each short name. The table gives SSD defaults for eligible calls. Preserve the artifact, profile, temperature band, prefix budget and useful work. No live ablation was run here.

| Switch | Default | Contrast or guard |
|---|---|---|
| `GDN_CONTROL` | 0 | 1 opts into the repaired T=2–8 grid only, pending device validation. |
| `GDN_CONTROL_PAIR` | 0 | 1 extends an explicitly enabled main switch to T=9–16. Alone it does nothing. |
| `PLE_DEFER_ADMIT` | 1 | 0 restores inline host insertion before release. |
| `PLE_HYBRID` | 1 | 0 restores the prior automatic reader with eight-burst fallback and split AIO. |
| `PLE_POOL_MIN` | 64 | Hybrid pool boundary, integer 2–64. |
| `PLE_AIO_STALL_US` | 300 | Hybrid fixed threshold in µs, 50–100,000,000. The per-block increment stays 40 µs. |
| `PLE_PREAD_THREADS` | unset | Explicit 0 forces AIO, 8–16 force positional workers. Overrides automatic choice. |
| `PLE_SPLIT_AIO` | 1 | Only with the prior automatic policy. Splits 16–63 decode blocks across 2–4 issuers. |
| `PLE_WARM` / `PLE_LOOKAHEAD` | 1 / 1 | Independently disable metadata warming or the next prompt window. |
| `PLE_LEAD` / `PLE_CANDIDATE` | 1 / 1 | Turning lead off disables both. Turn only candidate off to keep confirmed leads. |
| `PLE_CENSUS` | 0 | Enable for diagnostics on both arms. |
| `DRAFT_TAIL` / `DRAFT_STABLE_IO` | 1 / 1 | Isolate pooled calibration or elapsed pricing. Keep `DRAFT_IO` and `DRAFT_GUARD` enabled. |
| `ROUTER_SCORE` / `ROUTER_SCORE_PAIR` | 1 / 1 | Disable the shared dot everywhere or just at 9–16 columns. |
| `QSA_QUERY` | 1 | 0 restores per-split query conversion. |
| `GDN_DIRECT_GROUP` | 1 | 0 restores the previous two-term output pack and lane exchange. |

Keep `PLE_AHEAD`, `PLE_PRIME`, `PLE_OVERLAP`, `PLE_GPU_PROTECT`, `PLE_HOST_PROTECT`, `PLE_SPARSE_CLOCK`, `CHAIN`, `PAIR_ADAPT`, `ROUND_GRAPH`, `REPEAT_DEPTH` and `DIRECT_LAW` fixed in the reader comparison. Keep `FUSE_ROUTE`, `VERIFY_PLAN`, `SCATTER_PACK`, `GDN_PREFILL`, `TAP_RMS`, `GDN_PACK`, `SHARED_PACK` and `PACK_TAIL` fixed when testing the control projection. `ORDERED_MOE=1` is a separate numerical diagnostic that changes traffic and rounding. Production checks, exact image identities and acceptance metrics are in the release record and `VERIFY_RTX.md`.
