# Astra Wave 4 on RTX PRO 4000 Blackwell SFF

The candidate runs Qwen4 35B A3B through the public Infernix Engine on one 60 W SM120a card with 24,467 MiB of GDDR7 ECC. The [profile](../../tests/offline/profile.sh) uses the original FastQ RHT16, PLE volume and DFlash2 artifacts, two lanes sharing 163,840 NVFP4 KV tokens, 1,536-token prefill, a 4,096 MiB host prefix budget, vision, resident W4A4 experts, zero pruning and the optimized proposal head. The scorer uses the same model with host-only PLE. The [release record](WAVE_4_FINAL_SUMMARY.md) separates historical measurements, offline checks and pending live qualification.

## 1. Select the verified prefix after seeing this proposal

**Pourquoi.** On the Wave 3 leaderboard, Astra (`9f980e40`) reached 466.69 tok/s in server C2 decode with 42 packed rounds and 174 columns avoided, yet only 168.74 tok/s wall. Opus (`d4cf6214`) reached 426.33 and 183.43. Short C1 acceptance was 49.6% against 60.9%, a deficit of 11.3 percentage points. On the 98,350-token test Astra accepted 269/687 drafts and Opus accepted 290/485. Astra offered 202 more drafts, about 42%, and accepted 21 fewer. Those totals imply 418 versus 195 unaccepted offers. They do not identify which tokens would have been accepted on a different trajectory.

The structural difference is visible in `ProgramImpl::chained_verify`. Wave 3 picked the target shape **before** the selector returned. `PairAcceptance::forecast` used three full initial rounds, 0.9 priors for conditional ranks, periodic probes and at least two paired drafts when available. It only learned through the first rejection, so later ranks could stay optimistic, and its rank history crossed C1 and C2. Even a low-confidence current block could trigger a long target run. The same `launch_proposal` path takes the anchor from `history.back()`, frontier from `state_tokens` and slot from the active lane. Committed target features advance the context ring by the licensed input count. Source inspection found no different chained position formula or stale-state write. A paired trace on the device is still needed to apportion the measured loss.

**Comment.** [The Program](../../src/models/qwen4_exp/program/dflash2_program.cpp) keeps the trained eight-column block including the anchor. All seven neural ranks still run. The change removes unwanted **target** columns and their PLE reads before hashing.

1. [`candidate_selector_path`](../../src/ops/candidate_selector/bf16/candidate_selector_path.cu) optionally returns a second FP32 plane, shape `[K,B,2]`. Only `blockIdx.y == 0` writes draws, their 16-way proposal laws and selected probabilities. The other walk follows its own greedy predecessors, selects the lowest rank at a tie and reports temperature-one softmax probabilities. The lattice route reuses the edges. The direct route computes scores in a second CTA. Choosing width from this independent walk avoids conditioning the sparse rejection law on the current sampled token. The added work and host rendezvous can cost throughput.
2. [`PleDraftPrice`](../../src/models/qwen4_exp/program/pair_width.h) maintains separate per-request C1 and C2 histories. Greedy priors are decile centers. Sampled priors are `0.45 + 0.05 × bin`. The calibration updates with weight 0.10 through the first rejected rank only. Nonfinite tails are excluded. For prefix length `k`, expected progress is `1 + Σ(j=1..k) Π(i=1..j) p_i`. Maximize progress divided by `1 + proposal + k × slope`. The defaults for (proposal, marginal column) are (0.10, 0.15) solo and (0.08, 0.12) paired. Keep at least one draft when available. A lane at its limit can be anchor-only beside a wider lane.
3. Per-lane physical read time per verified column is clamped at 2 ms and smoothed with weight 0.20 after the first sample. Divide by an assumed 8 ms step and cap the marginal surcharge at 0.18. After three rounds with decayed accepted/offered below 0.50, multiply the base slope by 1.20. Also cap at two drafts if smoothed row misses reach 40% or read time reaches 250 µs per column. Counters include anchor work and use the original lane's pre-round snapshot. These are explicit tuning priors. Shared block attribution is approximate.
4. Two successive rounds accepting at least six drafts each plus a decayed ratio of at least 0.80 let a lane take its entire allowance. A shorter acceptance clears that streak. If all relevant lanes qualify or have at most one draft available, the submission thread pipelines proposal, target and acceptance as in Wave 3. Otherwise it collects the current proposal once. A proven peer keeps its width. After departure of a peer the survivor immediately uses its own C1 allowance and history. No C2 limit follows it.
5. `VerifyShape::order` puts the longer prefix first. When a guarded choice changes order, [`speculative_swap_pair`](../../src/ops/kernel/speculative_round.cuh) swaps the two rows of K IDs and all K×16 candidate IDs and q values in one 256-thread CTA. The host swaps its drafts and confidence planes. Sampling controls, slots, histories, RoPE, pages, acceptance, cost deltas and partial commits use the corresponding permutation. Real widths (`W`, `S`) include anchors. Live target columns are `W + S`. Row two starts at `W` so records keep their stride.

| Drafts per lane | Target columns | Columns omitted versus two rows at the longer width |
|---|---:|---:|
| 2, 7 | 11 | 5 |
| 3, 7 | 12 | 4 |
| 2, 2 | 6 | 0 |
| 4, 7 | 13 | 3 |

[Graph capture](../../src/models/qwen4_exp/program/graph_set.cpp) already covers all 42 layouts, seven solo and 35 paired, including a short anchor-only row. Wave 4 reuses these, the 28 short-row commit keys and seven packed greedy keys. There is no graph family per ordering or confidence. Packed work includes dense and expert projections, GDN, QSA, PLE, identity logits and feature taps. Acceptance grids and some copies keep padded strides. The Engine still owns publication, cancellation, stopping and partial commit. It receives each licensed prefix in request order.

`INFERNIX_RTX_DRAFT_GUARD=0` restores the forecast. `INFERNIX_RTX_DRAFT_IO=0` isolates the surcharge and the expensive-lane cap. The packed route requires SSD mode, automatic flat DFlash2, device PLE and experts, round graphs, compatible GDN, NVFP4 KV and the full target head. Constraints, DRY, copy proposals, trees, a positive confidence floor, replay timing and reproducible sampling bypass adaptive chaining. Lossless execution does not speculate. I/O timing can vary on the ordinary fast route. No cross-run bit guarantee is inferred for sampled fast output.

**Transférabilité.** The independent selector signal, censored calibration, C1/C2 separation and exact row permutation can be tested on GB10 SM121a and Strix Halo gfx1151. Refit the step and per-column prices from bandwidth and concurrency on each UMA machine. A resident table has no NVMe surcharge. Reconsider the second walk against the cost of a CPU rendezvous on each platform.

## 2. Keep the known anchor in flight during selection

**Pourquoi.** Wave 3 prose request 11 logged 9,863 physical reads in 249 chained rounds and 500.36 ms attributed to the reader. A serial wait for disk before target submission would expose additional latency. Some reader time overlaps GPU computation. Only the device gate measures exposed waiting there.

**Comment.** [`PleReader::Round`](../../src/models/qwen4_exp/program/ple_reader.h) is a two-entry FIFO on one persistent worker. On a guarded round, `launch_proposal` can overlap `prepare_decode_ngram_rows` and `prefetch_ple_anchors` for the known anchors. Only device misses go to Clock. No speculative suffix is prefetched. Once width is known, the same worker processes the exact verified rows behind the primer. The host need not join the primer to submit verification. On pipelined rounds the worker waits on the proposal event itself. It is the sole owner of hash scratch, directory and volume for those tasks.

Commands and staging bytes precede publication of the pinned sequence word. A producer failure supplies safe zero data, releases the gate and rethrows after synchronization, discarding provisional fills. Unwinding drains an orphaned primer. The selected prefix can still contain rejected tokens. `INFERNIX_RTX_PLE_PRIME=0` disables early anchors in guarded rounds. Reading an anchor separately can split one coalesced batch, incur another lookup or increase queue time.

**Transférabilité.** GB10 and Strix can overlap known input work with the proposal while using a single owner for mutable staging. Skip a redundant CPU round trip when the GPU already addresses the data directly. Measure contention on the shared memory controller.

## 3. Keep decode demand across prompt scans

**Pourquoi.** The same request had 1,001 GPU and 544 host hits out of 11,408 accesses, about 13.5% combined. The preceding 51.2K scan had 796,864 lookups. Long prefills hit the GPU 99.52–99.93% of the time in Wave 3. Lookup count alone cannot show wholesale eviction of 6,291,456 slots. Two-way conflicts, rarely repeated contextual n-grams, previously unseen prompts and discarded draft tails all matter. Protect reuse and measure first touches separately. The Opus 768/1,024 MiB layout is a capacity reference.

**Comment.** [`PleAccess`](../../src/models/qwen4_exp/program/ple_access.h) classifies the original operation before filtering. The [Program](../../src/models/qwen4_exp/program/program_impl.h) sends prompt fills as `Scan` even with one miss. Decode and selected speculative prefixes are demand, including any subsequently rejected ranks. Neither tier stores request state.

- [`PleDirectory`](../../src/models/qwen4_exp/program/ple_directory.h) uses multiply-high indexing across 3,145,728 two-way sets. Bit 0 of each set byte holds the LRU victim, bits 1–2 hold the last demand way plus one, and bits 3–6 mark readers and writers. A scan can replace only an unprotected available way. Demand can replace either idle way. While reserved for a writer the 32-bit tag holds a compact staging index, disambiguated by the writer bit. A duplicate shares the pinned source. A third simultaneous conflict bypasses. `finish` publishes the real tag on success and invalidates an aborted write. Existing payloads stay immutable to in-flight readers.
- [`NgramVolume::read_rows` and `insert_cache_slot`](../../src/models/qwen4_exp/program/ngram_volume.cpp) reuse a bit in each four-way Clock reference byte for demand. Scan insertion skips demand if an unpinned probationary way exists. If all available ways are protected, Clock can reclaim one and admit a repeating scan. Demand uses ordinary second chances. Pins always win. Missing rows share 4 KiB direct reads under stock seccomp. Protection can reduce effective capacity for recurring prompt data.
- `PleDirectory::first_touches` marks staged row IDs once per Program after successful reads. This is an exact bitmap over volume rows. A repeated bypass or duplicate cannot count twice. The [runtime planner](../../src/runtime/engine/qwen4_exp_instance.cpp) charges both metadata and the optional bitmap. `INFERNIX_RTX_PLE_GPU_PROTECT`, `INFERNIX_RTX_PLE_HOST_PROTECT` and `INFERNIX_RTX_PLE_CENSUS` can each be disabled independently.

| Storage | Wave 3 | Wave 4 |
|---|---:|---:|
| GPU raw E4M3FN payload, 128 bytes per row | 768 MiB | 768 MiB |
| CPU shadow of GPU payload, excluding per-call work | 51 MiB | 27 MiB |
| Host payload | 768 MiB | 1,024 MiB, 8,388,608 slots |
| Host tags, reference bytes and hands | 31.5 MiB | 42 MiB |
| First-touch bitmap for 160,003,584 rows | 0 | 20,000,448 bytes, about 19.07 MiB |

The GPU directory still reserves per-call miss and touched indices plus pinned eight-byte commands. The prefix pool, graph executables, pinned staging, allocator, model, KV and lazy vision leases also contribute to peaks. Adding only these table deltas to the historical 6,452 MiB gives about 6,714 MiB, close to the 6,800 MiB cap. The previous 23,452 MiB VRAM peak leaves 198 MiB below the 23,650 MiB cap. Both require live verification.

**Transférabilité.** GB10 can protect demand in a single UMA cache and use the first-touch bitmap to decide whether to cache at all. Strix can use the same policy for a CPU-managed row table or page cache. Avoid duplicating entire payloads on shared DRAM. Measure contention and the space displaced by metadata.

### Reading a request's PLE line

- `GPU + host + coalesced + SSD_rows = rows` includes primer traffic. `coalesced` is reuse of a staged source. `SSD_reads` counts physical blocks, charged to the first consumer in the batch. `read_ms` apportions elapsed time by those blocks. Gate probes follow the first physical row, so lane timings can be asymmetric.
- `first_rows` and `decode_first` are distinct first directory touches in this Program, attributed to the first consumer. They exclude host-only priming. `decode_rows`, `decode_GPU` and `decode_host` count logical directory lookups. `prime_misses` counts unsuccessful host probes in separate anchor reads. `decode_reads` and `decode_ms` include those reads. A later host hit on a primed row can inflate the apparent logical hit rate. Report the all-access ratio for historical comparison, the direct ratio with priming off, and physical reads per generated token. Subtracting `prime_misses` from logical hits is a conservative diagnostic and can overcharge duplicates.
- `guarded` counts post-selector cuts and `chained` counts fully pipelined rounds. `k1_2` and `k6_7` count short and wide choices. `trimmed` counts available drafts omitted before verification, with no assumption that each would miss. `packed` counts unequal pairs seen by a request and `saved_cols` is its own omitted padding. Summing over both lanes counts each saved column once.

## 4. Small-batch SSD fanout experiment

**Pourquoi.** A single decode token has 16 PLE lookups. Many cold short bursts fall below the existing 64-block parallel threshold.

**Comment.** `INFERNIX_RTX_PLE_FANOUT=1` lets `NgramVolume::read_rows` split 8–63 distinct decode blocks across `min(8, ceil(blocks / 4))` existing reader rings. The same offsets, destinations, byte oracle and physical block counts apply. At 64 both arms use eight workers. No extra permanent pool is allocated. The [interleaved experiment](WAVE_4_FINAL_SUMMARY.md#ssd-reader-experiment) showed worse tails at several sizes and no conclusive win. **Default off.**

**Transférabilité.** Test the issue threshold on GB10's heterogeneous CPU or Strix's shared power budget only for genuinely nonresident reads. Worker wakeup and memory interference can outweigh the additional queue depth.

## 5. Fuse GDN convolution into prefill preparation

**Pourquoi.** Wave 3 reached 6,062.7 / 5,946.3 / 5,784.1 tok/s at short-to-medium lengths and 5,690.7 at 100K. It recorded 72.1 °C peak and 952 MHz median versus Opus at 78.9 °C and 930 MHz. Starts differed by 16 °C. These measurements motivate reducing transfers under 60 W without attributing the thermal difference solely to kernels. The composed GDN path materialized two 2,048-wide BF16 Q/K planes and immediately read them back.

**Comment.** [`Forward::gdn`](../../src/models/qwen4_exp/execution/forward.cpp) selects [`gated_delta_net_prefill_conv`](../../src/ops/linear_attention/gated_delta_net/gated_delta_net.cpp) for SSD, non-lossless single-row work outside verification, complete 16-token chunks at T ≥ 512, 16 Q/K heads and 32 V heads of dimension 128. `INFERNIX_RTX_GDN_PREFILL=0` selects composed convolution and prepare. Other shapes retain their existing route.

[`convolve_group`](../../src/ops/linear_attention/gated_delta_net/chunked/prepare.cu) feeds `prepare_group_kernel<true,Fp16Packet,true>`. One 256-thread CTA owns a Q/K head, its two V heads and 16 positions. Each thread carries three previous raw BF16 pairs and four tap weights through a sliding window. The 8,192 channels split 2,048/2,048/4,096. Explicit FP32 FMA order, SiLU and BF16 rounding precede normalization. The first 128 threads deposit Q/K in the swizzled shared tile. The other 128 write contiguous V for the recurrence. After a barrier the existing 16-lane normalization, arithmetic-policy packet conversion, products, controls and recurrence run. The last three raw projection columns replace history by an in-stream device copy only after all readers finish. The state and arithmetic policy remain explicit.

This removes 12 MiB of live Q/K intermediates and 24 MiB of logical store plus load per 1,536 tokens per GDN layer. Those counts do not measure GDDR7 traffic or arena peak. The barrier, repeated halo reads and the change from 62 to 64 registers can offset savings. Both fused variants have 16,896 shared bytes and zero stack/local bytes. The device oracle checks independent FP64 convolution and recurrence, represented BF16 boundaries, exact V and history, and output/state parity with composition.

**Transférabilité.** GB10 can try this producer/consumer fusion with 1:1 FP32 accumulation and 48-SM wave sizing. Strix can stage the represented Q/K tile in LDS and retune wave layout, barriers and state copies. Both need their own bank, register and numerical checks.

## 6. Widen pinned PLE commands and BF16 stores

**Pourquoi.** The hot long prompts in Wave 3 still consumed a command and expanded each 128-byte E4M3FN row to 256 bytes of BF16. At high cache hit rates this work repeats even without NVMe reads.

**Comment.** [`cached_embed_fp8_kernel<true,true>`](../../src/ops/ple/ple.cu) keeps the sequence gate, eight lanes per row, raw cache fill, stored scale and BF16 conversion. For 8-byte aligned pinned commands and 32-byte aligned output, `__ldcv(uint2)` loads source and fill together. On SM100+ a thread stores its 16 BF16 elements with `st.global.v8.b32`. Unaligned and device controls retain the original paths. `INFERNIX_RTX_PLE_VECTOR=0` restores scalar command loads. Linked SM120a SASS shows one `LDG.E.64.STRONG.SYS` replacing two 32-bit command loads, and one `STG.E.ENL2.256` replacing two 128-bit output stores, with the separate raw fill still present. Both pinned variants use 30 registers. The code moves the same represented bytes. Instruction width alone does not establish a bandwidth or energy gain.

**Transférabilité.** GB10 can verify native wide stores and the cheapest coherent control load on UMA. Strix needs an aligned HIP vector equivalent, a separate acquire/publication check and an ISA inspection. Do not copy PTX or assume the same transaction width.

## Ablations

Set process controls before startup. Change one at a time with the [matched protocol](../../VERIFY_RTX.md#matched-performance-comparison). All `INFERNIX_RTX_*` controls below are scoped to SSD mode.

| Control | Default and comparison |
|---|---|
| `INFERNIX_RTX_DRAFT_GUARD` / `INFERNIX_RTX_DRAFT_IO` | 1 / 1. Prior forecast or current confidence without the SSD premium and cap. |
| `INFERNIX_RTX_PLE_PRIME` / `INFERNIX_RTX_PLE_FANOUT` | 1 / 0. Guarded anchor overlap and experimental small-burst parallelism. |
| `INFERNIX_RTX_PLE_GPU_PROTECT` / `INFERNIX_RTX_PLE_HOST_PROTECT` / `INFERNIX_RTX_PLE_CENSUS` | 1 / 1 / 1. Independent replacement controls and first-touch accounting. |
| `INFERNIX_SSD_GPU_PLE_CACHE_MIB` / `INFERNIX_SSD_PLE_CACHE_MIB` | 768 / 1,024. Zero disables its tier. A nonzero host budget must fit at least 65,536 rows. Compare host 768 at fixed GPU 768. |
| `INFERNIX_RTX_GDN_PREFILL` / `INFERNIX_RTX_PLE_VECTOR` | 1 / 1. Composed GDN or original PLE command and store width when disabled. |
| `INFERNIX_RTX_CHAIN` / `INFERNIX_RTX_PAIR_ADAPT` / `INFERNIX_RTX_ROUND_GRAPH` | 1 / 1 / 1. Disable packed chaining altogether, bypass paired chaining, or disable round graph I/O. |
| `INFERNIX_DFLASH_DRAFT_COST` / `INFERNIX_PAIR_DRAFT_COST` / `INFERNIX_DFLASH_PAIR_PROPOSAL_COST` | 0.15 / 0.12 / 0.08. Freeze these priors for the main A/B. |
| `INFERNIX_RTX_FUSE_ROUTE` / `INFERNIX_RTX_FUSE_EMBED` / `INFERNIX_RTX_FUSE_PLE` | 1 / 1 / 1. Inherited resident MoE planning and inverse scatter, direct four-stream embedding, short verification PLE fusion. |
| `INFERNIX_RTX_PREFILL_GRAPH` / `INFERNIX_RTX_PREFILL_BODY` | 1 / 1. Per-slot state-only replay and skipping unused prefill outputs. Scoring and vision keep their separate routes. |
| `INFERNIX_RTX_SSD_VISION` / `INFERNIX_RTX_WORKSPACE` | 1 / 1. Preserve the lazy uploader and scoped arena for the main test. Disabling them can exceed the caps. |

The historical Wave 3 design is preserved in `docs/waves/WAVE_3_ARCHITECTURE.md`. The verbatim Wave 1–3 snapshots retain the original repository-root link context.
