# Astra Wave 3 on RTX PRO 4000 Blackwell SFF

The [production profile](tests/offline/profile.sh) uses the Qwen4 35B A3B FastQ RHT16, PLE and DFlash2 artifacts through Infernix's public Engine. It fixes two lanes, 163,840 shared NVFP4 KV tokens, 1,536-token prefill, vision, 4,096 MiB host prefix storage, resident W4A4 experts, zero expert pruning and the optimized proposal head. The image selects SSD mode and flat DFlash2. The work targets the owner's 60 W discrete SM120a deployment. [Measurements and qualification](FINAL_SUMMARY.md) distinguish the Wave 2 observations from the new candidate.

## A packed round

The drafter predicts a block in one pass. Its trained width is eight **including the anchor**. The longest possible prefix has seven drafts. For example, two drafts alongside seven require 3 + 8 = 11 target columns. Wave 2 evaluated 16. The five omitted columns have no target projections, expert work, attention, logits or DFlash2 context projection.

1. [PairAcceptance](src/models/qwen4_exp/program/pair_width.h) chooses a length per request from completed rounds, bounded by the Engine's remaining allowance. It learns conditional acceptance only through the first rejection, with three initial observations and periodic probes. After four paired observations, a decayed ratio below 0.35 limits a struggling lane to two drafts, probing three every eighth round. A ratio of 0.50 releases the limit. The first solo round after a pair requests the full available block, even for the short lane.
2. The [Program](src/models/qwen4_exp/program/dflash2_program.cpp) orders the longer row first. With width W and second-row width S, each including the anchor, active columns occupy a single interval of length W + S. S = 0 denotes C1. Slots, page tables, RoPE axes, sampling configurations and penalty histories follow this permutation. The second row still starts at W, so the existing per-layer commit records retain their stride.
3. The proposal graph produces IDs and sampling laws. A device kernel packs the prefix IDs, positions and draft inputs directly from those IDs. A persistent reader waits on a CUDA event for its own host copy, computes the PLE hashes and publishes pinned commands and cold data behind a sequence word. The submission thread queues verification and device acceptance on the same stream without waiting for proposal results. The GPU can still wait at PLE when the reader falls behind.
4. [Forward](src/models/qwen4_exp/execution/forward.cpp) uses the live column count for dense and expert projections, GDN convolution and recurrence, PLE, joint QSA, feature taps and the identity-ordered text head. A short final row ends at its own last key. GDN and PLE write speculative records without advancing live state. QSA appends through the physical page tables and commits tails only for licensed columns.
5. Greedy or sparse rejection sampling uses the real extents. Mixed greedy/sampled pairs compute greedy targets over live logits. Some scratch, candidate copies and acceptance grids retain the original stride. Inactive sampling columns return before reading logits. The fixed proposal block still computes all ranks.
6. One final stream synchronization delivers the licensed prefixes to the Engine in request order. The Engine owns cancellation, stop conditions, failures and partial commit. Commit counts are permuted back to device order before folding state and materializing drafter KV. The next decode sees the surviving lane immediately. There is no autonomous multi-round loop across this publication boundary.

The chain requires automatic flat DFlash2, device PLE, device experts, NVFP4 KV, supported GDN dimensions, graph replay and the full target head. Constraints, DRY, copy proposals, trees, a positive draft confidence floor, replay timing and reproducible sampling retain the general route. Its rectangular path can still process padding. The lossless route does not speculate.

## Work at 60 W

Wave 2 reported power limiting in every sampled prefill interval and 82.6% of C2 decode intervals. The objective is fewer operations, transfers and launches per useful token. Clock, energy and throughput effects need measurement.

- A vectorized BF16 embedding gather writes four HC streams directly at hidden size 2,048. Multimodal input retains its replacement path.
- At verification widths through eight, one PLE CTA owns a stream, row and dilation phase. It fuses gate, normalization, causal convolution, residual add and optional next RMS normalization. The normalized BF16 record is still written for commit. Each thread owns eight channels and reads earlier taps from its own records or the original history. A 256-thread bound applies only to this geometry.
- For small MoE dispatch, the CTA covers the expert count including any shared job, all scatter entries and one warp per column. It uses 256, 512 or 1,024 threads and eight keys per lane for up to 256 experts. For wide unmasked calls the selector accumulates counts while IDs are in registers. A single resident 35B A4 pass can also build the expert records, wide tiles and narrow jobs in the scan, and the inverse entry map during scatter. Other sources retain their normal preparation.
- QSA uses one packed batch across projection, normalization, rotary, KV write, index selection and gated attention. The existing NVFP4 projection, fused prepare and sigmoid epilogue arithmetic remain in use. The composed append fallback issues separate short writes. No checkpoint conversion, extra quantization, replacement MMA implementation or new activation approximation was introduced.
- Full state-only 1,536-token prefill chunks with stable backing storage may replay a graph per physical slot. The GDN state address depends on the slot. Temporary arena loans, pending waits, vision, layer walks, streaming experts and scoring bypass this capture. The existing on-demand vision upload and scoped forward arena remain. Captured graph definitions are released once the executable is instantiated.

## Cache ownership and accounting

The [two-way directory](src/models/qwen4_exp/program/ple_directory.h) belongs to one Program. Multiply-high indexing uses the entire non-power-of-two budget. CPU metadata selects the less recently used way. A slot can have readers or one writer. Duplicate reserved misses share staging, and a third conflicting miss bypasses an occupied set. An aborted writer leaves an invalid tag. Stream order protects the original 128-byte E4M3FN payload. The GPU fills the slot and decodes the same bytes with the represented scale and BF16 boundary.

The four-way host Clock has a separate hash and uses complete sets. It coalesces missing rows into 4 KiB direct reads under stock seccomp. Prefill and chained verification can overlap this work with the target. Failure releases the gate and discards the result. SSD causal scoring uses the host tier only. Neither tier contains request state.

| Allocation | Default and cost |
|---|---|
| GPU PLE payload | 768 MiB, 6,291,456 slots in 3,145,728 sets |
| Host directory for GPU rows | 48 MiB tags and reservation indices plus 3 MiB replacement state |
| Host Clock | 768 MiB payload plus 24 MiB tags, 6 MiB references and 1.5 MiB hands |
| Transfer storage | Two 32-bit work indices and one pinned 8-byte command per possible row, plus existing I/O storage |
| Graph planning | Up to 42 chain, 28 short-row commit, seven packed greedy and two full-prefill executables beyond the previous families. The ledger prices each at 4 MiB. |
| Vision | Two reusable 2 MiB upload slots with alignment slack per active stream. Discrete temporary leases use 2 MiB granules, 64 MiB free headroom and the 23,650 MiB ceiling. |

These are allocation rules. Peak usage includes the driver, executable storage, prefix pool, KV pages, concurrent vision and transient buffers. The vision lease ceiling alone cannot bound the process. See the [resource gates](VERIFY_RTX.md#quality-and-resource-gates).

### Reading a request's PLE line

SSD mode emits an Info line on release. The denominator is all row lookups including any anchor prefetch. `GPU`, `host`, `coalesced` and `SSD_rows` partition those lookups. A coalesced lookup reused a staged source. `SSD_reads` counts physical blocks, charged to the first consumer of each block in a read batch. `read_ms` apportions shared time. The gate wait probe belongs to the first physical row, so per-lane wait time is asymmetric. `chained` counts chained rounds, `packed` counts unequal pairs seen by that request, and `saved_cols` counts columns omitted on its own row. Summing saved columns across both requests counts each omitted column once.

## Ablations

Start a fresh process for each change. Keep the artifacts, prefix budget, vision, zero pruning and `--ngram-cache-mib 0` fixed.

| Variable | Default and effect |
|---|---|
| `INFERNIX_SSD_GPU_PLE_CACHE_MIB` | 768, range 0–1024. Zero disables the device tier and dependent chaining. |
| `INFERNIX_SSD_PLE_CACHE_MIB` | 768, range 0–2048. Zero disables Clock. A nonzero budget must fit at least 65,536 rows. |
| `INFERNIX_RTX_CHAIN` | 1. Zero uses the previous host selection and rectangular verification. |
| `INFERNIX_RTX_PAIR_ADAPT` | 1. Zero bypasses paired chaining and uses shared D-Cut. |
| `INFERNIX_RTX_ROUND_GRAPH` | 1. Zero also bypasses the chain and graph I/O. |
| `INFERNIX_DFLASH_PAIR_MAX_DRAFTS` | Configured 8, bounded to seven trained ranks. Zero disables paired neural drafts. |
| `INFERNIX_DFLASH_DRAFT_COST`, `INFERNIX_PAIR_DRAFT_COST` | 0.15 solo and 0.12 paired marginal cost. The previous `INFERNIX_PAIR_WIDTH_COST` affects rectangular selection only. |
| `INFERNIX_RTX_FUSE_ROUTE`, `INFERNIX_RTX_FUSE_EMBED`, `INFERNIX_RTX_FUSE_PLE` | Each defaults to 1. Set one to zero to isolate its CUDA changes. |
| `INFERNIX_RTX_PREFILL_GRAPH`, `INFERNIX_RTX_PREFILL_BODY` | Each defaults to 1. Disable graph replay separately from skipping unused prefill outputs. |
| `INFERNIX_RTX_SSD_VISION`, `INFERNIX_RTX_WORKSPACE` | Both 1. Restoring eager vision or additive scratch can exceed the memory limits. |
