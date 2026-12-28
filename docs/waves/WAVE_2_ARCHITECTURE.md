# Astra Wave 2 on RTX PRO 4000 Blackwell SFF

This candidate extends Infernix `cdb0b6a` plus the supplied SM120 SSD seed. It keeps the public Engine, v3 binder, trained weights, tokenizer, Qwen4 math, NVFP4 KV, DFlash2 laws and serving protocols. The [fixed profile](tests/offline/profile.sh) uses two lanes, 163,840 shared tokens, 1,536-token prefill chunks, 4,096 MiB of host prefix storage, vision and the optimized proposal head. The image sets the production SSD, resident expert, no-pruning and flat DFlash2 defaults. See [live verification](VERIFY_RTX.md) for the three exact files.

## Cold start and memory

The seed reads weights with direct I/O. Routed experts stay resident. The Qwen4 loader partitions the pinned vision objects after validating complete group coverage. It retains geometry, physical file extents and actual multipliers, including the NVFP4 RG16 divisor. The model stores immutable descriptors. At encode time the Program streams the layer groups through two reusable, event-protected 2 MiB upload slots with 4 KiB alignment slack per slot. The final short file sector and split artifacts are supported. Encoding images pays for SSD and PCIe transfers on demand.

The forward arena holds residuals, injection coefficients and the next MLP input across the mixer boundary. After the mixer consumers and tap copies have been enqueued in stream order, MoE reuses the temporary storage. Planning takes the maximum of the concurrent PLE, GDN, QSA and MoE scratch requirements plus the surviving buffers. Lossless and GGML configurations keep their original arena policy. Intermediate eligible prefill chunks omit the unused output projection and the last MLP when no tap, scoring, state or streaming consumer requires it. Side effects up through the last mixer and required DFlash2 feature taps remain live.

| Allocation in the selected FP8 profile | Planned size or rule |
|---|---|
| GPU row payload | 512 MiB, 4,194,304 unmodified 128-byte rows per Program |
| Host four-way Clock | 512 MiB of payload plus 16 MiB tags, 4 MiB references and 1 MiB hands |
| Host shadow directory | 32 MiB for an 8-byte entry per GPU slot |
| Directory work lists and pinned prefill commands | Two 32-bit indices and one 8-byte command per possible row, charged separately |
| Decode and verify controls | 8 bytes per row in the existing pinned and device I/O layout, shared across lanes |
| Direct vision upload | Two slots per active stream, budgeted for both lanes |
| Graphs and vision | Planner reserves acceptance graphs. Temporary discrete vision leases respect 64 MiB free headroom and the 23,800 MiB ceiling in whole 2 MiB granules. |

These are allocation rules. Driver memory, graph executables, KV growth, the prefix pool, other working storage and concurrent image handoffs also affect peak usage. The 22,564 MiB measurement was for Wave 1. No Wave 2 peak has been measured.

## PLE data flow

1. The model hashes actual token windows. During a DFlash2 proposal it can warm missing anchors in the host Clock. When verification width is final it reconstructs the physical rows of both lanes, including padding. This avoids reusing a second lane's rows at the old stride.
2. The Program checks a CPU shadow of a direct-mapped VRAM table. The two tiers use different hashes. A completely hot decode or verify call reads tags and emits selectors without replacement-state writes, host row gathers, SSD reads, a device query or a pinned-word poll. The control upload still crosses PCIe.
3. On a mixed call, a slot has readers or one writer. Duplicate primary misses share one staged source. A conflicting row bypasses the slot for this call. The host Clock coalesces misses by 4 KiB block and uses the existing direct read path with reusable Linux AIO contexts. No `io_uring` setup or relaxed seccomp profile is required.
4. The [CUDA Op](src/ops/ple/ple.cu) reads an original 16-byte vector from device storage or compact pinned staging. The same registers feed an optional slot fill and the existing E4M3FN decoder. The represented BF16 scale multiplies the decoded value before a single BF16 rounding. There is no new quantizer. Only 128-byte E4M3 rows with 128-wide heads use this path.
5. Wide prefill computes hashes and prepares commands on the reader thread behind a bounded gate. On decode and verify, ready rows have a zero expected word. With disk misses and an available graph, the GPU can start earlier layers while the host produces the payload. A failed read releases the gate and discards the round. Reserved destinations remain invalid until successful submission and production. Subsequent consumers are ordered on the same stream.

Short eager prefill, forced tokens and causal scoring can read through the host tier directly. SSD scoring resolves automatic n-gram residency to volume and does not allocate the GPU tier. The cache holds immutable row bytes, never per-request KV, hidden state or speculative decisions. Debug counts include anchor prefetch work. Shared I/O counters are apportioned across lanes and are useful in aggregate.

## DFlash2 and wall time

A proposal still computes its trained block in one pass. The adaptive policy applies to auto-length, flat, two-row neural rounds on the SSD device-expert path with copy drafting off. Each request carries decayed accepted and verified draft counts through pause and resume. After four observations, a ratio below 0.35 limits that lane to two drafts, probing three every eighth observation. A ratio of at least 0.50 releases the limit. The other lane retains its own selector, context and policy limits.

A single prefix scan scores the candidate physical widths using upstream's batch-aware MoE or fixed verification cost. With a short lane the score uses harmonic mean progress to penalize additional time between its tokens. Otherwise it uses the usual sum. The target still runs a rectangle at the larger selected width. Shortening one lane alone does not remove all padding work. Acceptance and commit use the real extents. C1 pricing, manual widths, replay benchmarking, reproducible sampling and copy or tree policies bypass this adaptation.

The SSD graph path captures controls with plain decode and a single verify forward. The proposal captures its uploads and result transfer. Shape-specific full-head greedy and sampled acceptance graphs include configuration upload, the required argmax or law packing, acceptance and result download. Startup uses the same bodies as replay. Dynamic masks, mixed sampling and tree or compact cases keep the general acceptance path. The proposal result boundary for CPU policy and PLE, and the acceptance boundary before commit, remain. No host step is inserted between individual draft ranks. The seed's NVFP4, MoE and QSA arithmetic kernels were retained.

## Ablations

Set options before starting a fresh process. Keep `INFERNIX_DRAFT_EXPERT_PRUNE=0`, `--ngram-cache-mib 0` and the production KV, weights, prefix and lane settings fixed.

| Variable | Default and comparison |
|---|---|
| `INFERNIX_SSD_GPU_PLE_CACHE_MIB` | 512, range 0–1024. Zero selects host-only PLE. |
| `INFERNIX_SSD_PLE_CACHE_MIB` | 512, range 0–2048. Zero disables Clock. Payload rounds down to a power of two in slots, with a 65,536-slot minimum. |
| `INFERNIX_RTX_SSD_VISION` | 1. Zero restores resident vision. Check available VRAM before adding back the tower. |
| `INFERNIX_RTX_WORKSPACE` | 1. Zero restores additive scratch sizing. |
| `INFERNIX_RTX_PREFILL_BODY` | 1. Zero keeps intermediate logits. |
| `INFERNIX_RTX_ROUND_GRAPH` | 1. Zero restores external transfers, split verification and general acceptance. |
| `INFERNIX_RTX_PAIR_ADAPT` | 1. Zero restores upstream shared D-Cut. |
| `INFERNIX_DFLASH_PAIR_MAX_DRAFTS` | 8 configured, bounded by the seven neural ranks. Zero disables two-row neural drafts. |
| `INFERNIX_PAIR_DRAFT_COST` | Unset uses upstream MoE pricing. An explicit slope selects the upstream piecewise fixed model for two rows. |
| `INFERNIX_PAIR_WIDTH_COST` | Unset charges the whole rectangle with the same model. In an adaptive pair, an explicit value replaces the marginal price only beyond the shorter row. |

These defaults are candidate settings for a 60 W card. The [summary](FINAL_SUMMARY.md) separates offline evidence from the live gates needed to select them.
