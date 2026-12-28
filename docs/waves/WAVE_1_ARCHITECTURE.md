# Qwen4 on the RTX PRO 4000 SFF

This branch targets one discrete SM120a card at the existing 60 W setting. The deployed inputs remain the FastQ-RHT16 model, its NVFP4 PLE sidecar and the original DFlash2 companion. [The launch arguments](tests/offline/profile.sh) keep 163,840 shared NVFP4 KV tokens, two lanes, 1,536-token prefill, vision and the 4,096 MiB host prefix tier. The server and scorer use the public Engine. There is no conversion, expert pruning, lower-precision KV, new sampler mask or replacement head.

## How a request moves through the engine

1. **SSD reads.** The seed already sorted misses by 4 KiB block and supported Linux AIO. Each issuing thread can now reuse an `io_uring` with 64 private pages. Large calls split distinct blocks across up to eight issuers at depth 16 each. Completions carry the destination index. A short read or consumer failure drains outstanding reads before propagating the error. A failed setup retains the seed's direct AIO or `pread` route. There is no SQ polling or whole-volume mapping.
2. **Hot rows and overlap.** The SSD profile gives the four-way Clock cache a budget including row bytes, tags, reference bits and hands. A miss in the first wide chunk can run behind the GPU's layer gate. After the call is submitted and the helper has joined, the host gathers the next planned chunk while current GPU work runs. A lane publishes a complete buffer keyed by epoch, position and length. A failed speculative read retries at demand. Release drops the buffer. A pair's draft anchors share one gather, and verify gathers the remaining columns together. When auto changes the stride, the second anchor moves before any draft or padding writes.
3. **Prefill and verification.** Intermediate prompt calls keep the QSA, GDN and PLE updates and DFlash2 taps. They omit unused logits and, only when no consumer needs it, the last MLP. Scoring retains every residual. A ready, ungated, state-only 1,536-column call can replay its own slot's graph. Vision inputs, pending restore waits and unstable workspaces exclude capture. Short or gated calls can still execute eagerly.
4. **Decode.** Fixed-address uploads and proposal readback now live in the batch-specific graphs. One warp per active range copies controls and verification metadata, skipping prefill-sized gaps and the independently gated row payload. The DFlash2 pair policy computes all calibrated survival prefixes in one pass. Optional timing adaptation learns chain costs separately for C1, C2 and context bucket. It waits for four observations at each of two widths, keeps unseen costs and excludes reproducible, replay, tree and manual routes.
5. **Long context.** The QSA MMA score kernel maps one or two row fragments with a warp integer maximum and prefix. It preserves live lengths, empty tiles, the score calculation, selection and the NVFP4 codec. Wider groups keep the general scan. The existing scheduler rotates successful prefill units and compacts decode-ready lanes.

## Memory and power

| Resource | Bound or ownership |
|---|---|
| VRAM | Resident experts and the full shared KV reservation stay in place. The mixer releases scratch after its output, coefficients and taps are safe on the forward stream. MoE reuses that space. Two additional 1,536-token graph slots enter the reservation. |
| Vision | Only validated tower placements leave the permanent weight arena. File extents use the artifact's original bytes and scale metadata. Two GPU layer slots plus prelude and merger share the vision window. Extra leases respect the configured free floor and the 23,800 MiB card ceiling at admission. This snapshot cannot bound concurrent allocations or prove peak use. |
| Host | Up to 128 MiB of hot rows with metadata, 8 MiB of lookahead per lane, 4 MiB reserved for rings, and two 2 MiB plus alignment pinned buffers per active vision stream. The host ledger charges these alongside prefix storage. CUDA, executable pages, media, stacks and existing buffers also count against the 7,168 MiB cgroup. |
| Waits and bandwidth | Blocking stream scheduling, host-waited events, condition variables and blocking CQ waits avoid host polling on the changed paths. GPU-side PLE gates remain. Decode requests one eighth of device L2 for persistence, limited by hardware. Prefill releases the reservation. No clock or power limit changes. |

The CPU cache trades RAM and lookup work for fewer reads. Vision adds cold SSD transfers, prefill graphs add first-use capture cost, and blocking wakeups can cost latency. Measure each separately.

## Runtime switches

These process settings require `INFERNIX_SSD_ONLY_WEIGHTS=1`. Restart between arms. Each name below takes the prefix `INFERNIX_RTX_`. The first seven rows default to 1. Set the named switch to 0 for its control arm.

| Suffix | Effect at 0 |
|---|---|
| `URING`, `PLE_CACHE`, `PLE_AHEAD` | Select legacy direct reads, remove the hot set, or disable next-chunk reads independently. |
| `PAIR_ANCHOR`, `DFLASH_PREFIX` | Restage changed strides or evaluate each survival prefix separately. |
| `GRAPH_IO`, `FUSE_UPLOAD` | Keep transfers outside graphs or restore contiguous control uploads. |
| `PREFILL_BODY`, `PREFILL_GRAPH` | Restore intermediate readouts or disable the new graphs. Turning off the former also removes graph eligibility. |
| `WORKSPACE`, `SSD_VISION` | Restore additive arena sizing or the resident tower. Check memory before combining these. |
| `QSA_MAP`, `L2` | Use the general tile scan or the seed's L2 reservation. |
| `BLOCKING` | Restore the spin default. An explicit `INFERNIX_CUDA_SYNC` controls stream scheduling separately. |
| `DFLASH_ADAPT` | **Default 0** keeps production cost priors. Set to 1 only for a separate experiment. |

## Upstream review

The nine commits through `eec44a90` put the new VMM pool, tiered head, kernel repairs and confidence gates in **NemoChonk**. Qwen4 already has paged KV, calibrated proposals and pair verification. Device-resident experts leave no expert frames to exchange for elastic KV. The only commit in that range touching the Qwen4 model or its Engine constructor adds a token ban. No cherry-pick was appropriate. The production tree-disable switch selects chain verification independently of paired DFlash2. The supplied history does not establish why operators disabled trees.

The [verification guide](VERIFY_RTX.md) separates offline evidence from the live performance and parity gates.
