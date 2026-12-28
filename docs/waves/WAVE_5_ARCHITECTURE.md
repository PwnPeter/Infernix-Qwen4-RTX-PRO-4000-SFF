# Astra Wave 5 on RTX PRO 4000 Blackwell SFF

The target is Qwen4 35B A3B FastQ RHT16 on a 60 W SM120a card with 24,467 MiB GDDR7 ECC. The comparison is Astra Wave 4 at `38751ca0`. This design describes an offline candidate built with CUDA 13.3.1. Only a thermally matched run can establish speed, energy, accuracy or server memory peaks. The release record is `FINAL_SUMMARY.md` and the live protocol is `VERIFY_RTX.md`.

## Operating point

The owner measured the software power limit active throughout prefill. At steady 60 W, sustaining more tokens per second requires fewer joules per token. SM leakage varies with temperature. At 70.8 °C peak and 967 MHz median, Wave 4 achieved 6,100.0 / 5,995.2 / 5,862.8 tok/s on the three cold prompts. A local load can hit cache. A global store can remain in L2. Instruction counts and logical bytes help select experiments but cannot predict clocks or physical GDDR7 traffic.

Keep `tests/offline/profile.sh` fixed. The selected text weights and routed experts reside on one GPU. Vision uploads by object. The external 20,480,462,848-byte PLE table serves immutable 128-byte rows. Use a shared 163,840-token NVFP4 KV pool, two lanes, a 1,536-token prefill chunk, a 4,096 MiB host prefix budget, vision, expert A4 and DFlash2 auto with at most seven drafts. Keep expert pruning off. No checkpoint conversion, precision demotion or new graph family is required.

The read-only Opus Wave 4 comparison matters for interpreting the target. Its 63.2% acceptance, 0.97 s vision and 6,620 MiB RAM accompanied 125.6 / 232.8 C1 and 178.7 wall C2. Astra reached 62.2%, 1.13 s, 6,962.8 MiB and 131.3 / 247.8 C1, 195.34 wall C2. Both used the same nominal PLE budgets. Opus calibrated from sampled confidence, synchronized for selection and omitted the seven solo chain graphs. Its vision path showed no corresponding optimization to port. The observations do not isolate graph memory, temperature or vision latency. Preserve solo pipelining and the independent greedy confidence plane.

## 1. Shorten live ranges at the original CTA floors

**Pourquoi** — Wave 4 had 11,535 linked resource records. 152 had a nonzero stack and 44 exceeded the checked-in allowances. All reported zero `LOCAL`. The stack field alone cannot identify traffic. Inspect each candidate with its exact stored symbol, require real instructions and count `LDL` and `STL`. Static dispatch inspection found no stack record on the pinned NVFP4 QSA, multi-column NVFP4, GDN, routed NVFP4 MoE, DFlash2, PLE or embedding routes. The four repairs cover other Qwen-family configurations. They cannot explain or predict a boost change for this artifact.

**Comment** — `src/ops/common/sm120_spills.cuh` selects only device code with `__CUDA_ARCH__ == 1200`. Compile with `-DINFERNIX_RTX_W4_SPILLS` for the original schedules. These choices do not depend on concurrent requests.

| Source under `src/ops/` | Original pressure and change | Arithmetic invariant |
|---|---|---|
| `qsa/qsa.cu`, `attention_kernel` and `scatter_head_sums` | For exact group 12, one stage, INT8-G64 or FP8 keys with NVFP4 values, keep four pairs of dots live. Loop over three panels. Panel p covers heads p, p+3, p+6, p+9. Keep both keys in registers. | The four lanes writing results stay 0, 8, 16, 24. Scatter at stride 3, preserving each head's eight FMAs, XOR order 16/8/4/2/1, softmax and ordered value fold. Other layouts have a single panel. |
| `resident_moe/resident_moe.cu`, `row_dot_pair<Q4>` in `gate_up_kernel` | Interleave gate and up before advancing to the next swizzled shared float4. Decode each signed nibble directly from the two 16-byte chunks. | Each accumulator consumes all 32 codes in its original order, then applies its own FP16 group scale in FP32 and the same warp reduction. Q2, Q8 and down stay on their original schedules. |
| `linear_swiglu/q8/q8_linear_swiglu_stream_pair.cu`, `q8_linear_swiglu_stream_pair_kernel` | Only K=2,560 and 16 columns prefetch nine of ten code chunks and all scales before the programmatic dependency wait. Load the last pair through a post-wait pointer. | Every 256-element chunk still contributes once. Preserve lane mapping, ascending K, FP32 accumulation, butterfly and BF16 output. This can trade weight lookahead for fewer reloads. |

Relaxing launch floors first removed the spills but cut the toolkit's static CTA ceilings from 2 to 1 for both QSA kernels, 5 to 4 for Q4 and 4 to 3 for Q8. Reject that approach. The selected schedules retain floors 2, 5 and 4 respectively. Device-linking the Q8 object at prefetch depths 0 through 10 produced stack sizes of 0, 8, 16, 8, 16, 8, 24, 24, 0, 0 and 16 bytes. Depth 10 is the Wave 4 control. Depth 9 retains the most lookahead among spill-free choices. These ceilings exclude dynamic shared memory. The QSA loop adds control flow. The independent CUDA oracles still need device execution.

**Transférabilité** — GB10 should retain its measured 48-SM schedules and FP32 accumulation. Recheck exact symbols before adapting a panel or prefetch distance. On Strix Halo gfx1151, test the same lifetimes against VGPR allocation, wave occupancy and scratch ISA. Keep reduction order and measure the cost of extra control flow.

## 2. Feed two-term NVFP4 directly from prefill epilogues

**Pourquoi** — Wave 4 already fused the GDN convolution and its preparation. The output norm and shared expert product still crossed a global BF16 temporary before the row-scaled quantizer. For 1,536 tokens, a write and reread of 4,096 or 512 BF16 elements per token are 24 MiB or 3 MiB per eligible layer invocation. Each fusion removes one launch. These are logical avoided transfers.

**Comment** — `src/ops/linear/nvfp4/nvfp4_dispatch.cpp` requires a supported two-term route, at least 256 columns, ordinary `BlockScaleK16M128x4` layout, valid scales and the fixed projection dimensions. Preserve column-invariant, lossless, scan, rotated and unsupported routes. Leave `INFERNIX_PREFILL_NVFP4_A4_TERMS` unset. Its one-term experiment is excluded from this comparison. The shared implementation in `nvfp4_a4_quantize.cuh` is `quantize_scaled_row`. The launches in `nvfp4_a4.cu` use the caller's existing workspace.

* **GDN** — `Forward::gdn` in `src/models/qwen4_exp/execution/forward.cpp` uses `linear_gated_rmsnorm_supported` on eligible prefill. `nvfp4_gdn_pair_quantize_kernel` assigns one 256-thread CTA per token. Each warp normalizes four whole 128-wide heads. `src/ops/common/rmsnorm_row.cuh` shares the standalone pair indexing, FP32 sum, warp reduction, lane-zero reciprocal square root, weight, SiLU or sigmoid and round-to-nearest BF16 cast. Each warp writes its own 512 values into an aligned shared row and synchronizes before reading its own K16 groups. The older eight-lane single-term reduction would change the summation order. Set `INFERNIX_RTX_GDN_PACK=0` for the composed path.
* **Shared expert** — `Forward::moe` retains the packed BF16 gate/up projection in a scoped arena. `linear_swiglu_down` accepts the contiguous [1,024,T] pair for an ordinary N=2,048, K=512 down projection. In `nvfp4_swiglu_pair_quantize_kernel`, two warps compute four BF16 pairs per thread with the standalone `src/ops/common/silu_mul_pair.cuh` helper. A CTA barrier makes the product visible. The first warp owns all 32 K16 groups. The existing stream handoff to routed experts stays in place. Set `INFERNIX_RTX_SHARED_PACK=0` for the two calls.

Both kernels compute the row maximum after BF16 rounding and reuse the existing row scale, first term, residual, E4M3 scale layout and scale-tail zeroing. The same tiled-128 `launch_nvfp4_a4_residual_tma_linear` consumes both planes. No new persistent device buffer is planned. The extra shared memory, barriers and possible change in occupancy are real costs. Extracting the common row quantizer changes register allocation in 19 original instantiations. Twelve increase by 1–32 registers per thread and seven decrease by 1–2. The largest increases occur at K=17,408. All retain their previous static CTA ceilings. These are compiler results, with no measured latency inference. `tests/offline/test_gdn_pair.cpp` uses independently decoded packed weights, FP64 reductions, represented BF16 inputs and intermediate casts, and exact whole-output comparison with composition at T=256, 257 and 1,536. The host profile also checks the 255/256 boundary and excluded policies.

**Transférabilité** — GB10 can test the same BF16 handoff in shared memory on its 1:1 FP32 Tensor Core path, with its own wave and L2 sizing. For gfx1151, port the producer and consumer together using LDS and the native codec. Verify the cast before reusing a product and inspect scratch, barriers and VGPR pressure before adopting it.

## 3. Issue cold anchors independently of selected drafts

**Pourquoi** — Wave 4 recorded a 99.94% GPU hit rate at 51.2K yet short prose still needed roughly 8,200–8,854 first-touch reads. The supplied range of 271–305 ms includes work already overlapped. The prior guarded primer and selected gather used a single FIFO worker. Late blocks could sit behind an outstanding primer. A fully pipelined proposal also had to finish before its anchors were read.

**Comment** — `ProgramImpl::chained_verify` in `src/models/qwen4_exp/program/dflash2_program.cpp` and `NgramVolume::{start_anchors,read_rows}` in `src/models/qwen4_exp/program/ngram_volume.cpp` implement a bounded fork and join.

1. Launch the proposal. The owner hashes only known frontiers from the committed histories, probes the GPU shadow and host Clock without inserting anything, sorts the cold 4 KiB offsets and removes duplicates. At most two lanes of 16 heads can start early. No draft suffix is guessed.
2. A persistent optional `PleReader` leases a kernel AIO context on the existing direct descriptor. Its first 32 aligned ring slots receive the reads. The next 32 retain stable copies indexed by request order, independent of completion order. This worker cannot publish GPU commands or mutate Clock, counters or the directory.
3. Guarded selection can use current confidence. In a pipelined round only the selected reader waits for `proposal_ready_`. Once widths are known, enqueue its work before staging disjoint RoPE and sampler controls. Prepare the final physical order, then merge sorted miss offsets with the early offsets. All consumers of a shared block reuse one read, even across a lane swap. Submit remaining blocks into the disjoint prefill ring. Use one issuer below 64 pending blocks and up to eight workers for 64 or more. Small-burst fanout is opt-in. The split path already has a compact offset map and skips the old scatter permutation.
4. Join only after issuing and gathering the independent work. Copy the early rows, fill Clock in sorted order once, then publish the pinned gate. The target can start independent work but cannot consume unready PLE. Both reader rounds drain on exceptions. A failed gather publishes safe commands to release the gate, rolls back the directory and propagates the error. The old serial primer is available with `INFERNIX_RTX_PLE_OVERLAP=0`. Disabling `INFERNIX_RTX_PLE_PRIME` disables early reads entirely.

This uses Linux native AIO on `O_DIRECT` under stock seccomp. The existing file implementation has a synchronous fallback. The stock AIO test requires genuine multiple-buffer issue. No new ring allocation or permissive seccomp profile is needed. There is one extra helper thread, a block copy and possible device queue contention. The CPU comparison in `FINAL_SUMMARY.md` includes slower maxima.

**Transférabilité** — On GB10 or Strix, use an early immutable request only when data really is nonresident. A resident UMA table should bypass disk and duplicate tiers. If storage remains involved, tune issuers against the Grace big.LITTLE topology or the Strix CPU and measure shared DRAM contention.

### Reading a request's PLE line

`ProgramImpl::charge_ple` attributes shared blocks to the first physical staged consumer. `GPU + host + coalesced + SSD_rows = rows`. `SSD_reads` counts blocks. `first_rows` and `decode_first` count distinct first directory touches over the Program lifetime. `decode_rows`, `decode_GPU` and `decode_host` describe logical decode accesses. The serial primer has its own `prime_misses` and can create hits on a second lookup. The split path counts each staged row once. Compare physical reads per generated token, including a no-primer control.

`anchor_reads` is a subset of physical reads. `anchor_ms` measures the early worker. `anchor_join_ms` measures time in the final join, already included in the selected gather's `read_ms` and `decode_ms`. These wall intervals overlap. Never add them. Per-lane elapsed times are apportioned by block counts. A GPU gate probe and Engine publication latency answer different questions.

## 4. Remove selected C2 synchronizations and sparse law copies

**Pourquoi** — 541.67 server decode tok/s and 195.34 wall tok/s have different denominators. A slow lane, prefill, launch gaps and publication can all affect wall time. Wave 4 already packed unequal rows. Waiting for the selector on every narrow pair and repacking two sampled planes still consumed a portion of the path.

**Comment** — Two independent controls isolate the changes.

* `INFERNIX_RTX_REPEAT_DEPTH` governs `PleDraftPrice::repeat` in `program/pair_width.h`. After two equal, finite, freshly priced and completely accepted prefixes, C2 can reuse that depth once if the current extent fits it. Any lane requiring current confidence forces fresh selection for the pair. A prediction cannot finance the next prediction. A rejection, invalid confidence or depth change resets the streak. Wide pipelining remains independent. Each lane maintains separate C1 and C2 evidence. The selector still emits every candidate. A forecast only limits the verified prefix.
* `INFERNIX_RTX_DIRECT_LAW` governs `dflash2_accept_body`. `speculative_accept_sparse_drafts` now validates contiguous candidate IDs and probabilities [16,R,B] with K ≤ R ≤ 63, where K is the verifier's physical draft width. `speculative_sampling_group_finalize_kernel` in `src/ops/kernel/speculative_round.cuh` passes R directly to `speculative_sparse_warp_accept` and `speculative_sparse_warp_block_accept`. Each probability lookup addresses row b, rank j at `16 × (bR + j)`. Drafts use K and output rows use K+1. Compact tree chains pass R=K. Shifting both pointers before finalization instead raised both tokenwise kernels from 64 to 72 registers and reduced the modeled block ceiling from four to three. Addressing at the lookup restores four. A shortened sampled pair avoids two device-to-device 2D copies. A post-selector permutation still swaps the entire law with its draw. The comparison arm repacks both planes. Tokenwise and block verification keep the same RNG and acceptance math.

The chain still requires automatic DFlash2, graph I/O, device PLE, NVFP4 KV and eligible flat lanes. Constraints, replay, tree paths, DRY and frozen round costs keep their exclusions. The final synchronization for licensed prefixes, partial commits and cancellation remains. Positions, lane identity and entropy follow the physical permutation back to request order. The confidence walk is independent of the current sampled draw. Fast sampled trajectories can change with width. Reproducible requests bypass the timing-based selector. Scoring never uses drafting.

`guarded` counts post-selector cuts and `chained` counts pipelined rounds. `repeated` counts the subset that actually reused a cut for this lane. `k1_2`, `k6_7` and `trimmed` describe draft widths. Sum `saved_cols` across both lanes once. A 7+2 pair runs 11 target columns including anchors and omits five padding columns.

**Transférabilité** — The stride identity and single-use forecast can be shared by CUDA and HIP. Fit a separate draft cost and acceptance history on each GPU. A UMA machine can still benefit from fewer synchronization points and copies. Retain the joint permutation, current budget check and post-verification commit barrier.

## 5. Bound prefaulted host memory

**Pourquoi** — The previous 6,962.8 MiB peak left 205.2 MiB under the 7,168 MiB cgroup limit. Reaching 6,650 MiB needs a reduction of 312.8 MiB. A 768 MiB host payload would save just 266.5 MiB including metadata. The 51K hit rate cannot predict reuse after a long, unrelated scan.

**Comment** — `src/core/ssd_weights.h` sets `kSsdPleCacheDefaultMib` to 640. `NgramVolume::host_bytes` and the real allocator account for 128 bytes of row data, a four-byte tag, a reference byte and one hand per four slots. Whole four-way sets retain the full non-power-of-two budget. The 1,024 MiB control has 8,388,608 slots and 42 MiB metadata. The candidate has 5,242,880 slots and 26.25 MiB metadata. This saves **399.75 MiB** of prefaulted storage. Keep the 768 MiB GPU payload, 27 MiB shadow, first-touch bitmap and demand protection. Eviction can increase physical reads. The fallback always fetches the same stored bytes. The cap applies to the whole process including graph capture, vision and thread pages.

**Transférabilité** — Count metadata and touched pages on both UMA systems. GB10 and gfx1151 share DRAM between host and device. Avoid a redundant CPU copy of an already resident table. Select capacity from measured reuse distance and total resident pressure.

## Ablations

Start a fresh process for each setting. The packaged `INFERNIX_SSD_ONLY_WEIGHTS=1` enables the RTX controls. Keep the original Wave 4 image as the full baseline. The switches below isolate mechanisms inside Wave 5.

| Control | Candidate | Comparison |
|---|---:|---|
| CUDA compile definition `INFERNIX_RTX_W4_SPILLS` | absent | Define for original register schedules |
| `INFERNIX_RTX_GDN_PACK` / `INFERNIX_RTX_SHARED_PACK` | 1 / 1 | Set either to 0 for its composed epilogue |
| `INFERNIX_RTX_PLE_OVERLAP` / `INFERNIX_RTX_PLE_PRIME` | 1 / 1 | First disable split issue, then test without priming |
| `INFERNIX_RTX_REPEAT_DEPTH` / `INFERNIX_RTX_DIRECT_LAW` | 1 / 1 | Set either to 0 for fresh pricing or tight copies |
| `INFERNIX_SSD_GPU_PLE_CACHE_MIB` / `INFERNIX_SSD_PLE_CACHE_MIB` | 768 / 640 | Fix GPU capacity and compare host 1,024, 768 and 640 MiB |
| `INFERNIX_RTX_PLE_GPU_PROTECT` / `INFERNIX_RTX_PLE_HOST_PROTECT` / `INFERNIX_RTX_PLE_CENSUS` | 1 / 1 / 1 | Isolate replacement or first-touch accounting |
| `INFERNIX_RTX_PLE_FANOUT` | 0 | Separate small-burst experiment only |
| `INFERNIX_RTX_DRAFT_GUARD` / `INFERNIX_RTX_DRAFT_IO` | 1 / 1 | Prior forecast or current confidence without the SSD premium |
| `INFERNIX_RTX_CHAIN` / `INFERNIX_RTX_PAIR_ADAPT` / `INFERNIX_RTX_ROUND_GRAPH` | 1 / 1 / 1 | Disable chaining, paired adaptation or graph I/O separately |
| `INFERNIX_RTX_GDN_PREFILL` / `INFERNIX_RTX_PLE_VECTOR` | 1 / 1 | Hold Wave 4 preparation and wide PLE stores fixed |

Keep the earlier resident MoE, four-stream embedding, short verification PLE, prefill graphs, streamed vision and scoped workspace policies fixed. Test packing, selector and I/O controls one at a time before attributing any end-to-end change.
