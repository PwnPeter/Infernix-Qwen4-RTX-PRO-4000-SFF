# Astra Wave 8 · Qwen4 execution on the 60 W RTX PRO 4000 SFF

**Scope.** The product revision is `5842c80fa95ab184c9e2cfaac2f9e64ec359ceb0` on `wave8-astra`. The control is Astra Wave 7, checkpoint `b4c69233`. The companion `WAVE_8_FINAL_SUMMARY.md` records the package, offline results and outstanding gates. At the repository root these two records are mirrored as `ARCHITECTURE.md` and `FINAL_SUMMARY.md`. `VERIFY_RTX.md` is the active test procedure.

[M] marks earlier live measurements. [E] marks estimates, including offline capacity models. This wave ran no GPU code. All timings below are historical. The new paths are candidates for the reserved live comparison.

## Boundaries and data ownership

The profile uses the unchanged 35B A3B FastQ-RHT16 v3 container, external PLE table and DFlash2 artifact. Both packaged tools still use the public Engine. The owner selects two lanes, a shared 163,840-token NVFP4 KV pool, 1,536-column prefill, a 4,096 MiB host prefix budget, vision and W4A4 routed experts. Draft pruning stays at zero. No format, sampler, HTTP schema or new checkpoint registration is involved.

The recipe matters. QSA, hyper-connection mixers and the output head use Q8. GDN input projections in layers 12 through 27 use ordinary NVFP4. Other GDN input layers use RHT16. GDN output and the shared expert use ordinary NVFP4. Fast dense two-term packing is already available on wide calls. Narrow verification still needs the A16 input and raw replay columns. Replacing those operands with a single A4 approximation would change the computation. A residual in this model also feeds four streams, mixers and DFlash2 taps. There is no single flat residual-to-A4 handoff across those consumers.

The Program owns all speculative histories, directories, staging rings and graph inputs. Ops own the checked CUDA routes. The model selects them from native parameters. All Wave 8 switches are gated by `INFERNIX_SSD_ONLY_WEIGHTS=1`. The existing shape, graph, pruning, precision, placement and lossless constraints remain in force. Exactness of the changed device paths still needs the compiled oracles.

## 1. Warm the file system at volume open

**Pourquoi** — [M] Opus Wave 7 traced a cold direct-read cliff to btrfs extent and checksum lookups inside `io_submit`. Bypassing the data page cache does not bypass that work. Its run reported 4,883 reads in 154.2 ms and 16 s to readiness. The first Astra arm took 31 s to ready under different storage and thermal conditions. These runs cannot separate weight loading, file-system warmth and CPU contention.

**Comment** — Adapted from Opus `4fbe7369` and `7afa7ed7`. In `src/models/qwen4_exp/program/ngram_volume.cpp` the validated nonresident volume creates one `MetadataWarm` on an independent read-only direct descriptor. Worker i reads 4 KiB at `header + (i + 8j) × 4 MiB` while the offset is inside the payload. Eight interleaved walks cover 4,883 offsets for the pinned 20,480,462,848-byte file. Each worker discards its aligned page. Opening the volume never waits on completion. This runs alongside startup and complements the existing prompt-window lookahead.

**Garde-fous** — Heap ownership keeps the workers' address stable through a move. Stop requests and joins precede descriptor destruction, including partial construction. Thread or descriptor exhaustion can suppress the pass. Short reads and exceptions stop the affected walk. A real request still performs its own authoritative lookup. The pass touches no Clock entry, GPU tag, verification gate or model parameter. Eight stacks, one descriptor and extra SSD traffic can compete with startup. The absence of a readiness barrier is a code property. A zero change in boot time remains unverified.

**Transférabilité** — GB10 SM121a can keep a table resident in its 128 GiB unified pool when capacity permits. Use this pass only for genuinely file-backed work and tune concurrency for Grace. On Strix Halo gfx1151 check the actual file system and UMA pressure before enabling sparse reads. Neither target needs the eight-way policy for a resident table.

## 2. Price solo draft length by reached rank

**Pourquoi** — [M] The timetable case lost 153 offered drafts on Astra Wave 7 versus 97 on the Wave 5 control. Only 2 of its 118 rounds bypassed current confidence. Most of the excess therefore involves guarded work. A probability decile can contain both a reliable early rank and a bad late rank. Also, six accepted drafts followed by one rejection can repeatedly qualify for blind seven-draft verification. The existing GPU selector already exports an independent greedy confidence plane.

**Comment** — `pair_width.h` keeps the existing pooled calibration and a solo residual per rank. On a completed verification, for zero-based ranks j ≥ 2 with finite confidence through the first rejection, update `error[j] ← 0.8 error[j] + 0.2 (pooled[j] − accepted[j])` before updating the pooled bins. Unreached ranks receive no label. When any eligible rank exceeds 0.25 overprediction, discount only the excess and credit underestimated ranks by at most 0.10 beyond a 0.05 dead band. Clamp each probability to [0,1]. Score each prefix by one plus the sum of cumulative acceptance probabilities divided by one plus proposal cost and priced column cost. Use the pooled comparison every eighth round. A persistently overpriced seventh rank also blocks the blind pipeline. The first two ranks have no correction.

**Garde-fous** — Only the solo SSD history learns these residuals. Request admission resets the state and Replay restores it. A rank can recover as observations improve. An unadjusted probe does not force the longest cut. A bad estimate can keep a useful tail short, so compare accepted drafts per round and total time alongside acceptance percentage. The verifier still decides what may commit. No temperature, logits, proposal draw, probability, target correction, RNG stream or acceptance threshold is edited. The C2 price, one-use repeat and row permutation stay separate. The fast path can follow a different trajectory after a different cut.

**Transférabilité** — Both GB10 and Strix can learn conditional survival from reached ranks. Fit the proposal and column costs separately for SM121a bandwidth and gfx1151 batch shapes. Strix's confidence-gated work suggests measuring useful columns per launch. Do not copy the decile residual thresholds without a replay comparison.

### Price logical misses separately from elapsed I/O

**Pourquoi** — [M] Timetable took 136.789 ms of decode reads on Astra Wave 7 versus 87.778 ms on the Wave 5 control. A preempted reader or an already completed prediction changes measured latency even when a selector asks for the same rows.

**Comment** — On solo 16-head SSD calls, `DRAFT_STABLE_IO` uses 320,000 ns times the smoothed logical miss fraction per column. That is a policy budget of 20 µs per head at full demand, normalized to the existing 8 ms step. The numerator excludes device hits, host hits and coalesced rows. Weak rounds retain the two-draft cap at a miss fraction of at least 0.40. The actual elapsed samples remain available to the old policy and the census.

**Garde-fous** — This removes one source of timing sensitivity. Cache contents can still change costs. An unusually slow SSD can make fixed pricing optimistic. The `DRAFT_IO` master still removes the premium. The rule does not override `--reproducible` or the verifier.

**Transférabilité** — On GB10 or Strix with resident PLE, omit the SSD price. For tiered storage remeasure service cost, concurrency and cache pressure on the actual CPU and file system.

## 3. Start the first verified draft before the full window

**Pourquoi** — [M] Astra Wave 7 already covered the committed anchor during proposal. On prose-clock the total exposed anchor join was only about 0.041 ms. Most waiting was downstream of selection. DFlash2 emits its K candidates as a block. There is no earlier independent host callback per rank inside that graph.

**Comment** — `dflash2_program.cpp` starts a second group immediately after `collect_proposal`. Guarded C1 does so before choosing the cut. In pipelined C1 the PLE worker starts it after the proposal event. Every eligible solo cut verifies at least the first draft. `ple_lead_rows` uses the real three-token hash, the last two history tokens, left EOS padding and the first proposed token. Filter covered device rows, host hits, duplicate pages and pages owned by the anchor. Submit while the full verification window is hashed, reserved, deduplicated and submitted.

**Garde-fous** — This requires the flat automatic chain, a nonresident table, three-token hashing, at most 16 heads and the anchor overlap route. The runtime budgets one extra 32-page retained ring plus 4 KiB alignment slack, 132 KiB at the pinned block size. The extra reader has its own thread. The sorted demand merge maps the anchor, lead and remaining pages to original row offsets. Submit remaining demand before waiting for early groups. On error, drain borrows, publish safe gate data and abort the directory transaction. Only the gather owner admits Clock rows after all required reads succeed. Splitting a small batch can add wakeups.

**Transférabilité** — Carry the first-known dependency and exact merge to GB10 for cold tier faults or to Strix for CPU-to-GPU preparation. On UMA prefer one resident payload and measure coherence costs before adding a reader or retained copy.

## 4. Predict one future group during verification

**Pourquoi** — The first known draft still arrives after proposal. A shortened verification leaves an unused suffix that can predict the next round's first draft. Guessing more rows can turn saved time into queue pressure.

**Comment** — After publishing the current GPU gate, for width W including the anchor and W < K, take draft[W−1] as a possible correction if its confidence is at least 0.75. Use draft[W] with the preceding two proposed tokens as a possible next lead. Alternatively, after a licensed nonterminal commit of k tokens, use the actual updated history and draft[k] if available and no group is outstanding. The predicted next token needs finite confidence ≥0.50. After 64 issued pages, a useful fraction below 25% limits predictions to every eighth round. This reads at most one future lead at a time.

**Garde-fous** — The worker holds only immutable offsets and private bytes. A busy hint is bypassed. A completed hint is consumed only if its entire sorted physical offset set equals the cold demand set after anchor exclusion on the same volume. Different rows in the same immutable page are safe. A mismatch drains and discards the hint. A failed prediction is retried as ordinary demand. Neither predicted tags nor predicted rows become visible. Cancellation, changed lane order and wrong guesses can waste I/O. Idle clearing joins and scrubs the ring. Demand errors remain fatal to the affected call.

**Transférabilité** — Retain exact validation on SM121a and gfx1151. For a memory-resident volume consider cache prefetch with no copied pages, or disable this mechanism. On Strix especially, wrong guesses can consume the same DDR bandwidth needed by the GPU.

## 5. Split medium AIO submissions

**Pourquoi** — [M] The Wave 7 prose traces show 196 waits averaging 714.9 µs and 230 averaging 506.3 µs. A 20–40 page remainder falls below the old eight-issuer boundary. The earlier synthetic reader experiment also found cases where forcing the positional pool was slower than warm AIO.

**Comment** — In `PleIssuePolicy::tail_issuers` and `NgramVolume::read_rows` the automatic decode schedule uses one issuer below 16 outstanding pages, two for 16–32, three for 33–48, four for 49–63 and the established eight at 64 or more. Partition sorted offsets into consecutive, disjoint slices of existing direct rings. The caller takes the first slice. This policy applies to both solo and paired decode. Large scans retain their own scheduling.

**Garde-fous** — Preserve the existing transition to shared positional reads after a slow startup sample or two slow qualifying AIO bursts of at least eight blocks, ≥1 ms and ≥60 µs per block. After eight qualifying positional bursts, probe AIO on demand. A short tail can use the fresh lead or anchor sample. A reused lead never trains the switch. Forced AIO and forced 8–16 worker modes bypass the new split heuristic. No new polling loop, `io_uring` requirement, seccomp exception or additional pool is involved. CPU wakeups can cost more than parallel submission saves.

**Transférabilité** — For a GB10 volume rebalance shards across the Grace core classes and respect shared memory traffic. On Strix measure CPU scheduling and memory-controller contention with the iGPU. On either resident path bypass disk scheduling.

## 6. Shared router score inside top-eight dispatch

**Pourquoi** — The existing Tensor Core route emits 256 expert logits and then launches an independent projection for the 257th scalar. The subsequent router consumes that scalar once. Strix's indexed routing and GB10's combined stage updates suggest assigning that final reduction to the consumer.

**Comment** — `Forward::moe` and `try_moe_router_score_plan` retain the original router MMA and its FP32 reductions. Write the expert matrix with pitch 256 into the existing 257-row scratch. Each warp in `resident_score_route_kernel` computes one shared gate score from the original BF16 input and shared BF16 weight row. It uses eight 128-bit chunks per lane, ascending FMAs and descending XOR additions, as in the separate tail projection. The warp selects eight expert IDs and computes the established ordered softmax and shared sigmoid. The shared scalar never enters top-K. At 9–16 columns one 256-thread CTA processes two groups of up to eight, scans complete counts and writes the inverse entry map. Above 128 columns a CTA owns up to eight tokens and the usual resident scan and scatter follow. This eliminates a tail launch and its scalar round trip. The expert matrix still crosses global memory.

**Garde-fous** — The guard requires the existing MMA and resident plan, BF16 hidden 2,048, 256 experts, K=8, fully resident NVFP4 W4A4, complete entry map, no pruning, no mask, no streamed split, no shared job and no route tap. Other sizes including T≤8 and T=17–128 retain the existing plan. Static weights can be staged early. The programmatic dependent launch wait precedes dependent input and logit loads, with explicit pointer dependencies to prevent hoisting. A final review added these dependencies before packaging. The short CTA does more serial work and holds extra shared data. Graph replay, IDs, ties, weights, shared gates and entry maps require device tests.

**Transférabilité** — On GB10 SM121a retain FP32 accumulation and retune the two-group choice for 48 SMs. On Strix gfx1151 share the gate reduction with indexed routing using native wave operations and LDS. Keep tie-breaking and the inverse permutation independent of completion order.

## 7. Prepare split attention queries once

**Pourquoi** — The Q8 QKV projection already writes its segments directly. Fused QSA preparation already normalizes, applies RoPE and appends packed KV, index and tail data. Each narrow split then loaded the same BF16 Q and independently repeated a 256-point normalized Hadamard transform and FP16 conversion. Strix's preparation inside the attention producer suggests moving this repeated conversion to the last unique writer.

**Comment** — `qsa_prepare.cu` normalizes and rotates the query, explicitly rounds to BF16, converts that represented value back to FP32, performs the ascending-bit H256 butterfly in contiguous lane order and writes FP16 in the existing query allocation. The internal FP16 tensor type identifies this temporary representation. `qsa.cu` uses aligned 16-byte asynchronous copies to stage it in the swizzled shared layout. The six new specializations use 16 or 32 key rows, two warps and cluster size 1, 2 or 4. The number of attention splits and tile boundaries are still selected by the original logic.

**Garde-fous** — Only the fused fast NVFP4 path with 16 query heads, two KV heads, D=256, 1–8 columns, multiple planned splits and maximum context above 64 is eligible. Tree, cache-only, prompt and incompatible calls keep the BF16 interface. No new query buffer or persistent KV layout. The K and V expansion phases share one decoded plane, separated by the existing QK and PV barriers. Raw compressed input is disjoint. Reserve space for eight cluster partial rows including max, sum and padding. Two warps partition independent output features. Some widths previously used four, so less parallelism is a risk. Compare exact transformed bits, attention outputs and packed cache state as well as a decoded FP64 reference.

**Transférabilité** — GB10 can reuse the BF16 boundary and once-per-head transform. Reprice the cluster size and split count for SM121a and UMA bandwidth. Strix can prepare wave-local FP16 operands for WMMA. Rebuild the LDS permutation, barrier protocol and lane layout for gfx1151.

## 8. Issue GDN rotation and control projection in one grid

**Pourquoi** — Outer RHT16 GDN layers need rotated x for the large NVFP4 QKVZ projection and the original x for the BF16 control projection. In a short verification round the two independent preparations otherwise launch separately. The projection still needs a complete rotated operand.

**Comment** — `gdn_input_proj_control` checks the native operands and uses scoped scratch for the same BF16 rotated matrix. In `n12288_k2048.cu` the grid owns two disjoint CTA ranges. At T=2–8, 32 two-warp CTAs cover the 64 control rows. Another 2T CTAs cover all 128 K16 groups per token. For T=9–16, eight one-warp control CTAs cover four 16-row tiles by two eight-token tiles. Another 4T CTAs rotate the input. The first schedule retains eight ordered chunks per lane and the original XOR tree. The second uses three stages of asynchronous copies and all 128 K16 MMA steps with zero fill only for the final token tile. The original [12,288, 2,048] projection follows, writing 8,192 QKV and 4,096 z rows directly.

**Garde-fous** — Only flat verification with the 35B shape, BF16 controls, RHT16 NVFP4 parent and eligible non-column-invariant policies takes this route. The control projection never reads rotated values. Inputs are ordered behind the graph dependency. No inter-CTA handoff, workspace growth, state mutation or removed BF16 replay boundary. Middle ordinary NVFP4 layers, lossless calls, trees and prefill use the established path. The mixed grid carries the heaviest CTA's resource requirements even for rotation-only blocks. A single grid saves a launch and still loads x for both operations.

**Transférabilité** — GB10 should compare independent grids with the combined grid using its 48-SM wave sizes, sliced-K and FP32 accumulation. On Strix schedule RHT16 in wave-local operations and use a WMMA control tile only after checking FP32 accumulation and padding. The shared register and LDS budget can favor separate kernels.

## 9. Place gated RMSNorm outputs in NVFP4 group order

**Pourquoi** — The wide GDN output path already fuses gated RMSNorm with two-term A4 input packing. Its warp still exchanged K8 halves after normalizing four D128 heads. GDDR savings from the earlier fusion belong to the baseline. This change targets the remaining lane exchange.

**Comment** — In `rmsnorm_row.cuh` the optional store permutation XORs the local BF16 pair index with 4 for heads two and three of each four-head warp group. That swaps their two K8 halves inside each K16. In `nvfp4_a4_quantize.cuh` lane i owns group `(i >> 1) + 16 × (i & 1)` within the warp. Even and odd lanes load halves in opposite order. Each now holds its exact K16 in register order after two vector loads. There is one 256-thread block per padded token and one group per thread. The 256 groups cover all 4,096 features.

**Garde-fous** — Only the existing ordinary NVFP4 GDN two-term, tiled-128 path from 52 columns is eligible. Preserve the FP32 norm reduction and gate, BF16 rounding, row amax including nonfinite handling, residual quantization, scale layout, both terms and padded rows. Linked SASS shows 42 SHFL instructions versus 50 in each control, with 1,048 total versus 1,064 or 1,072. Registers rise from 56 to 60 or 62. These are static counts. They do not predict elapsed cycles.

**Transférabilité** — Keep the group bijection and exact scaling on GB10, checking SM121a live ranges. On Strix derive a new LDS transaction layout for gfx1151 and the active block codec. A literal CUDA lane permutation need not help there.

## GPU and host cache policy

The SSD profile keeps `--ngram-residency volume --ngram-cache-mib 0`. Its two-way GPU table has 6,291,456 slots and 768 MiB of payload. The sparse host Clock reserves 832 MiB of payload, 853.125 MiB with metadata. Reserved bytes, resident pages and peak cgroup consumption are different quantities.

Decode hits and reused rows receive protection. A scan may replace a probationary entry or bypass a protected set. The host owner gathers immutable page bytes, and the Program reserves and coalesces device writes in a directory transaction. A successful transfer commits the tags. An aborted transfer invalidates pending writes. A prediction gets no reservation.

## Reading a request's PLE line

* Check `GPU + host + coalesced + SSD_rows = rows`. A shared physical block belongs to its first staged consumer. `SSD_reads` includes consumed anchor and lead pages. `pread_reads` and `split_aio_reads` describe subsets of demand. `decode_reads` and `decode_ms` separate decode from prompt work.
* For a fully drained successful run sum `SSD_reads + warm_reads + ahead_issued − ahead_used + candidate_issued − candidate_used` across lanes. Add `SSD_warm_reads` **once per volume**, even if repeated on every later lane line. This summary appears only once the walk finishes. `warm_reads` covers the older prompt-window hints. Check `warm_errors`, `candidate_errors` and `SSD_warm_errors`. Aborts, abandoned I/O and a hint crossing requests can require independent storage accounting.
* `anchor_ms` measures worker time. `anchor_join_ms` and `lead_join_ms` measure time exposed at the two joins. `lead_reads` includes validated candidates. These intervals overlap other work. Use the GPU gate counter to assess the actual wait during a live run. `scan_replaced` and `scan_bypass` distinguish replacements from protected hits or bypass. `prime_misses` is the serial primer's work.
* `INFERNIX_RTX_PLE_CENSUS=1` enables first-touch accounting and aggregate solo diagnostics. `solo_depth` counts rounds offering each depth 1–7. `solo_reject` counts the first failed comparison by rank, with no suffix labels. A fully accepted round contributes no failure. Use `solo_reached` as the denominator at each rank. The difference between reached and rejected counts is the number accepted there. Sum those differences for accepted drafts and weight the depth histogram by its indices for total offers. A rank with zero observations has no estimated acceptance rate.
* `io_saved` and `io_added` compare the old elapsed-price decision with the current I/O price and no rank correction. `rank_saved` and `rank_added` then compare that choice to the actual solo cut. Units are columns. Hold selector, extent and pre-update history fixed for each comparison. These diagnostics do not simulate the future stream or give an end-to-end speedup. They retain no tokens, prompts, sampled values or request identifiers.

## Ablations

Start a fresh process for each contrast. Unless given in full, prepend `INFERNIX_RTX_`. All new performance switches default to 1 in the packaged SSD profile. Setting them to 0 selects their control. Use the pinned Wave 7 image as the whole-engine control.

| Switch | Comparison at 0 |
|---|---|
| `PLE_WARM` | No metadata walk. Keep prompt lookahead independent. |
| `PLE_LEAD` | Anchor plus ordinary selected demand. Also disables candidate reads. |
| `PLE_CANDIDATE` | Start only confirmed first drafts. Keep lead enabled. |
| `PLE_SPLIT_AIO` | Restore the single issuer below 64 pages for automatic AIO. |
| `DRAFT_TAIL` | Pooled confidence and old blind-pipeline eligibility. |
| `DRAFT_STABLE_IO` | Price elapsed I/O. Keep `DRAFT_IO` and `DRAFT_GUARD` enabled to observe the difference. |
| `ROUTER_SCORE` | Separate shared score for both routing sizes. |
| `ROUTER_SCORE_PAIR` | Exclude just T=9–16 from that fusion, regardless of logical batch count. |
| `QSA_QUERY` | BF16 queries and a separate transform per split. |
| `GDN_CONTROL` | Separate control and rotation for all verification widths. |
| `GDN_CONTROL_PAIR` | Exclude just T=9–16 from that grid. |
| `GDN_DIRECT_GROUP` | Previous two-term packer and lane exchange. |

Keep `PLE_PREAD_THREADS` unset for automatic pressure feedback. Explicit 0 forces AIO and 8 through 16 force that many positional workers. Hold `PLE_LOOKAHEAD`, `PLE_AHEAD`, `PLE_PRIME`, `PLE_OVERLAP`, `PLE_GPU_PROTECT`, `PLE_HOST_PROTECT` and `PLE_SPARSE_CLOCK` at 1 for the primary comparison. Keep `INFERNIX_SSD_GPU_PLE_CACHE_MIB=768` and `INFERNIX_SSD_PLE_CACHE_MIB=832`. The optional census defaults off.

Preserve `CHAIN`, `PAIR_ADAPT`, `ROUND_GRAPH`, `REPEAT_DEPTH` and `DIRECT_LAW` for the C2 control. Hold `FUSE_ROUTE`, `VERIFY_PLAN`, `SCATTER_PACK`, `GDN_PREFILL`, `TAP_RMS`, `GDN_PACK`, `SHARED_PACK` and `PACK_TAIL` fixed. `ORDERED_MOE=1` is a separate diagnostic for the pre-existing wide atomic BF16 combine. It changes both traffic and rounding. Compare the same two long greedy prompts in both lane orders and alone, including each lane's own and other needle, before attributing a recall failure.

## Verification boundary

The host tests exercise the real direct reader with synthetic pages, the two cache directories, EOS hashing, failed and displaced predictions, simultaneous groups, pricing, recovery and census counters. Both packaged tools passed native cubin and linked resource checks. The C++/CUDA checks for changed arithmetic are compiled into `build-astra/tests/offline/astra_ple`. They still require the owner's separate device window. Run the independent oracle and exact state comparisons before relying on any time, power, quality or recall result.
