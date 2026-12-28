# Astra Wave 8 · offline release record

**28 December 2026.** This is a build candidate for Qwen4 35B A3B NVFP4-FastQ-RHT16 on the MS-S1 Max, RTX PRO 4000 Blackwell SFF, SM120a, 24,467 MiB ECC GDDR7 and 60 W. The package and 33 host tests passed offline. No GPU was queried or used, no server was started and no production artifact was mounted, modified or regenerated. Performance, device correctness, numerical parity and production readiness remain open.

| Item | Identity |
|---|---|
| Branch and packaged product | `wave8-astra` at `5842c80fa95ab184c9e2cfaac2f9e64ec359ceb0` before documentation commits |
| Wave 7 control | Checkpoint `b4c69233`, packaged product `3ecca4dc9a796e1b73ef1ea6fc38b9c407e089ce` |
| Tag | `localhost/infernix-qwen4-astra:wave8` |
| Verified manifest | `localhost/infernix-qwen4-astra@sha256:b5f61bed371c6fdb66b94966c3545f08a8e5d26fed18088344ad1adff2c729ce` |
| Local image ID | `e411f5fdba41be3512432e19732b13dfd10dfb70423adae84fc6db3c6c257cdc` |
| Executables | `/usr/local/bin/infernix-serve` and `/usr/local/bin/infernix-perplexity` |
| Build and gate | `BUILD_JOBS=8 ./build_fedora.sh` and `BUILD_JOBS=8 tests/run_offline.sh` on Fedora x86-64, CUDA 13.3.1, NVCC 13.3.73, `120a-real` |
| Fixed inputs | FastQ-RHT16 22,827,107,584 B, PLE 20,480,462,848 B, DFlash2 549,497,344 B. Explicit names in `tests/offline/profile.sh` |
| Engine profile | Two lanes, 163,840 shared NVFP4 KV tokens, 1,536-column chunks, A4 routed experts, `INFERNIX_DRAFT_EXPERT_PRUNE=0`, 4,096 MiB host prefix budget, vision, tools and reasoning |

The design and complete control list are in `WAVE_8_ARCHITECTURE.md`, mirrored at the root in `ARCHITECTURE.md`. `VERIFY_RTX.md` contains the offline procedure and the owner's separate device gates. Wave 2–7 records are preserved.

## Why timetable slowed

[M] The Wave 7 leaderboard and archived `bench.json` and `server_notes.log` for `astra-w7`, `astra-w5-ctrl` and `opus-w7` record the same 55-token prompt length and 384 output tokens. Counts below come from the corresponding C1 request lines. The raw sequence is clock, timetable, camping, geometry. The leaderboard's narrative calls clock request 11. The raw sequence places it at 9 and camping at 11.

| Timetable [M] | Astra W7 | Astra W5 control | Opus W7 |
|---|---:|---:|---:|
| Accepted / offered | 265 / 418 | 275 / 372 | 274 / 387 |
| Accepted fraction | 63.40% | 73.92% | 70.80% |
| Offered but unaccepted | 153 | 97 | 113 |
| Guarded / chained / packed | 116 / 2 / 0 | 107 / 1 / 0 | 109 / 0 / 0 |
| Depth 1–2 / 6–7 | 42 / 20 | 44 / 14 | 32 / 13 |
| Decode reads / ms | 5,430 / 136.789 | 4,748 / 87.778 | 5,189 / 105.823 |
| Waits × mean µs | 101 × 1,063.8 | 94 × 628.7 | 102 × 756.7 |
| Decode tok/s | 205.26 | 220.02 | 217.79 |

**Established.** Astra W7 offered 46 more drafts, accepted ten fewer, used ten more guarded-plus-chained rounds and read 682 more decode pages than the W5 control. Even losing all seven drafts on both blind chains accounts for at most 14 of the 56 additional unaccepted offers. The expensive part was largely guarded work. In contrast, geometry accepted 307/399 versus 307/410 in 76 rounds for each, with ten chains each. A blanket cap risks shortening productive geometry rounds.

**Ruled out by source.** `pair_width.h` and `runtime/speculative/draft_length.h` have no W5-to-W7 diff. The W7 repeat change prices paired calls. C1 uses the same confidence cut. Nonzero `draft_min_p` excludes this chain. The selector permutation is passed only for B=2. At B=1 the law starts at row zero for either pitch. No packed pair was present. The W7 wide tap and convolution paths start at 256 and 512 columns respectively, above this 55-token prompt. There is no evidence for a new solo confidence threshold or a swapped C1 law.

**Remaining differences.** Both code prompts (55 and 73 tokens) are inside the 52–255 column range where Wave 6 extended the GDN and shared-down packers. The masked embedding and cached draft RoPE route also changed after W5. Check `INFERNIX_RTX_PACK_TAIL=0` and `INFERNIX_RTX_DFLASH_EMBED=0` separately if the very first target or selector differs. The archived driver in `~/qwen4-rtx-wave2/bench_qwen4_rtx.py` uses temperature zero and seed 713. Under those settings the greedy branch bypasses the sampled probability law entirely. The W7 archive contains results, without a separate versioned driver.

**Still unknown.** The three timetable output digests differ. Even the same W5 control across the W5–7 archives gave 284/401, 272/390 and 275/372 with differing digests. A different cut, cache state or fast arithmetic path can change later work, even under greedy decoding. Aggregate logs cannot identify the first divergent token or prove a unique cause. The change addresses two demonstrable controller weaknesses and adds a way to test them. It does not establish a recovered 15 tok/s.

The first synthetic test exposed a faulty assumption about the old selector. For six successes and a seventh rejection in a single confidence bin, the old *guarded* price chose five. Its blind pipeline could still force seven. The corrected test distinguishes those decisions, requires a six-token cut with rank correction and verifies recovery back to seven. The new optional census reports depth, reached and first-rejection histograms and separates columns added or saved by I/O pricing and rank correction on the same history.

## Changes and rollback

Every switch below has the prefix `INFERNIX_RTX_`. Each defaults on in the SSD package. Set it to 0 in a fresh process for its control. `PLE_CENSUS=1` is diagnostic and defaults off.

| Change | Pourquoi | Comment | Garde-fous | Transférabilité · GB10 SM121a / Strix Halo gfx1151 |
|---|---|---|---|---|
| `PLE_WARM` | Cold btrfs metadata can block direct submission. | Adapt Opus W7's eight background walks at 4 MiB intervals, 4 KiB per read. | Independent descriptor, discard data, join on teardown. Possible startup contention. | Prefer resident UMA tables on both. Retune Grace workers or Strix CPU traffic only for file-backed data. |
| `DRAFT_TAIL` | Pooled confidence hides persistent late errors. | Correct reached ranks, bound prefix credit, probe every eighth round and guard the seventh. | Solo only. Keep the sampled law, target decision and C2 history. A useful suffix can still be cut. | Refit conditional costs for GB10 memory traffic and Strix wave shapes. |
| `DRAFT_STABLE_IO` | Elapsed join jitter can move a cut. | Use logical missing rows and a fixed per-row budget. | Solo 16-head path. Preserve the weak-lane cap. Slow SSD service can be underpriced. | Remove disk cost on resident GB10 or Strix, recalibrate tiered cases. |
| `PLE_LEAD` | Waiting for the entire selected window delays its first draft. | Start that known draft after selector collection, before full gather. | Exact EOS-aware hash, page exclusion, disjoint storage, ordered demand merge. One extra reader and 132 KiB of ring storage. | GB10 and Strix can schedule the first known dependency without a duplicate UMA payload. |
| `PLE_CANDIDATE` | An unused suffix can anticipate the next round. | Predict one future lead during verification or from committed history during the next proposal. | Full immutable offset-set match, skip busy work, retry errors and limit low-yield predictions. Speculation costs reads. | Compare cache hints with resident access on GB10. Watch shared DDR pressure on Strix. |
| `PLE_SPLIT_AIO` | Warm medium bursts had one issuer. | Use 2–4 existing issuers at 16–63 pages. | Preserve explicit overrides, pressure fallback and large scans. Wakeups can lose. | Retune for Grace core classes or Strix CPU scheduling. |
| `ROUTER_SCORE`, `ROUTER_SCORE_PAIR` | A separate 257th scalar needed a launch. | Fold the shared BF16 dot into top-eight routing after the 256-row MMA. | Ordered FP32 dot, ties and inverse map. Separate 9–16 control. More work in one CTA. | Retile for GB10's 48 SMs or Strix wave reductions and LDS. |
| `QSA_QUERY` | Every attention split transformed the same Q. | Fuse H256 and FP16 encoding into RoPE/KV preparation. Share the decoded K/V plane. | Round BF16 first, keep split boundaries, barrier between phases. Some widths use fewer warps. | Preserve casts on GB10. Derive a wave-native WMMA layout on Strix. |
| `GDN_CONTROL`, `GDN_CONTROL_PAIR` | Two small preparations feed verification. | Issue unrotated BF16 controls and RHT16 rotation in one grid at T=2–16. | Preserve skinny/MMA reductions and replay columns. Independent upper-width switch. Shared resource limit. | Retune CTA balance on SM121a or WMMA and LDS budgets on gfx1151. |
| `GDN_DIRECT_GROUP` | The fused output packer still exchanged K8 halves. | Store gated RMSNorm in the two-term quantizer's lane order. | Same BF16, row scale, padding and both terms. Higher register count. | Check SM121a register allocation or derive a gfx1151 LDS permutation. |

## Evidence and limits

**Host and packaging.** Rootless Podman used verified local manifest pins, `--network=none` and `--pull=never`. Offline execution used a read-only root, stock seccomp, no CDI device, no weight mounts and no ports. Both installed binaries matched the checked files, resolved their libraries and exited through help. No listener or model initialization was exercised. The old LLVM test fixture was unavailable. The replacement locally pinned LLVM 24 fixture supplies only the test compiler. The CUDA bases and artifact recipe stayed fixed.

* `tests/run_offline.sh` passed **33/33**, with zero failures and zero skipped or disabled cases. The new cases run inside the existing registrations. The linked `pread` rendezvous held all eight real metadata workers while the opener returned, checked exact 4 MiB offsets on a synthetic 32 MiB payload, lifetime across a move, the off switch and no Clock insertion. This tests concurrency and offsets without claiming the production volume was read.
* The direct reader tests compare bytes against synthetic row patterns, including shared pages, concurrent anchor/lead/demand, a displaced or busy prediction, short reads, retry and failed publication. Host pricing tests cover censored suffixes, the last-rank trap, probes, strong-prefix recovery, latency variation and census attribution. Host ASan and UBSan checks passed on the reader, directory and pricing paths. The final census checks also passed in the full ordinary suite.
* Linked `cuobjdump` results for **each** tool are 74 `sm_120a` ELF cubins, zero PTX and zero other architectures. The in-tree toolkit parsed 11,562 resource records versus 11,544 in W7. All 148 nonzero STACK entries were inherited. There are zero LOCAL entries, zero new or increased STACK/LOCAL allocations and **40 inherited violations** against the unmodified allowance. The absolute allowance check remains over budget. The requested W7 relative ratchet passes.
* Exact-symbol SASS inspection covered 111 functions per binary, including 90 renamed existing QSA specializations, 18 additional specializations, the query producer and both pack controls. Each had instructions, zero LDL/STL and zero STACK/LOCAL. The final host relink preserved both CUDA sections and exact symbol lists byte for byte. Unrelated inherited kernels were not exhaustively disassembled.
* The host lacks the maintainer virtual environment and the optional NumPy dependency for the toolkit CLI. Static checks used the in-tree CUDA toolkit's parser, instruction profiler, shared-memory and occupancy modules directly under Python 3.11. No dependencies were installed on the host. The checkout lacks the auxiliary `.github` playbooks. The in-tree toolkit and maintainer guides were available.

| New or changed hot kernel | Linked registers/thread | Threads/CTA | [E] resource ceiling in CTAs/SM |
|---|---:|---:|---:|
| Resident score + route | 34 / 40 | 256 | 6 |
| Query producer | 56 | 128 | 9 |
| Prepared split attention, N=16 / 32 | 244 / 241–242 | 64 | 4 |
| RHT16 + skinny controls | 96–151 | 64 | 6–10 |
| RHT16 + MMA controls | 80 | 32 | 5 |
| Gated pack, SiLU / sigmoid variants | 60–62 | 256 | 4 |

[E] These capacities use SM120 architectural limits and include 10,512 or 21,008 bytes of dynamic shared memory for the new attention kernels. A small grid, cluster placement, concurrent kernels or power limits can leave far fewer active blocks. Static SHFL counts fell from 50 to 42 in the wide packers while register use rose from 56. This establishes no GPU speed or energy change.

**Compiled device checks, unexecuted.** The offline `astra_ple` binary contains the router's dyadic FP64 score and independent dispatch oracle across short and wide boundaries with graph replay, the 35B query's BF16/FP16 transform and decoded FP64 attention checks, the 2–16 column GDN control and sampled decoded-parent oracle, and the wide packer's FP64 and exact composition tests at 52, 127, 128, 129, 255, 256, 257 and 1,536 columns. Device execution, graph ordering, bit parity and actual memory peaks remain open. The kernel work preserves the existing 256-expert projection, multi-consumer residuals and narrow A16 intermediates. It does not claim whole-layer fusion or elimination of all global-memory round trips.

## What the next comparison must establish

[M] Astra W7 ran first with a median 982 MHz and 67.0 °C peak versus 937 MHz and 75.2 °C for Opus W7 and 933.5 MHz and 77.1 °C for W5. The cold startup probe reported 595 reads/s on Astra. Opus reported 4,883 warmer reads in 154.2 ms, 16 s to readiness, 143.48 tok/s on clock and a 23.33 ms anchor-join outlier in a C2 lane. Arm order and temperatures confound the comparison.

[M] Astra's clock and camping waits were 196 × 714.9 µs in 2.723 s and 230 × 506.3 µs in 3.015 s. They represent about 5.15% and 3.86% of the respective generation intervals. [E] Holding all other work fixed and removing every recorded wait would give about **148.6 and 132.3 tok/s**, roughly **140.5 tok/s** as an arithmetic mean. This optimistic I/O-only bound falls short of a 148–155 mean. It is not a forecast of the new code. Faster useful verification and fewer wasted columns would also be necessary.

| Workload or gate | Astra W7 [M] | Opus W7 [M] | Astra W5 control [M] | Wave 8 target, unmeasured |
|---|---:|---:|---:|---:|
| Cold prefill 4K / 25.6K / 51.2K | 6,205.6 / 6,141.7 / 6,019.3 | 5,883.9 / 5,789.1 / 5,781.1 | 5,870.4 / 5,802.6 / 5,800.7 | >6,350 / 6,250 / 6,100 |
| C1 clock / camping / mean | 140.96 / 127.22 / 134.09 | 143.48 / 122.20 / 132.84 | 133.90 / 127.39 / 130.64 | Mean ≥148, stretch 155 |
| C1 timetable / geometry / mean | 205.26 / 286.53 / 245.90 | 217.79 / 274.07 / 245.93 | 220.02 / 272.87 / 246.44 | ≥225 / 290 / 265 |
| C2 wall / server decode | 201.44 / 553.49 | 182.78 / 525.71 | 184.56 / 507.88 | ≥215 / 575 |
| 100K prefill / generation | 5,701.3 / 147.42 | 5,571.7 / 140.93 | 5,496.5 / 132.35 | >5,820 / ≥152 |
| Two 75K prefill / wall / server | 5,744.3 / 204.23 / 407.44 | 5,465.0 / 178.76 / 356.49 | 5,386.2 / 184.50 / 373.62 | >5,850 / ≥215 / report |
| 100K and two 75K needles | Miss / 2 of 2 | Miss / 0 of 2 | Miss / 2 of 2 | Exact recall, no leakage |
| Peak VRAM / container MiB | 23,450 / 5,822.2 | 23,452 / 5,926.1 | 23,452 / 6,259.9 | ≤23,550 / 6,000 |
| Vision / ready in seconds | 1.02 / 31 | 0.98 / 16 | 0.98 / 15 | ≤1.05 / ≤16 warm |

[M] The W7 Astra short C2 wall pair was 210.29 and 192.60 tok/s, with server sums of 570.37 and 536.61. Its long pair completed 1,022 output tokens versus 1,024 on the other arms. All arms used 72,929 prompt tokens per lane for that pair and missed the single 100K needle. Opus's raw `no_cross_lane_bleed` is false. Both Astra runs report true. In the archived driver, lines 312–325 require own present and other absent for each lane and set the flag to the conjunction of the two outcomes. It is redundant with 2/2. Neither a miss nor a wrong-lane response can be distinguished from the aggregate failure. Opus's W6-to-W7 product diff through `7afa7ed7` changed direct reads, sparse backing, volume policy and counters. It did not change the lane map, KV paging or proposal code. Only the metadata idea is imported from Opus. A deterministic 2/2 result has not been established.

Use the same pinned W7 control at matched thermals including sustained operation near 75 °C. Alternate ABBA and BAAB. Record each row and both C2 replicates, paired distribution and worst change, common wall interval and separate server sum. Keep actual prompt and completion counts, sampler, seed, cache state, order and power cap comparable. Report whole-phase joules per useful token. The brief's 2–5% energy reduction remains a target. Repeat each greedy needle alone and paired in both orders, with cache restoration, ordered MoE as a separate arm and explicit own/other checks.

[M] All three Wave 7 arms passed the reported decide, tool, reasoning and vision contract checks. For Wave 8 require identical `/v1/decide` choices and probability bits at 1e-16 reporting precision, full-corpus token-weighted PPL within +0.15% of the pinned production reference, all protocol checks and the tighter boot and vision targets above. No offline test substitutes for those gates.
