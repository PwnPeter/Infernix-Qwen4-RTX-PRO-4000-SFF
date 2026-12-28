# Astra Wave 5 release record

**Offline candidate for the RTX PRO 4000 Blackwell SFF, 28 December 2026.** The server and scorer passed the offline package checks. Four inherited spills were removed at their original launch bounds. An isolated Clock allocation reduced median cgroup peak by 399.79 MiB. No live GPU, model inference, power, quality or full server measurement was made. The speed and safety targets remain open.

| Item | Verified identity |
|---|---|
| Branch and Wave 4 comparison | `wave5-astra` from `38751ca0` |
| Product revision in the package | `afe5bfe2955fec12c5c845f525343ce12263e4ef` |
| Tag | `localhost/infernix-qwen4-astra:wave5` |
| Manifest | `localhost/infernix-qwen4-astra@sha256:d2999dbafbebb64e52664e63752564f038bd4e8898b870d8525cca2011eadb6e` |
| Immutable local image ID | `9821fd0772a72a3e37879297f0a999beb96ed51d6c4dba596dfea914630af4c7` |
| Products | `/usr/local/bin/infernix-serve` and `/usr/local/bin/infernix-perplexity` |

The exact procedure is in `VERIFY_RTX.md` and the implementation details and control matrix are in `ARCHITECTURE.md`. The two Wave 5 records are archived under `docs/waves/`. The references for the following historical measurements are the owner's Wave 4 leaderboard, Wave 5 brief and hardware playbooks.

## What shipped

At 60 W with the software power limit active throughout prefill, a lower energy cost per token could increase sustained throughput. Wave 4 reached 967 MHz at 70.8 °C peak. Temperature, cache hits and scheduling also change observed throughput. None of the logical byte counts below is a measured DRAM or energy saving.

| Optimization | Pourquoi | Comment and control | Transférabilité |
|---|---|---|---|
| QSA | Two one-stage group-12 kernels spilled 8 bytes each. | `src/ops/qsa/qsa.cu` interleaves heads into three panels with four pairs of dots each. `scatter_head_sums` keeps the same writer lane, FMA order and XOR tree for INT8 and mixed FP8/NVFP4. | Test shorter live ranges against GB10 occupancy or gfx1151 VGPR and scratch limits. |
| Q4 gate/up | Both live chunks in `resident_moe` used a 24-byte stack. | `src/ops/resident_moe/resident_moe.cu`, `row_dot_pair<Q4>` consumes each swizzled shared float4 in both FP32 dots. Group scaling and reduction order stay fixed. | Reuse the paired read on UMA only if shared-memory bandwidth and occupancy permit. Keep GB10 FP32 accumulation. |
| Q8 SwiGLU | The 2,560-wide 16-column kernel issued 14 local loads and two stores. | `src/ops/linear_swiglu/q8/q8_linear_swiglu_stream_pair.cu` prefetches all scales and nine of ten code chunks, fetching the last pair after the dependency wait. Every chunk contributes once in order. All three register changes use `sm120_spills.cuh`. Define `INFERNIX_RTX_W4_SPILLS` in CUDA flags for their control. | Tune lookahead separately on GB10 and Strix. Inspect linked ISA and latency before changing either target. |
| GDN pack | A 1,536-token chunk could write and reread 24 MiB for each eligible 4,096-wide output norm. | `Forward::gdn` dispatches `nvfp4_gdn_pair_quantize_kernel` in `src/ops/linear/nvfp4/nvfp4_a4_quantize.cuh`. Eight warps form four 128-value heads each with the standalone RMS reduction and BF16 cast. Disable with `INFERNIX_RTX_GDN_PACK=0`. | Fuse a shared-memory or LDS handoff on UMA with the original reduction and cast. Retune wave sizes. |
| Shared expert pack | Another 3 MiB round trip per eligible layer remained for the 512-wide product. | `Forward::moe` and `linear_swiglu_down` use `nvfp4_swiglu_pair_quantize_kernel`. Two warps form BF16 pairs, then one reads all 32 K16 groups. Disable with `INFERNIX_RTX_SHARED_PACK=0`. | Port the epilogue and native pack together. Measure LDS pressure on Strix and L2 reuse on GB10. |
| Split cold reads | Despite 99.94% GPU hits at 51.2K, short prose incurred roughly 8,200–8,854 first touches and 271–305 ms of reader work. | `ProgramImpl::chained_verify` starts `NgramVolume::start_anchors` on known cold blocks during drafting. A second reader gathers only remaining blocks, joins the first and commits the same row bytes in deterministic offset order. `INFERNIX_RTX_PLE_OVERLAP=0` restores the serial primer. | On either UMA platform use this only for genuinely nonresident data. Measure CPU and shared-memory contention. |
| Single-use C2 depth | Wave 4 reached 195.34 wall versus 541.67 server decode tok/s. Selector waits are one possible contributor. | `program/pair_width.h`, `PleDraftPrice::repeat` permits one repeat after two identical, finite, freshly priced and fully accepted cuts. Both lanes must permit pipelining. A budget shortfall or rejection prevents reuse. `INFERNIX_RTX_REPEAT_DEPTH=0` removes it. | Fit per-lane costs independently on Grace and Strix. Separate C1 evidence and preserve verification. |
| Direct sparse law | A trimmed sampled pair previously copied two device planes just to shorten the stride. | `dflash2_accept_body` and `src/ops/kernel/speculative_round.cuh` accept [16,R,B] with K ≤ R ≤ 63. Read each ID and probability at `16 × (row × R + rank)`. Preserve permutation, RNG and licensed-prefix commit. `INFERNIX_RTX_DIRECT_LAW=0` repacks. | The same indexing works on HIP and CUDA. Measure avoided copy commands and sampler occupancy. |
| Host Clock | 6,962.8 MiB left only 205.2 MiB under 7,168. | `src/core/ssd_weights.h` and `NgramVolume::host_bytes` select 640 MiB of prefaulted rows, 26.25 MiB of metadata and four-way demand protection. `INFERNIX_SSD_PLE_CACHE_MIB=1024` restores Wave 4. | Account for every touched page on UMA and avoid duplicating a resident table. |

Both prefill fusions target ordinary NVFP4 weights at T ≥ 256 on an already selected two-term route. They preserve the original residual planes, scale padding and TMA consumer, remove one launch each and add shared storage and synchronization. Lossless, column-invariant, scan, rotated and unsupported cases retain their separate paths. The optional single-term route (`INFERNIX_PREFILL_NVFP4_A4_TERMS=1`) was excluded. The timing-dependent chain bypasses reproducible requests and scoring. Verification still checks every proposed prefix. Fast sampling can follow a different trajectory. The external request schema and artifact format did not change.

The read-only Opus Wave 4 comparison found 63.2% acceptance, 0.97 s vision and 6,620 MiB RAM. Its GPU and host cache budgets matched Astra's, it omitted seven solo chain graphs and used a different confidence and synchronization policy. No distinct vision implementation explained the difference. There is no controlled attribution for those gaps. Astra keeps its independent greedy walk, solo graphs and streamed vision.

## Offline evidence

The build used Fedora x86-64, rootless Podman, stock seccomp, preloaded manifest-pinned CUDA 13.3.1 images, nvcc 13.3.73, GCC 13.3.0 and a separately pinned Clang 24 fixture. The previous Clang pin was absent locally. No network, pull, device passthrough, model weights, host dependency installation or port publication was used. The real driver DSO was mounted read-only for host symbol resolution. Private per-container records are under `.local/astra/`.

* `BUILD_JOBS=5 ./build_fedora.sh` reused the configured Ninja tree and relinked both products. **Each has exactly 74 SM120a cubins, zero PTX and zero other architectures.** The installed binaries matched the inspected files byte for byte and passed library, entrypoint, revision and help checks.
* `BUILD_JOBS=5 ./tests/run_offline.sh` passed **32/32 host CTest cases, zero skipped or disabled**. These include the serving profile, scoring residency, protocol schemas, pricing, mixed depths, non-finite confidence, row reuse, cancellation, short I/O, failure recovery, reader cutoffs and multi-buffer Linux AIO. The pricing and reader tests also passed ASan and UBSan, including both fanout settings.
* Device oracles compiled separately. The offline registry listed all 15 expected Op families. They include independent FP64 checks and exact composed bits for both packs at 256, 257 and 1,536 tokens, sparse law tests with poisoned suffixes and invalid pitches, Q4, Q8 and QSA tests. They were **not executed**. No live graph capture, model or CUDA numerical result is implied.
* One intermediate link used an older Ops archive while the shared pack was landing and missed `linear_swiglu_down_supported`. Rebuilding the matching targets fixed it. An isolated pitch experiment initially missed the compact tree caller. Both tree callers now pass their tight K stride. An existing unused-constant warning in `nvfp4_attn_input_fused_rmsnorm.cu` was outside the changed path.

### Linked CUDA audit

Using the in-tree toolkit and the original stack allowance on both executables, Wave 4's 11,535 records with 152 nonzero stacks and 44 violations became 11,538 records with **148 nonzero stacks and 40 violations** each. No new or increased stack or local byte count was found. All `LOCAL` fields were zero. The global allowance still fails. Other formats, models, lossless kernels and a full-tile Q8 specialization ineligible for the observed shape remain. Static selection showed no spill in the pinned NVFP4 attention, GDN, routed NVFP4 experts, DFlash2, PLE or embedding paths. These four repaired variants are sibling routes. There is no evidence that the measured Wave 4 run executed them.

| Kernel | Registers W4 → W5 | Stack bytes W4 → W5 | Local load/store instructions W4 → W5 |
|---|---:|---:|---:|
| QSA FP8 keys / NVFP4 values | 64 → 64 | 8 → 0 | 3/2 → 0/0 |
| QSA INT8 | 64 → 63 | 8 → 0 | 2/2 → 0/0 |
| Q4 gate/up | 48 → 48 | 24 → 0 | 5/6 → 0/0 |
| Q8 SwiGLU | 128 → 128 | 16 → 0 | 14/2 → 0/0 |

Exact-symbol SASS was nonempty for 11 focused functions per product. Both new GDN variants use 56 registers and 9,248 static shared bytes each. Shared down uses 42 and 2,056. All four sparse finalizers use 64 and 6,716. All eleven have zero stack, local bytes, LDL and STL. Static CTA ceilings exclude dynamic shared memory.

Relaxing launch floors eliminated the spills but cut modeled blocks per SM from 2 to 1 in QSA, 5 to 4 in Q4 and 4 to 3 in Q8. The retained schedules keep the original floors. A four-chunk Q8 lead looked clean in the object, then linked with 16 stack bytes and two loads and two stores. Testing leads 0–10 after device linking found 0, 8 and 9 spill-free. Six and seven were worst at 24 bytes. Nine kept the most lookahead. Shifting both proposal pointers early raised two tokenwise sampler variants from 64 to 72 registers and lowered modeled blocks from four to three. Moving pitch into the index restored four. Both superseded development images were removed by verified ID.

Sharing the quantizer changed register counts in 19 original specializations. Twelve increased by 1–32 registers, seven decreased by 1–2. The largest increases were at K=17,408. All retained the same modeled block ceilings. The QSA panel loop, delayed Q8 load, new shared memory and compiler changes still need latency measurements.

## SSD reader experiment

The CPU-only `--anchor-samples` comparison used a synthetic 32 MiB direct-I/O file and a 32 MiB Clock per arm. Both arms received the same Clock-cold offsets back to back with no selector delay. The first used the Wave 4 serial primer and selected read. The second used split issue. Four warmups preceded 48 alternating pairs at each size. Each call verified the same physical block count and every row byte. Values below are microseconds for the full reader round. A is serial and B is split.

| Early + late blocks | Median A / B | Median Δ | p90 A / B | Maximum A / B | B wins |
|---|---:|---:|---:|---:|---:|
| 4 + 8 | 203.6 / 134.5 | −33.95% | 280.0 / 205.3 | 828.0 / 457.0 | 40/48 |
| 8 + 16 | 286.7 / 193.0 | −32.70% | 488.5 / 266.4 | 704.6 / 1,024.1 | 43/48 |
| 16 + 32 | 434.2 / 291.7 | −32.82% | 585.6 / 432.6 | 1,780.6 / 1,159.6 | 44/48 |
| 16 + 64 | 537.4 / 411.7 | −23.39% | 981.7 / 719.6 | 1,693.2 / 2,047.7 | 39/48 |
| 32 + 96 | 740.1 / 533.1 | −27.97% | 1,083.6 / 888.3 | 1,612.8 / 1,342.3 | 43/48 |
| 32 + 192 | 1,112.8 / 909.2 | −18.30% | 1,555.5 / 1,229.4 | 2,712.1 / 2,003.0 | 39/48 |

All six medians and p90s decreased, but the toolkit classified **all six as within noise**. Worst observations rose for 8+16 and 16+64. The extra worker and stable block copies can cost time. This stress case maximizes the opportunity for overlap. Real proposal delay can shrink the opportunity. `anchor_ms` overlaps `decode_ms`, and `anchor_join_ms` is already included in the latter. Only device gate waits and matched wall time can establish how much latency was hidden. The Wave 4 serial primer also counted later host hits on just-primed rows. Compare physical reads per token and no-primer controls.

## Isolated RAM result

Four fresh CPU-only containers ran `--cache-footprint` in ABBA order, prefaulting the actual cache and validating cold and repeated rows. Both sizes had two observations. The same 32 MiB synthetic table was used throughout.

| Measure, MiB | A, 1,024 MiB payload | B, 640 MiB payload | Median change |
|---|---:|---:|---:|
| Clock payload and metadata | 1,066.00 | 666.25 | −399.75 |
| Process peak RSS, median (range) | 1,070.81 (1,070.64–1,070.98) | 671.37 (671.33–671.41) | −399.44 |
| Fixture cgroup peak, median (range) | 1,103.63 (1,103.47–1,103.80) | 703.84 (703.25–704.43) | −399.79 |

The default removes 3,145,728 host slots. The GPU payload stays 768 MiB and the host prefix budget stays 4,096 MiB. A 768 MiB host tier would save only 266.5 MiB. Subtracting the planned 399.75 MiB from the historical peak gives **6,563.05 MiB if every other charge stays fixed**. This is a projection. Cache hit rates after long scans, reader pages, vision, graph capture and total cgroup peak require live verification.

## Live gates still open

Use the identical profile and artifacts, matched starts at or below 60 °C, the 60 W cap and alternating arm order. Compare actual uncached prompt work and licensed output counts, medians, ranges, paired wins, worst regressions and all failures. Keep first-token latency, per-lane finishes and whole-request wall time separate from server decode. The difference between the two rates cannot be assigned entirely to disk.

| Workload or gate | Measured Astra Wave 4 | Required Wave 5 result |
|---|---:|---|
| Cold prefill 4K / 25.6K / 51.2K, tok/s | 6,100.0 / 5,995.2 / 5,862.8 | ≥6,250 / 6,150 / 6,000 |
| 100K C1 prefill / generation | 5,663.9 / 140.4, **missed needle** | ≥5,800 prefill, exact greedy recall |
| Two 75K prompts, prefill / wall generation | 5,675.9 / 204.16, 2/2 needles | ≥5,800 / 220 and 2/2 |
| Short C1 prose / code, aggregate acceptance | 131.3 / 247.8, 62.2% | ≥142 / 262, sustain ≥62% and target 64% |
| Short C2 wall / server decode | 195.34 / 541.67 | ≥215 wall, aim for 230 and report both |
| Thermal and power | 70.8 °C peak / 967 MHz median | ≥1,000 MHz, compare joules per token |
| Boot and two-image vision | 16 s / 1.13 s | Report both, preserve vision, tools and reasoning |
| VRAM / container peak, MiB | 23,452 / 6,962.8 | ≤23,550 / 6,650 with a 7,168 MiB hard limit |
| Quality | `/v1/decide` bit-exact at 1e-16 | Repeat parity and invariance checks, token-weighted full-corpus PPL increase ≤0.15% against `9891ac7` |

Only the offline checks above have passed. Deployment remains subject to the live gates.
