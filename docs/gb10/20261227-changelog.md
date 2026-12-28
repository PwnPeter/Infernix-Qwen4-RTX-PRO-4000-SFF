# 2026-12-27 · RTX Wave 2 and Wave 3 integration

## Range

- Base `origin/main` at `cdb0b6a2be4c2d8b653a0e0d56c3074d4749a91c`. Milestone HEAD before this tracking entry is `56d81f3cf30b020fc0149fbd76c5664d2aca1c7f`.
- Base through milestone including the supplied SSD seed and documentation, 73 files changed, 2728 insertions(+), 232 deletions(-).
- Wave 2 delta from the supplied seed `1bf8bb2c`, 61 files changed, 2491 insertions(+), 194 deletions(-).
- Product image revision `9e09d308`. The later AIO test and documentation did not change product bytes. The integrated `cuda-kernel-toolkit/` is intentionally excluded from file enumeration. There are no toolkit changes in the range.

## Why this branch diverges

GB10 uses 48 SMs and a 128 GiB unified LPDDR5X pool. Its zero-staging, device-resident MoE and mapped PLE paths avoid duplicate memory. A Grace 20-core big.LITTLE ARMv9.2 host has different worker and link pressure from the Fedora x86-64 system. Preserve GB10's wave and sliced-K choices, 1:1 FP32 Tensor Core accumulation parity, packed subtraction emulation for `__vsub4` and FMA contraction controls. Bandwidth-bound decode makes amortization and speculative width device-dependent.

The 60 W discrete SM120a target has 24,467 MiB of GDDR7 ECC and a PCIe boundary. Experts remain resident, vision is streamed by object, and the 20.48 GB PLE volume feeds two bounded tiers. One CPU shadow directory avoids a GPU lookup round trip. Paired verification prices padding and records acceptance per request. These are candidate settings. See [offline evidence](../../FINAL_SUMMARY.md) and [live gates](../../VERIFY_RTX.md).

## Files and conflict policy

A marks additions, M modifications and D deletions. The file groups include the supplied seed so a rebase preserves its binding and protocol fixes.

## Build and tools

Retain both architecture-specific targets upstream. Keep this package pinned to 120a-real. Do not copy discrete tuning into the GB10 preset. No converter, artifact recipe or benchmark source changed.

| Action and path | Mechanism |
|---|---|
| A `.containerignore`, A `Containerfile`, A `build_fedora.sh` | Limit build input, pin the two local CUDA stages, compile offline and ship both applications. |
| M `CMakeLists.txt`, M `cmake/InfernixTargets.cmake` | Accept the accelerated real target, select line info and separate the no-device test configuration. |
| M `cmake/GenerateBuildId.cmake` | Respect the product revision supplied to the container build. |
| A `cmake/SplitCudaLink.sh`, M `src/ops/CMakeLists.txt` | Link CUDA families separately and retain the shared VQ2 codebook group. |

## Core, artifact and runtime

Keep direct SSD and UMA policies separate. Merge upstream allocator or budget fixes while retaining measured device-specific defaults and the separate host and device ledgers.

| Action and path | Mechanism |
|---|---|
| M `src/artifact/file_io.cpp`, M `src/artifact/materializer.cpp` | Read SSD metadata directly and bound primary upload staging to two 8 MiB slots. |
| M `src/core/device.cu`, A `src/core/pinned_gate.cuh` | Share the bounded host publication wait across the existing upload and cached embedding. |
| A `src/core/direct_upload.h`, M `src/core/read_only_file_posix.cpp` | Protect aligned upload slots with events and handle non-sector EOF on direct reads. |
| A `src/core/ssd_weights.h` | Gate SSD features and validate both cache payload budgets. |
| M `src/runtime/engine/model_instance.cpp`, M `src/runtime/engine/qwen4_exp_instance.cpp` | Resolve SSD scoring residency, plan the row tiers and vision, and keep experts on the GPU. |
| M `src/runtime/speculative/gamma_downshift.h` | Make controller equality include its configuration under Clang. |

## Ops and quantization

Keep GB10 FP32 accumulation, launch bounds, 48-SM wave sizing and sliced-K policies. Accept upstream mathematical fixes with oracle checks. Never substitute RTX 5090 170-SM constants for this SFF or the GB10.

| Action and path | Mechanism |
|---|---|
| M `include/infernix/ops/ple.h`, M `src/ops/ple/ple.cu` | Define row selectors and fuse pinned or device row selection, byte-exact cache fill and scaled E4M3FN embedding. |

## Models, vision and MoE

Preserve GB10 full device residency and UMA access. Retain the SSD branch only for the selected discrete paths. Reconcile upstream changes to layer consumers, draft taps, capture shapes and accepted columns before reusing scratch or graph addresses.

| Action and path | Mechanism |
|---|---|
| M `src/models/inkling2/execution/dspark.cpp` | Defer device-specific sliding split queries until the drafter is planned. |
| M `src/models/qwen3_5/execution/vision_weight_stream.cpp`, M `src/models/qwen3_5/execution/vision_weight_stream.h` | Resolve physical segments per vision group and alternate direct uploads. |
| A `src/models/qwen3_5/load/vision_file.h`, M `src/models/qwen3_5/load/vision_overlay.cpp`, M `src/models/qwen3_5/load/vision_overlay.h` | Validate exact pinned coverage and retain file extents and weight geometry. |
| M `src/models/qwen3_5/frontend/chat_template.cpp`, M `src/models/qwen3_5/frontend/chat_template.h` | Probe whether the template spells disabled thinking off while preserving protocol none. |
| M `src/models/qwen4_exp/execution/forward.cpp`, M `src/models/qwen4_exp/execution/forward.h` | End the mixer scope before MoE, honor intermediate state-only calls and route cached embedding. |
| M `src/models/qwen4_exp/load.cpp`, M `src/models/qwen4_exp/model.h` | Detach direct vision objects, enforce SSD storage restrictions and release uploaded expert scales. |
| M `src/models/qwen4_exp/program/dflash2_program.cpp`, M `src/models/qwen4_exp/program/graph_set.cpp` | Capture proposal I/O and eligible acceptance paths with startup and replay sharing the same bodies. |
| M `src/models/qwen4_exp/program/ngram_volume.cpp`, M `src/models/qwen4_exp/program/ngram_volume.h` | Budget the four-way host Clock including metadata and keep it separate from registered UMA memory. |
| A `src/models/qwen4_exp/program/pair_width.h`, A `src/models/qwen4_exp/program/ple_directory.h` | Manage per-request acceptance, physical pair pricing and collision-safe, stream-ordered row transactions. |
| M `src/models/qwen4_exp/program/program.h`, M `src/models/qwen4_exp/program/program_impl.h` | Own the cache and controls, overlap prefill reads, preserve pause state and stage complete verification strides. |
| M `src/models/qwen4_exp/program/vision_program.cpp`, M `src/models/qwen4_exp/program/vision_window.h` | Bound temporary allocations by measured free memory, card ceiling and allocation granularity. |

## Serving and product references

Preserve external protocol behavior and the SSD storage policy. Merge upstream config and template fixes with the schema and profile tests.

| Action and path | Mechanism |
|---|---|
| M `src/serve/openai_chat_http.cpp`, M `src/serve/openai_responses_http.cpp`, M `src/serve/serve_options.cpp` | Retain stream correlation and no-store SSD responses. Explain cache controls in help. |
| M `README.md`, A `ARCHITECTURE.md`, A `VERIFY_RTX.md`, A `FINAL_SUMMARY.md` | Record the candidate, build identity, measured scope, limitations, live gates and ablations. |
| M `docs/cli.md`, M `docs/serving.md`, M `docs/perplexity.md`, M `docs/qwen3_8-flash-next.md` | Explain SSD exceptions to general volume, vision and causal scoring defaults. |

## Tests and qualification

Retain upstream CUDA and full-checkpoint qualification independently of the Fedora host suite. Keep exact raw and FP64 oracles when merging new kernels. The live GPU was excluded from this wave.

| Action and path | Mechanism |
|---|---|
| A `tests/models/qwen4_exp/test_ngram_volume_ssd_cache.cpp`, A `tests/models/qwen4_exp/test_ple_directory.cpp` | Check real direct volume bytes, host accounting, coalescing, arbitrary consumer order and aborts. |
| A `tests/models/qwen4_exp/test_pair_width.cpp`, M `tests/models/qwen4_exp/test_vision_window.cpp`, M `tests/models/qwen4_exp/tests.cmake` | Test independent lane limits, exhaustive first-rejection pricing and vision lease boundaries. |
| M `tests/ops/test_ple.cpp`, M `tests/runtime/test_draft_length.cpp` | Compile a captured CUDA embedding oracle and verify copied controller state. |
| M `tests/README.md`, A `tests/run_offline.sh`, A `tests/offline/CMakeLists.txt` | Require all 32 CPU cases and build the separate GPU checks without launching them. |
| A `tests/offline/configure.sh`, A `tests/offline/container.sh`, A `tests/offline/cubins.sh`, A `tests/offline/images.sh` | Pin manifests, isolate runs, record resource lifetimes and validate native-only linked cubins. |
| A `tests/offline/profile.sh`, A `tests/offline/test_profile.cpp`, A `tests/offline/test_stock_aio.cpp` | Check exact parser arguments, scoring residency and real multi-buffer direct I/O under stock seccomp. |
| A `tests/offline/test_vision_file.cpp`, A `tests/offline/test_workspace.cpp`, A `tests/offline/workspace.sh` | Check split vision bytes and compile the live stream and arena probes. |

## Wave 3 milestone on the discrete RTX branch

The Wave 3 milestone HEAD before this tracking entry is `6fca07701c3f454622797eff09f037dde4848e79`. Against `origin/main` at `cdb0b6a2be4c2d8b653a0e0d56c3074d4749a91c`, Git reports 107 changed files, 4,302 insertions and 504 deletions. The incremental range `ad06189b..6fca0770` contains 64 changed files, 1,672 insertions and 462 deletions, with one addition, 63 modifications and no deletions. The product revision is `cd138aae`. The integrated `cuda-kernel-toolkit/` is intentionally excluded from enumeration. The earlier sections retain the inherited seed and Wave 2 changes.

### Why these changes are target-specific

The owner's 70-SM discrete SM120a board is power-limited at 60 W during prefill. The PCIe boundary favors original PLE bytes in GDDR7 with host tags and a second Clock tier. Unequal request lengths make padding cost dense, expert and attention work. The discrete path packs the shorter row last, keeps state commits aligned with physical slots and overlaps the SSD reader with device work. The graph count adds a real memory and startup risk. The [release record](../../FINAL_SUMMARY.md) separates static checks from the outstanding live gates.

GB10 has 48 SMs and 128 GiB of unified LPDDR5X. Preserve zero staging, fully device-resident MoE and mapped PLE there. Its Grace 20-core big.LITTLE ARMv9.2 scheduling and bandwidth-limited decode amortization require separate threading and speculation settings. Preserve its 1:1 FP32 accumulation Tensor Core parity, `__vsub4` emulation, FMA contraction controls, sliced-K and launch bounds. Re-evaluate the wave counts on GB10 before importing any 70-SM or upstream 170-SM choices.

### Incremental files and rebase policy

Paths in braces denote the individual named files. The action codes here are relative to the Wave 2 HEAD. Earlier entries describe their status relative to upstream.

| Subsystem and changed paths | Mechanism and conflict resolution |
|---|---|
| M `src/core/ssd_weights.h`, `src/runtime/engine/qwen4_exp_instance.cpp`, `src/serve/serve_options.cpp` | Select 768 MiB per SSD payload, account for both directories, pinned proposal configuration and transfer commands, and expose the defaults. Retain the integrated memory plan on GB10. |
| M `include/infernix/ops/{context_kv_materialize,embedding,gated_delta_net,offloaded_sparse_moe,ple,qsa,speculative_round}.h` | Define live tail widths, packed controls, resident plan ownership, and embedding expansion. Keep conventional full batches valid. Adopt upstream validation fixes together with their callers. |
| M `src/models/qwen4_exp/execution/{dflash2.cpp,dflash2.h,forward.cpp,forward.h}` | Carry compact axes and keys through dense projections, joint QSA, PLE, GDN and drafter feature materialization. Preserve exact model and configuration fixes and keep semantic BF16 boundaries. |
| M `src/models/qwen4_exp/program/{dflash2_program.cpp,graph_set.cpp,pair_width.h,program_impl.h}` | Order rows, forecast from prior acceptance, enqueue graph families, overlap the reader, and invert the permutation for partial commit and immediate survivor promotion. Preserve Engine stop and publication rules, reproducibility and GB10-specific speculation defaults. |
| M `src/models/qwen4_exp/program/{ngram_volume.cpp,ngram_volume.h,ple_directory.h,vision_window.h}` | Use full Clock sets and two transactional device ways, attribute per-request traffic and cap discrete vision leases. Preserve the UMA mapped-volume path. |
| M `src/ops/kernel/{embed_gather,speculative_round}.cuh`, `src/ops/launcher/{embed_gather,speculative_round}.{cu,h}`, `src/ops/wrapper/{embedding,speculative_round}.cpp` | Fuse lookup and HC expansion and pack device IDs and positions from trained proposal ranks. Preserve slot, stride and active-column validation. |
| M `src/ops/context_kv_materialize/{context_kv_materialize.cpp,materialize.cu}`, `src/ops/linear_attention/gated_delta_net/{launch.h,recurrent.cu,recurrent.cuh,replay.cpp}` | Limit grouped KV work and recurrent recording to each row while preserving commit capacity. Keep exact fold order, upstream mathematical fixes and GB10 accumulation controls. |
| M `src/ops/ple/ple.cu`, `src/ops/qsa/{qsa.cu,qsa_prepare.cu,qsa_select.cu}` | Fuse verification gate and convolution by dilation phase and use live attention columns and pooled-key boundaries. Preserve normalized records, tight SM120a launch geometry and independent device gates. |
| M `src/ops/offloaded_sparse_moe/cuda/{moe_layer.cu,wide_expert.cu,wide_expert.h}` | Size small dispatch by all three CTA constraints. Fuse wide count, resident plan and inverse map production. Favor resident experts and preserve all CPU, streamed and non-eligible paths when reconciling upstream offload work. |
| M `Containerfile`, `tests/run_offline.sh`, `tests/offline/{CMakeLists.txt,images.sh,test_profile.cpp}`, A `tests/offline/test_packed_device.cpp` | Stamp and verify both native binaries, pin the locally available Clang fixture, and compile CUDA oracles separately from executable host coverage. Keep the two build targets distinct. |
| M `tests/models/qwen4_exp/{test_ngram_volume_ssd_cache.cpp,test_pair_width.cpp,test_ple_directory.cpp,test_vision_window.cpp}` | Exercise non-power-of-two sizing, traffic, collisions, aborts, layout inversion, survivor behavior and memory limits. Retain negative cases. |
| M `tests/ops/{test_context_kv_materialize.cpp,test_gated_delta_net_replay_record_conv.cpp,test_offloaded_moe_layer.cu,test_ple.cpp,test_qsa.cpp}` | Cover compact suffix boundaries, eager and captured execution, dispatch plans, independent numerical oracles and state isolation. Preserve checks when adapting upstream math. |
| M `ARCHITECTURE.md`, `VERIFY_RTX.md`, `FINAL_SUMMARY.md`, `README.md`, `docs/serving.md`, `tests/README.md` | Keep current release identity, cost accounting and matched validation protocol. No converter, artifact recipe or benchmark source changes in this milestone. |

## Wave 4 milestone on the discrete RTX branch

The release HEAD before this tracking entry is `4a58cb716e1e3a1123ca46d23035ebdb90912289` on `wave4-astra`. Against `origin/main` at `cdb0b6a2be4c2d8b653a0e0d56c3074d4749a91c`, Git reports 126 files changed, 6,057 insertions and 613 deletions. The incremental range `9f980e40..4a58cb71` contains 56 files changed, 1,929 insertions and 313 deletions, with 10 additions, 46 modifications and no deletions. Product revision `7e3938fd` and package revision `8d0b51fa` identify the tested build. The integrated `cuda-kernel-toolkit/` is intentionally excluded from file enumeration. Earlier entries retain the seed and previous milestones.

### Why these settings remain separate

The 60 W discrete SM120a board pays for PCIe transfers and on-demand SSD reads. Wave 3 verified 687 drafts at 100K against 485 on Opus while useful acceptances fell to 269 from 290. The current selector signal, separate concurrency histories, protected row tiers and fused GDN preparation target this particular mix of wasted verification and memory traffic. The [Wave 4 release record](../waves/WAVE_4_FINAL_SUMMARY.md) documents the inconclusive direct-I/O test and outstanding GPU and memory qualification.

GB10 has 48 SMs and 128 GiB of unified LPDDR5X. Favor zero staging and fully device-resident MoE there. Grace's 20-core big.LITTLE ARMv9.2 scheduling needs its own CPU worker policy. Memory-bandwidth-bound decode changes the value of multi-token amortization and the appropriate speculative lengths. Preserve the 1:1 FP32 Tensor Core accumulation choice, `__vsub4` emulation and FMA contraction controls. Keep GB10's sliced-K, launch bounds and wave sizing through upstream 170-SM or discrete RTX conflicts. On Strix Halo gfx1151, test the scheduling ideas separately from PTX, cache duplication and CUDA launch geometry.

### Incremental files and default conflict resolution

Paths in braces denote individual files. Actions are relative to the Wave 3 HEAD. Accept upstream mathematics, configuration and interface fixes with the corresponding route, oracle and resource adaptations.

| Subsystem and paths | Mechanism and rebase rule |
|---|---|
| M `src/core/ssd_weights.h`, M `src/runtime/engine/qwen4_exp_instance.cpp`, M `src/serve/serve_options.cpp` | Raise host Clock to 1,024 MiB and charge the compact directory and optional first-touch bitmap. Preserve GB10 mapped PLE and integrated-device defaults. |
| M `include/infernix/ops/{candidate_selector,gated_delta_net,speculative_round}.h` | Expose optional independent confidence, full proposal permutation and convolved chunk preparation. Keep represented inputs and shape checks synchronized with native implementations. |
| M `src/models/qwen4_exp/execution/{dflash2.h,forward.cpp}` | Pass the extra confidence plane and select fused GDN only for eligible SSD prefill. Keep upstream mathematical fixes and GB10 accumulation policy. |
| M `src/models/qwen4_exp/program/{dflash2_program.cpp,pair_width.h,program_impl.h}` | Cut by current confidence and measured per-lane PLE cost, preserve the original graph keys, and carry the row permutation through acceptance, accounting and partial commits. Preserve Engine publication and reproducible behavior. Refit UMA prices independently. |
| A `src/models/qwen4_exp/program/{ple_access.h,ple_reader.h}`, M `src/models/qwen4_exp/program/{ngram_volume.cpp,ngram_volume.h,ple_directory.h}` | Classify demand before miss filtering, serialize anchor and exact reads, protect one GPU way and favor demand in Clock, reuse pending tags and count first touches. Keep opt-in reader fanout separate from Grace thread defaults. Preserve pin, abort and immutable-byte semantics. |
| M `src/ops/candidate_selector/bf16/candidate_selector_path.cu`, M `src/ops/wrapper/candidate_selector.cpp` | Run the optional greedy walk without consuming random draws or changing sparse laws. Preserve upstream sampler fixes and tie rules. |
| M `src/ops/kernel/speculative_round.cuh`, M `src/ops/launcher/speculative_round.{cu,h}`, M `src/ops/wrapper/speculative_round.cpp` | Swap both token rows and complete candidate and probability planes. Resolve layout or width changes consistently with caller and exact oracle. |
| M `src/ops/linear_attention/gated_delta_net/gated_delta_net.cpp`, M `src/ops/linear_attention/gated_delta_net/chunked/{launch.h,prepare.cu}` | Move four-tap convolution into shared preparation while preserving BF16 boundaries and delayed history publication. Preserve GB10 FP32 parity, contraction controls and launch bounds. |
| M `src/ops/ple/ple.cu` | Use aligned wide pinned control loads and native BF16 stores with the original gate and scale. Confirm each target's memory semantics and generated ISA before enabling. |
| M `Containerfile`, M `build_fedora.sh`, M `tests/run_offline.sh`, M `tests/offline/{CMakeLists.txt,container.sh,cubins.sh,images.sh}` | Package both products under the Wave 4 identity, check exactly 74 native cubins, cap rootless memory, pin an available Clang fixture and build the live oracles. Keep these discrete pins isolated from GB10 builds. |
| M `tests/models/qwen4_exp/{test_ngram_volume_ssd_cache.cpp,test_pair_width.cpp,test_ple_directory.cpp}` | Exercise scan pollution, exact randomized payloads, direct-reader sampling, censored calibration, recovery, slot aliasing and reader ordering. Preserve byte and work checks when adapting storage code. |
| M `tests/offline/{test_packed_device.cpp,test_profile.cpp}`, M `tests/ops/{test_candidate_selector.cpp,test_gated_delta_net.cpp,test_ple.cpp}` | Check production defaults, proposal swaps, FP64 selector and GDN references, state boundaries and aligned or offset FP8 expansion. Preserve the separate host and live gates. |
| M `ARCHITECTURE.md`, M `FINAL_SUMMARY.md`, M `README.md`, M `VERIFY_RTX.md`, M `docs/maintainer/dflash.md`, M `docs/serving.md`, M `tests/README.md` | Keep the current architecture, release evidence, exact live protocol and platform-specific controls together. Preserve honest offline scope and adverse results. |
| A `docs/waves/WAVE_{1,2,3,4}_{ARCHITECTURE,FINAL_SUMMARY}.md` | Archive the prior root documents verbatim and the Wave 4 record with local links. Keep historical content immutable. No converter, quantization recipe, checkpoint or benchmark source changed in this milestone. |
