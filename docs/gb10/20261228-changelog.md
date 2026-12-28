# 2026-12-28 · Astra Wave 5 and GB10 rebase notes

## Range and scope

The upstream base is `origin/main` at `cdb0b6a2be4c2d8b653a0e0d56c3074d4749a91c`. The milestone HEAD immediately before this tracking entry is `2cfd0bb28c5e041af93b4ed03bc2c9ffa915e528`. The packaged product revision is `afe5bfe2955fec12c5c845f525343ce12263e4ef`.

* Upstream through milestone including the SSD seed and all wave records, 143 files changed, 7268 insertions(+), 774 deletions(-).
* Wave 4 head `38751ca0805a17c0fe3c526b5c68bdbb8c8c5dfe` through milestone, 44 files changed, 1436 insertions(+), 417 deletions(-).
* The integrated `cuda-kernel-toolkit/` is intentionally excluded from file enumeration. It has no changes in this range. A marks additions, M modifications and D deletions relative to upstream. **Bold paths** were touched in Wave 5. All other paths remain part of the cumulative rebase surface.

The offline evidence and outstanding live gates are in [the Wave 5 release record](../waves/WAVE_5_FINAL_SUMMARY.md). The [design](../waves/WAVE_5_ARCHITECTURE.md) documents the two-term prefill consumers, register schedules, split reads, host charge and C2 changes. Earlier decisions are in [the preceding entry](20261227-changelog.md).

## Why retain architecture-specific choices

GB10 has 48 SMs and a 128 GiB unified LPDDR5X pool. Keep its wave sizing, zero-staging mapped paths and fully device-resident MoE defaults when upstream assumes 170 SMs or host offload. Grace's 20-core big.LITTLE ARMv9.2 CPU calls for its own thread counts and affinity measurements. GB10 has 1:1 FP32 accumulation throughput on the relevant Tensor Core path. Preserve FP32 accumulation, `__vsub4` emulation and FMA contraction controls. Bandwidth-bound decode makes amortization useful but changes the best draft length and sliced-K schedule.

The 60 W SM120a target has a discrete 24,467 MiB GDDR7 ECC pool and an SSD-resident PLE volume. Wave 4 left only 205.2 MiB of cgroup headroom on this host. Wave 5 pays for the smaller host tier by accepting potential additional misses. Its dual reader only helps if rows actually require storage. GB10 and gfx1151 can instead exploit UMA residency. Carry over the arithmetic, pitch and transaction invariants. Retune register lifetimes, reader count, cache capacity and speculative costs per device.

## Build, converter and tools

Keep separate SM121a and SM120a targets and the original GB10 build path. Accept upstream toolchain fixes while preserving the explicit native-only package gate. No converter recipe, artifact encoding or benchmark program changed.

| Action and path | Mechanism |
|---|---|
| A `.containerignore`, **A `Containerfile`**, A `build_fedora.sh` | Pin the offline CUDA bases, restrict build inputs, label the package and install both tools. |
| M `CMakeLists.txt`, M `cmake/GenerateBuildId.cmake`, M `cmake/InfernixTargets.cmake`, A `cmake/SplitCudaLink.sh`, M `src/ops/CMakeLists.txt` | Stamp build identity and bound device linking by module with the VQ2 codebook linked to its consumers. |

## In-tree interfaces, core, artifact and runtime

Keep the GPU and host ledgers distinct on RTX. Preserve mapped UMA defaults on GB10. Merge upstream validation, scheduling and accounting fixes with the appropriate platform-specific policy.

| Action and path | Mechanism |
|---|---|
| M `include/infernix/ops/candidate_selector.h`, **M `include/infernix/ops/speculative_round.h`** | Expose independent confidence, complete proposal swaps, compact verification and the wider sparse law pitch. |
| **M `include/infernix/ops/linear.h`**, **M `include/infernix/ops/linear_swiglu.h`** | Define eligibility, operand shapes and caller-owned scratch for the two epilogue consumers. |
| M `include/infernix/ops/embedding.h`, M `include/infernix/ops/offloaded_sparse_moe.h`, M `include/infernix/ops/ple.h` | Specify expanded embeddings, row transfers and resident routing plans. |
| M `include/infernix/ops/context_kv_materialize.h`, M `include/infernix/ops/gated_delta_net.h`, M `include/infernix/ops/qsa.h` | Keep recording, fused prefill and compact physical-column contracts consistent. |
| M `src/artifact/file_io.cpp`, M `src/artifact/materializer.cpp`, A `src/core/direct_upload.h`, M `src/core/read_only_file_posix.cpp` | Use bounded direct upload and aligned I/O, handle the end of a file and reuse asynchronous contexts. |
| M `src/core/device.cu`, A `src/core/pinned_gate.cuh` | Share the stream-ordered publication gate across upload and PLE consumers. |
| **A `src/core/ssd_weights.h`** | Keep RTX mode explicit and select 640 MiB of prefaulted host Clock rows. |
| M `src/runtime/engine/model_instance.cpp`, M `src/runtime/engine/qwen4_exp_instance.cpp` | Resolve scoring residency, plan PLE and vision and keep experts device resident. |
| M `src/runtime/speculative/gamma_downshift.h` | Include controller configuration in equality under Clang. |

## Models, experts and PLE

Prefer GB10 resident MoE and mapped memory when resolving offload conflicts. Accept upstream model mathematics, configuration and template fixes with adaptations. Preserve verified-prefix identity, abort cleanup and the request-invariant route.

| Action and path | Mechanism |
|---|---|
| M `src/models/inkling2/execution/dspark.cpp` | Defer device-specific sliding split queries until drafter planning. |
| M `src/models/qwen3_5/frontend/chat_template.cpp`, M `src/models/qwen3_5/frontend/chat_template.h` | Probe disabled-thinking spelling without changing protocol semantics. |
| M `src/models/qwen3_5/execution/vision_weight_stream.cpp`, M `src/models/qwen3_5/execution/vision_weight_stream.h`, A `src/models/qwen3_5/load/vision_file.h`, M `src/models/qwen3_5/load/vision_overlay.cpp`, M `src/models/qwen3_5/load/vision_overlay.h` | Carry optional file-backed vision objects through binding and streaming. |
| M `src/models/qwen4_exp/load.cpp`, M `src/models/qwen4_exp/model.h` | Own the detached vision data, enforce residency and release uploaded expert scales. |
| M `src/models/qwen4_exp/execution/dflash2.cpp`, M `src/models/qwen4_exp/execution/dflash2.h` | Bind the independent greedy confidence plane alongside the sampled proposal. |
| **M `src/models/qwen4_exp/execution/forward.cpp`**, M `src/models/qwen4_exp/execution/forward.h` | Compose the GDN and shared-down pack routes in the prefill arena alongside earlier packed QSA, PLE and MoE work. |
| **M `src/models/qwen4_exp/program/dflash2_program.cpp`**, M `src/models/qwen4_exp/program/graph_set.cpp`, **A `src/models/qwen4_exp/program/pair_width.h`** | Reuse one evidenced C2 depth, start immutable anchor reads, retain the law pitch and invert lane permutations at commit. |
| **M `src/models/qwen4_exp/program/ngram_volume.cpp`**, **M `src/models/qwen4_exp/program/ngram_volume.h`** | Merge sorted cold blocks, keep the direct-I/O rings disjoint and fill the smaller Clock once per selected batch. |
| A `src/models/qwen4_exp/program/ple_access.h`, A `src/models/qwen4_exp/program/ple_directory.h`, A `src/models/qwen4_exp/program/ple_reader.h` | Protect demand, count first touches, reserve GPU victims transactionally and join bounded reader work. |
| M `src/models/qwen4_exp/program/program.h`, **M `src/models/qwen4_exp/program/program_impl.h`** | Own scratch and readers, stage compact columns, account for shared reads and expose early work, join time and repeat counts. |
| M `src/models/qwen4_exp/program/vision_program.cpp`, M `src/models/qwen4_exp/program/vision_window.h` | Bound the streamed upload window by measured free memory, the card ceiling and allocation granularity. |

## Ops and quantization

Keep the GB10 sliced-K and launch bounds. Restrict shorter live ranges to SM120 and measure linked code after rebasing. Preserve FP32 accumulation, semantic BF16 casts and both residual terms. Accept upstream numerical fixes and repeat the independent oracles.

| Action and path | Mechanism |
|---|---|
| **A `src/ops/common/sm120_spills.cuh`**, **M `src/ops/linear_swiglu/q8/q8_linear_swiglu_stream_pair.cu`**, **M `src/ops/qsa/qsa.cu`**, **M `src/ops/resident_moe/resident_moe.cu`** | Gate the nine-chunk Q8 lead, interleaved Q4 dots and three QSA panels on SM120 without relaxing CTA floors. |
| **A `src/ops/common/rmsnorm_row.cuh`**, **A `src/ops/common/silu_mul_pair.cuh`**, **M `src/ops/kernel/rmsnorm.cuh`**, **M `src/ops/kernel/silu_and_mul.cuh`** | Share the standalone RMS warp reduction and BF16 SwiGLU product with the packers. |
| **M `src/ops/linear/nvfp4/nvfp4_a4.cu`**, **M `src/ops/linear/nvfp4/nvfp4_a4_quantize.cuh`**, **M `src/ops/linear/nvfp4/nvfp4_dispatch.cpp`**, **M `src/ops/linear/nvfp4/nvfp4_dispatch.h`** | Stage whole BF16 heads and products in shared memory and feed the original two-term tiled TMA consumer. |
| **M `src/ops/kernel/speculative_round.cuh`**, **M `src/ops/launcher/speculative_round.cu`**, M `src/ops/launcher/speculative_round.h`, **M `src/ops/wrapper/speculative_round.cpp`** | Pass physical rank pitch only to probability lookups and preserve tight tree chains, RNG, swaps and commit semantics. |
| M `src/ops/candidate_selector/bf16/candidate_selector_path.cu`, M `src/ops/wrapper/candidate_selector.cpp` | Generate confidence independently of the sampled draw. |
| M `src/ops/kernel/embed_gather.cuh`, M `src/ops/launcher/embed_gather.cu`, M `src/ops/launcher/embed_gather.h`, M `src/ops/ple/ple.cu`, M `src/ops/wrapper/embedding.cpp` | Expand embeddings directly and gather PLE from staged or cached sources with vectorized stores. |
| M `src/ops/context_kv_materialize/context_kv_materialize.cpp`, M `src/ops/context_kv_materialize/materialize.cu`, M `src/ops/qsa/qsa_prepare.cu`, M `src/ops/qsa/qsa_select.cu` | Prepare grouped attention inputs and materialize only valid packed columns. |
| M `src/ops/linear_attention/gated_delta_net/chunked/launch.h`, M `src/ops/linear_attention/gated_delta_net/chunked/prepare.cu`, M `src/ops/linear_attention/gated_delta_net/gated_delta_net.cpp`, M `src/ops/linear_attention/gated_delta_net/launch.h`, M `src/ops/linear_attention/gated_delta_net/recurrent.cu`, M `src/ops/linear_attention/gated_delta_net/recurrent.cuh`, M `src/ops/linear_attention/gated_delta_net/replay.cpp` | Fuse convolution into prefill preparation and preserve the exact recorded suffix state. |
| M `src/ops/offloaded_sparse_moe/cuda/moe_layer.cu`, M `src/ops/offloaded_sparse_moe/cuda/wide_expert.cu`, M `src/ops/offloaded_sparse_moe/cuda/wide_expert.h` | Plan resident routing, inverse scatter and wide expert jobs for compact token batches. |

## Serving and product references

Preserve advertised protocol behavior and the same public Engine for generation and scoring. Keep SSD settings specific to the RTX profile. Archive wave records unchanged when updating live guidance.

| Action and path | Mechanism |
|---|---|
| M `src/serve/openai_chat_http.cpp`, M `src/serve/openai_responses_http.cpp`, **M `src/serve/serve_options.cpp`** | Keep stream correlation, SSD response policy and help for both cache budgets. |
| M `docs/cli.md`, **M `docs/maintainer/dflash.md`**, M `docs/perplexity.md`, M `docs/qwen3_8-flash-next.md`, **M `docs/serving.md`** | Explain residency, controller behavior, scoring and request counter attribution. |
| **A `ARCHITECTURE.md`**, **A `FINAL_SUMMARY.md`**, **M `README.md`**, **A `VERIFY_RTX.md`** | Publish the current package identity, controlled comparisons, quality gates and architecture. |
| A `docs/gb10/20261227-changelog.md`, A `docs/waves/WAVE_1_ARCHITECTURE.md`, A `docs/waves/WAVE_1_FINAL_SUMMARY.md`, A `docs/waves/WAVE_2_ARCHITECTURE.md`, A `docs/waves/WAVE_2_FINAL_SUMMARY.md`, A `docs/waves/WAVE_3_ARCHITECTURE.md`, A `docs/waves/WAVE_3_FINAL_SUMMARY.md`, A `docs/waves/WAVE_4_ARCHITECTURE.md`, A `docs/waves/WAVE_4_FINAL_SUMMARY.md`, **A `docs/waves/WAVE_5_ARCHITECTURE.md`**, **A `docs/waves/WAVE_5_FINAL_SUMMARY.md`** | Retain the immutable historical records and dated branch accounting. |

## Tests and benchmarks

Keep real host tests separate from CUDA qualification and require a matched workload before accepting a speed claim. Preserve upstream oracle improvements and reapply packed-tail and recovery coverage. No inference benchmark source changed.

| Action and path | Mechanism |
|---|---|
| **M `tests/README.md`**, **A `tests/offline/CMakeLists.txt`**, A `tests/offline/configure.sh`, A `tests/offline/container.sh`, A `tests/offline/cubins.sh`, **A `tests/offline/images.sh`**, A `tests/offline/profile.sh`, A `tests/offline/workspace.sh`, **A `tests/run_offline.sh`** | Pin test images, check both installed products and reject skipped offline tests. |
| **A `tests/offline/test_gdn_pair.cpp`**, **A `tests/offline/test_profile.cpp`** | Verify the active profile and route boundaries, compile the represented-input FP64 and exact-composition oracles. |
| A `tests/offline/test_packed_device.cpp`, A `tests/offline/test_stock_aio.cpp`, A `tests/offline/test_vision_file.cpp`, A `tests/offline/test_workspace.cpp` | Check native direct I/O, file-backed vision, packed graph layouts and arena capacity. |
| **A `tests/models/qwen4_exp/test_ngram_volume_ssd_cache.cpp`**, **A `tests/models/qwen4_exp/test_pair_width.cpp`** | Exercise duplicate and failed reads, synthetic ABBA memory and paired burst probes, bounded depth reuse and invalid confidence. |
| A `tests/models/qwen4_exp/test_ple_directory.cpp`, M `tests/models/qwen4_exp/test_vision_window.cpp`, M `tests/models/qwen4_exp/tests.cmake`, M `tests/runtime/test_draft_length.cpp` | Protect directory transactions, vision bounds, test registration and acceptance pricing. |
| **M `tests/ops/test_speculative_round.cpp`** | Poison unused law ranks and check both tokenwise and block acceptance against the independent oracle. |
| M `tests/ops/test_candidate_selector.cpp`, M `tests/ops/test_context_kv_materialize.cpp`, M `tests/ops/test_gated_delta_net.cpp`, M `tests/ops/test_gated_delta_net_replay_record_conv.cpp`, M `tests/ops/test_offloaded_moe_layer.cu`, M `tests/ops/test_ple.cpp`, M `tests/ops/test_qsa.cpp` | Protect independent selection, packed KV writes, recurrent state, PLE row bytes, attention and expert routing. |

# 2026-12-28 · Astra Wave 6 and GB10 rebase notes

## Range and scope

The upstream base is `origin/main` at `cdb0b6a2be4c2d8b653a0e0d56c3074d4749a91c`. Milestone HEAD before appending this tracking entry is `1659ff20c0bae41ea7ccb83cde73795baa70ec94`. The packaged product revision is `a6ec09270de6a715e69ce1c8b9ba4956f2d61ae6`.

* Upstream through milestone including the SSD seed and historical wave records, 156 files changed, 8690 insertions(+), 843 deletions(-).
* Wave 5 head `3834604abb6b6a4bcd80e7f948955e3ec73b969d` through milestone, 57 files changed, 1666 insertions(+), 414 deletions(-).
* The integrated `cuda-kernel-toolkit/` is intentionally excluded from file enumeration. It has no changes in this range. A, M and D indicate additions, modifications and deletions relative to upstream. **Bold paths** changed in Wave 6. The preceding Wave 5 entry remains intact.

The [release record](../waves/WAVE_6_FINAL_SUMMARY.md) separates offline observations from open live gates. The [design](../waves/WAVE_6_ARCHITECTURE.md) covers exact tags, admission, anchor ownership, speculative decisions, packing and the resident expert plans.

## Why retain architecture-specific choices

GB10 uses 48 SMs and a unified 128 GiB LPDDR5X pool. Keep its wave sizing, zero-staging mapped paths and fully device-resident MoE over upstream 170-SM constants and host offloading. Grace has 20 big.LITTLE ARMv9.2 cores. Measure CPU thread counts and affinity independently. Its Tensor Core FP32 accumulation throughput has 1:1 parity with FP16 accumulation for the relevant path. Prefer FP32 accumulation and preserve `__vsub4` emulation and FMA contraction safeguards. Bandwidth-bound decode rewards amortization, with different speculative widths and sliced-K schedules from the discrete card.

The 60 W SM120a target has 24,467 MiB of GDDR7 ECC and a 20.48 GB SSD PLE table. Its 832 MiB host tier, 768 MiB GPU tier and latency pricing address this particular capacity and I/O path. Reuse exact tags, bounded read ownership and mathematical boundaries on GB10 or gfx1151. Prefer resident tables where UMA permits. Re-measure native launch shapes, page policy and synchronization costs. The offline checks do not qualify a speed or quality claim on any GPU.

## Build, converter and tools

Keep separate SM121a and SM120a targets and the original GB10 build path. Accept upstream toolchain fixes while preserving the explicit native-only package gate. No converter recipe, artifact encoding or benchmark program changed.

| Action and path | Mechanism |
|---|---|
| A `.containerignore`, **A `Containerfile`**, A `build_fedora.sh` | Pin the offline CUDA bases, restrict build inputs, label the package and install both tools. |
| M `CMakeLists.txt`, M `cmake/GenerateBuildId.cmake`, M `cmake/InfernixTargets.cmake`, A `cmake/SplitCudaLink.sh`, M `src/ops/CMakeLists.txt` | Stamp build identity and bound device linking by module with the VQ2 codebook linked to its consumers. |

## In-tree interfaces, core, artifact and runtime

Keep the GPU and host ledgers distinct on RTX. Preserve mapped UMA defaults on GB10. Merge upstream validation, scheduling and accounting fixes with the appropriate platform-specific policy.

| Action and path | Mechanism |
|---|---|
| M `include/infernix/ops/candidate_selector.h`, M `include/infernix/ops/speculative_round.h` | Expose independent confidence, complete proposal swaps, compact verification and the wider sparse law pitch. |
| M `include/infernix/ops/linear.h`, M `include/infernix/ops/linear_swiglu.h` | Define eligibility, operand shapes and caller-owned scratch for the two epilogue consumers. |
| **M `include/infernix/ops/embedding.h`**, **M `include/infernix/ops/offloaded_sparse_moe.h`**, M `include/infernix/ops/ple.h`, **M `include/infernix/ops/rmsnorm_rope.h`** | Specify expanded and masked embeddings, cached rotations, row transfers and resident routing plans. |
| M `include/infernix/ops/context_kv_materialize.h`, M `include/infernix/ops/gated_delta_net.h`, M `include/infernix/ops/qsa.h` | Keep recording, fused prefill and compact physical-column contracts consistent. |
| M `src/artifact/file_io.cpp`, M `src/artifact/materializer.cpp`, A `src/core/direct_upload.h`, **M `src/core/read_only_file.h`**, **M `src/core/read_only_file_posix.cpp`** | Use bounded direct upload and aligned I/O, handle final blocks, reuse asynchronous contexts and retain complete batches in input order. |
| M `src/core/device.cu`, A `src/core/pinned_gate.cuh` | Share the stream-ordered publication gate across upload and PLE consumers. |
| **M `src/core/host_memory.cpp`**, **M `src/core/host_memory.h`** | Allow small-page lazy backing for the CPU-only sparse Clock while retaining dense mapped memory elsewhere. |
| **A `src/core/ssd_weights.h`** | Keep RTX mode explicit and select 832 MiB of host Clock rows with opt-in census. |
| M `src/runtime/engine/model_instance.cpp`, **M `src/runtime/engine/qwen4_exp_instance.cpp`** | Resolve scoring residency, charge exact tags, optional census, the independent anchor ring and vision and keep experts device resident. |
| M `src/runtime/speculative/gamma_downshift.h` | Include controller configuration in equality under Clang. |

## Models, experts and PLE

Prefer GB10 resident MoE and mapped memory when resolving offload conflicts. Accept upstream model mathematics, configuration and template fixes with adaptations. Preserve verified-prefix identity, abort cleanup and the request-invariant route.

| Action and path | Mechanism |
|---|---|
| M `src/models/inkling2/execution/dspark.cpp` | Defer device-specific sliding split queries until drafter planning. |
| M `src/models/qwen3_5/frontend/chat_template.cpp`, M `src/models/qwen3_5/frontend/chat_template.h` | Probe disabled-thinking spelling without changing protocol semantics. |
| M `src/models/qwen3_5/execution/vision_weight_stream.cpp`, M `src/models/qwen3_5/execution/vision_weight_stream.h`, A `src/models/qwen3_5/load/vision_file.h`, M `src/models/qwen3_5/load/vision_overlay.cpp`, M `src/models/qwen3_5/load/vision_overlay.h` | Carry optional file-backed vision objects through binding and streaming. |
| M `src/models/qwen4_exp/load.cpp`, M `src/models/qwen4_exp/model.h` | Own the detached vision data, enforce residency and release uploaded expert scales. |
| **M `src/models/qwen4_exp/execution/dflash2.cpp`**, M `src/models/qwen4_exp/execution/dflash2.h` | Bind independent confidence, combine mask selection with row gather and keep one FP32 rotation table per proposal. |
| **M `src/models/qwen4_exp/execution/forward.cpp`**, M `src/models/qwen4_exp/execution/forward.h` | Compose GDN and shared-down packs, QSA, PLE and MoE. Isolate ordered accumulation in a diagnostic arm. |
| **M `src/models/qwen4_exp/program/dflash2_program.cpp`**, M `src/models/qwen4_exp/program/graph_set.cpp`, **A `src/models/qwen4_exp/program/pair_width.h`** | Allow one bounded cold forecast, recheck cross-round block hints, retain law pitch and restore lane order. |
| **M `src/models/qwen4_exp/program/ngram_volume.cpp`**, **M `src/models/qwen4_exp/program/ngram_volume.h`** | Merge cold blocks, retain immutable hints on a disjoint ring and fill exact, way-major Clock storage once per batch. |
| A `src/models/qwen4_exp/program/ple_access.h`, **A `src/models/qwen4_exp/program/ple_directory.h`**, A `src/models/qwen4_exp/program/ple_reader.h` | Protect both ways for decode and repeated references, stage bypasses, reserve compact tags transactionally and join work. |
| M `src/models/qwen4_exp/program/program.h`, **M `src/models/qwen4_exp/program/program_impl.h`** | Own scratch and readers, stage compact columns, account for shared reads and issue committed anchors and expose replacements, bypasses, hint reuse and cold cuts. |
| M `src/models/qwen4_exp/program/vision_program.cpp`, M `src/models/qwen4_exp/program/vision_window.h` | Bound the streamed upload window by measured free memory, the card ceiling and allocation granularity. |

## Ops and quantization

Keep the GB10 sliced-K and launch bounds. Restrict shorter live ranges to SM120 and measure linked code after rebasing. Preserve FP32 accumulation, semantic BF16 casts and both residual terms. Accept upstream numerical fixes and repeat the independent oracles.

| Action and path | Mechanism |
|---|---|
| A `src/ops/common/sm120_spills.cuh`, M `src/ops/linear_swiglu/q8/q8_linear_swiglu_stream_pair.cu`, M `src/ops/qsa/qsa.cu`, M `src/ops/resident_moe/resident_moe.cu` | Gate the nine-chunk Q8 lead, interleaved Q4 dots and three QSA panels on SM120 without relaxing CTA floors. |
| A `src/ops/common/rmsnorm_row.cuh`, A `src/ops/common/silu_mul_pair.cuh`, M `src/ops/kernel/rmsnorm.cuh`, M `src/ops/kernel/silu_and_mul.cuh` | Share the standalone RMS warp reduction and BF16 SwiGLU product with the packers. |
| **M `src/ops/linear/nvfp4/nvfp4_a4.cu`**, **M `src/ops/linear/nvfp4/nvfp4_a4_quantize.cuh`**, **M `src/ops/linear/nvfp4/nvfp4_a4_tma_launch.h`**, **M `src/ops/linear/nvfp4/nvfp4_dispatch.cpp`**, M `src/ops/linear/nvfp4/nvfp4_dispatch.h`, **M `src/ops/linear/nvfp4/nvfp4_launch.cuh`** | Stage BF16 GDN heads, keep shared products in warp registers and feed both terms to size-matched TMA panels down to 52 columns. |
| M `src/ops/kernel/speculative_round.cuh`, M `src/ops/launcher/speculative_round.cu`, M `src/ops/launcher/speculative_round.h`, M `src/ops/wrapper/speculative_round.cpp` | Pass physical rank pitch only to probability lookups and preserve tight tree chains, RNG, swaps and commit semantics. |
| M `src/ops/candidate_selector/bf16/candidate_selector_path.cu`, M `src/ops/wrapper/candidate_selector.cpp` | Generate confidence independently of the sampled draw. |
| **M `src/ops/kernel/embed_gather.cuh`**, **M `src/ops/launcher/embed_gather.cu`**, **M `src/ops/launcher/embed_gather.h`**, M `src/ops/ple/ple.cu`, **M `src/ops/wrapper/embedding.cpp`** | Expand embeddings, prepare masked draft rows and rotations, and gather PLE with vectorized stores. |
| M `src/ops/context_kv_materialize/context_kv_materialize.cpp`, M `src/ops/context_kv_materialize/materialize.cu`, M `src/ops/qsa/qsa_prepare.cu`, M `src/ops/qsa/qsa_select.cu` | Prepare grouped attention inputs and materialize only valid packed columns. |
| M `src/ops/linear_attention/gated_delta_net/chunked/launch.h`, M `src/ops/linear_attention/gated_delta_net/chunked/prepare.cu`, M `src/ops/linear_attention/gated_delta_net/gated_delta_net.cpp`, M `src/ops/linear_attention/gated_delta_net/launch.h`, M `src/ops/linear_attention/gated_delta_net/recurrent.cu`, M `src/ops/linear_attention/gated_delta_net/recurrent.cuh`, M `src/ops/linear_attention/gated_delta_net/replay.cpp` | Fuse convolution into prefill preparation and preserve the exact recorded suffix state. |
| **M `src/ops/rmsnorm_rope/kernel.cuh`**, **M `src/ops/rmsnorm_rope/launch.cu`**, **M `src/ops/rmsnorm_rope/launch.h`**, **M `src/ops/rmsnorm_rope/rmsnorm_rope.cpp`** | Reuse proposal-local FP32 rotations in the D128 Q/K norm while retaining the original head reduction and BF16 cast. |
| **M `src/ops/offloaded_sparse_moe/cuda/moe_layer.cu`**, **M `src/ops/offloaded_sparse_moe/cuda/wide_expert.cu`**, **M `src/ops/offloaded_sparse_moe/cuda/wide_expert.h`** | Plan resident jobs inside short dispatch and combine prefill inverse scatter with token quantization. |

## Serving and product references

Preserve advertised protocol behavior and the same public Engine for generation and scoring. Keep SSD settings specific to the RTX profile. Archive wave records unchanged when updating live guidance.

| Action and path | Mechanism |
|---|---|
| M `src/serve/openai_chat_http.cpp`, M `src/serve/openai_responses_http.cpp`, **M `src/serve/serve_options.cpp`** | Keep stream correlation, SSD response policy and help for both cache budgets. |
| **M `docs/cli.md`**, **M `docs/maintainer/dflash.md`**, M `docs/perplexity.md`, **M `docs/qwen3_8-flash-next.md`**, **M `docs/serving.md`** | Explain residency, controller behavior, scoring and request counter attribution. |
| **A `ARCHITECTURE.md`**, **A `FINAL_SUMMARY.md`**, **M `README.md`**, **A `VERIFY_RTX.md`** | Publish the current package identity, controlled comparisons, quality gates and architecture. |
| A `docs/gb10/20261227-changelog.md`, A `docs/gb10/20261228-changelog.md`, A `docs/waves/WAVE_1_ARCHITECTURE.md`, A `docs/waves/WAVE_1_FINAL_SUMMARY.md`, A `docs/waves/WAVE_2_ARCHITECTURE.md`, A `docs/waves/WAVE_2_FINAL_SUMMARY.md`, A `docs/waves/WAVE_3_ARCHITECTURE.md`, A `docs/waves/WAVE_3_FINAL_SUMMARY.md`, A `docs/waves/WAVE_4_ARCHITECTURE.md`, A `docs/waves/WAVE_4_FINAL_SUMMARY.md`, A `docs/waves/WAVE_5_ARCHITECTURE.md`, A `docs/waves/WAVE_5_FINAL_SUMMARY.md`, **A `docs/waves/WAVE_6_ARCHITECTURE.md`**, **A `docs/waves/WAVE_6_FINAL_SUMMARY.md`** | Retain the immutable historical records and dated branch accounting. |

## Tests and benchmarks

Keep real host tests separate from CUDA qualification and require a matched workload before accepting a speed claim. Preserve upstream oracle improvements and reapply packed-tail and recovery coverage. No inference benchmark source changed.

| Action and path | Mechanism |
|---|---|
| **M `tests/README.md`**, **A `tests/offline/CMakeLists.txt`**, A `tests/offline/configure.sh`, A `tests/offline/container.sh`, A `tests/offline/cubins.sh`, **A `tests/offline/images.sh`**, A `tests/offline/profile.sh`, A `tests/offline/workspace.sh`, **A `tests/run_offline.sh`** | Pin test images, check both installed products and reject skipped offline tests. |
| **A `tests/offline/test_gdn_pair.cpp`**, **A `tests/offline/test_profile.cpp`** | Verify the active profile and route boundaries, compile the represented-input FP64 and exact-composition oracles. |
| **A `tests/offline/test_packed_device.cpp`**, **A `tests/offline/test_stock_aio.cpp`**, A `tests/offline/test_vision_file.cpp`, A `tests/offline/test_workspace.cpp` | Check native direct I/O, file-backed vision, packed graph replay with swapped anchors, masked rotations and arena capacity. |
| **A `tests/models/qwen4_exp/test_ngram_volume_ssd_cache.cpp`**, **A `tests/models/qwen4_exp/test_pair_width.cpp`** | Exercise duplicate and failed reads, dense and sparse Clock replacement, retained hints, burst probes and one-use weak-lane forecasts. |
| **A `tests/models/qwen4_exp/test_ple_directory.cpp`**, M `tests/models/qwen4_exp/test_vision_window.cpp`, M `tests/models/qwen4_exp/tests.cmake`, M `tests/runtime/test_draft_length.cpp` | Protect both ways at production capacity under cold and warm sweeps, vision bounds and acceptance pricing. |
| M `tests/ops/test_speculative_round.cpp` | Poison unused law ranks and check both tokenwise and block acceptance against the independent oracle. |
| M `tests/ops/test_candidate_selector.cpp`, M `tests/ops/test_context_kv_materialize.cpp`, M `tests/ops/test_gated_delta_net.cpp`, M `tests/ops/test_gated_delta_net_replay_record_conv.cpp`, **M `tests/ops/test_offloaded_moe_layer.cu`**, M `tests/ops/test_ple.cpp`, M `tests/ops/test_qsa.cpp` | Protect independent selection, packed KV writes, recurrent state, PLE row bytes, attention, resident inverse routing and exact scattered A4 codes. |

# 2026-12-28 · Astra Wave 7 and GB10 rebase notes

## Range and scope

The upstream base is `origin/main` at `cdb0b6a2be4c2d8b653a0e0d56c3074d4749a91c`. Milestone HEAD before appending this tracking entry is `aeeb6d236a7048c574264990fc90e49fa700cef6`. The packaged product revision is `3ecca4dc9a796e1b73ef1ea6fc38b9c407e089ce`.

* Upstream through milestone including the SSD seed and historical wave records, 160 files changed, 9637 insertions(+), 970 deletions(-).
* Wave 6 head `13d4cefd751a7521fa0106e092e1e5e8697e95ac` through milestone, 44 files changed, 1328 insertions(+), 612 deletions(-).
* The integrated `cuda-kernel-toolkit/` is intentionally excluded from file enumeration. It has no changes in this range. A, M and D indicate additions, modifications and deletions relative to upstream. **Bold paths** changed in Wave 7. The preceding Wave 6 entry remains intact.

The [release record](../waves/WAVE_7_FINAL_SUMMARY.md) separates offline observations from open live gates. The [design](../waves/WAVE_7_ARCHITECTURE.md) covers direct read ownership, known prompt lookahead, draft pricing, immutable proposal order, GDN control preparation and post-MoE reductions.

## Why retain architecture-specific choices

GB10 uses 48 SMs and a unified 128 GiB LPDDR5X pool. Keep its wave sizing, zero-staging mapped paths and fully device-resident MoE over upstream 170-SM constants and host offloading. Grace has 20 big.LITTLE ARMv9.2 cores. Measure CPU thread counts and affinity independently. Its Tensor Core FP32 accumulation throughput has 1:1 parity with FP16 accumulation for the relevant path. Prefer FP32 accumulation and preserve `__vsub4` emulation and FMA contraction safeguards. Bandwidth-bound decode rewards amortization, with different speculative widths and sliced-K schedules from the discrete card.

The 60 W SM120a target has 24,467 MiB of GDDR7 ECC and a 20.48 GB SSD PLE table. Its 832 MiB host tier, 768 MiB GPU tier and latency pricing address this particular capacity and I/O path. Reuse exact tags, bounded read ownership and mathematical boundaries on GB10 or gfx1151. Prefer resident tables where UMA permits. Re-measure native launch shapes, page policy and synchronization costs. The offline checks do not qualify a speed or quality claim on any GPU.

## Build, converter and tools

Keep separate SM121a and SM120a targets and the original GB10 build path. Accept upstream toolchain fixes while preserving the explicit native-only package gate. Keep the converter recipes, artifact encoding and existing benchmark tools. Synthetic reader comparisons belong to the SSD fixture.

| Action and path | Mechanism |
|---|---|
| A `.containerignore`, **A `Containerfile`**, A `build_fedora.sh` | Pin the offline CUDA bases, restrict build inputs, label the package and install both tools. |
| M `CMakeLists.txt`, M `cmake/GenerateBuildId.cmake`, M `cmake/InfernixTargets.cmake`, A `cmake/SplitCudaLink.sh`, M `src/ops/CMakeLists.txt` | Stamp build identity and bound device linking by module with the VQ2 codebook linked to its consumers. |

## In-tree interfaces, core, artifact and runtime

Keep the GPU and host ledgers distinct on RTX. Preserve mapped UMA defaults on GB10. Merge upstream validation, scheduling and accounting fixes with the appropriate platform-specific policy.

| Action and path | Mechanism |
|---|---|
| M `include/infernix/ops/candidate_selector.h`, **M `include/infernix/ops/speculative_round.h`** | Expose independent confidence, a replay-time device permutation, compact verification and the wider sparse law pitch. |
| M `include/infernix/ops/linear.h`, M `include/infernix/ops/linear_swiglu.h` | Define eligibility, operand shapes and caller-owned scratch for the two epilogue consumers. |
| M `include/infernix/ops/embedding.h`, **M `include/infernix/ops/offloaded_sparse_moe.h`**, M `include/infernix/ops/ple.h`, M `include/infernix/ops/rmsnorm_rope.h` | Specify expanded and masked embeddings, cached rotations, row transfers, resident routing plans and simultaneous tap mean and inverse RMS. |
| M `include/infernix/ops/context_kv_materialize.h`, **M `include/infernix/ops/gated_delta_net.h`**, M `include/infernix/ops/qsa.h` | Keep recording, projected gate inputs, partial convolution tiles and compact column contracts consistent. |
| M `src/artifact/file_io.cpp`, M `src/artifact/materializer.cpp`, A `src/core/direct_upload.h`, M `src/core/read_only_file.h`, M `src/core/read_only_file_posix.cpp` | Use bounded direct upload and aligned I/O, handle final blocks, reuse asynchronous contexts and retain complete batches in input order. |
| M `src/core/device.cu`, A `src/core/pinned_gate.cuh` | Share the stream-ordered publication gate across upload and PLE consumers. |
| M `src/core/host_memory.cpp`, M `src/core/host_memory.h` | Allow small-page lazy backing for the CPU-only sparse Clock while retaining dense mapped memory elsewhere. |
| **A `src/core/ssd_weights.h`** | Parse bounded worker counts and cache capacities, retaining an explicit SSD mode and optional first-use census. |
| M `src/runtime/engine/model_instance.cpp`, **M `src/runtime/engine/qwen4_exp_instance.cpp`** | Resolve scoring residency, charge exact tags, optional census, the independent anchor ring and lookahead scratch, report worker capacity and retain device experts. |
| M `src/runtime/speculative/gamma_downshift.h` | Include controller configuration in equality under Clang. |

## Models, experts and PLE

Prefer GB10 resident MoE and mapped memory when resolving offload conflicts. Accept upstream model mathematics, configuration and template fixes with adaptations. Preserve verified-prefix identity, abort cleanup and the request-invariant route.

| Action and path | Mechanism |
|---|---|
| M `src/models/inkling2/execution/dspark.cpp` | Defer device-specific sliding split queries until drafter planning. |
| M `src/models/qwen3_5/frontend/chat_template.cpp`, M `src/models/qwen3_5/frontend/chat_template.h` | Probe disabled-thinking spelling without changing protocol semantics. |
| M `src/models/qwen3_5/execution/vision_weight_stream.cpp`, M `src/models/qwen3_5/execution/vision_weight_stream.h`, A `src/models/qwen3_5/load/vision_file.h`, M `src/models/qwen3_5/load/vision_overlay.cpp`, M `src/models/qwen3_5/load/vision_overlay.h` | Carry optional file-backed vision objects through binding and streaming. |
| M `src/models/qwen4_exp/load.cpp`, M `src/models/qwen4_exp/model.h` | Own the detached vision data, enforce residency and release uploaded expert scales. |
| M `src/models/qwen4_exp/execution/dflash2.cpp`, M `src/models/qwen4_exp/execution/dflash2.h` | Bind independent confidence, combine mask selection with row gather and keep one FP32 rotation table per proposal. |
| **M `src/models/qwen4_exp/execution/forward.cpp`**, M `src/models/qwen4_exp/execution/forward.h` | Fuse GDN controls and convolution into preparation and co-produce a tap and inverse RMS at eligible BF16 boundaries. Keep ordered reduction diagnostic. |
| **M `src/models/qwen4_exp/program/dflash2_program.cpp`**, M `src/models/qwen4_exp/program/graph_set.cpp`, **A `src/models/qwen4_exp/program/pair_width.h`** | Reset repeat eligibility on every rejection, allow one fully earned paired repeat, retain the pitch and carry a replay-time order word. |
| **M `src/models/qwen4_exp/program/ngram_volume.cpp`**, **M `src/models/qwen4_exp/program/ngram_volume.h`** | Coalesce physical pages, share a bounded positional read pool between anchors and demand, and switch on observed AIO pressure. |
| A `src/models/qwen4_exp/program/ple_access.h`, **A `src/models/qwen4_exp/program/ple_directory.h`**, **A `src/models/qwen4_exp/program/ple_lookahead.h`**, A `src/models/qwen4_exp/program/ple_reader.h` | Distinguish covered rows from committed hits and warm exact next-call hash IDs on the current reader after releasing the GPU gate. |
| M `src/models/qwen4_exp/program/program.h`, **M `src/models/qwen4_exp/program/program_impl.h`** | Stage round metadata, own the scratch and readers, issue committed anchors, budget prompt lookahead and account for demand, hint and worker reads. |
| M `src/models/qwen4_exp/program/vision_program.cpp`, **M `src/models/qwen4_exp/program/vision_window.h`** | Bound the streamed upload window by measured free memory, the 23,550 MiB ceiling and allocation granularity. |

## Ops and quantization

Keep the GB10 sliced-K and launch bounds. Restrict shorter live ranges to SM120 and measure linked code after rebasing. Preserve FP32 accumulation, semantic BF16 casts and both residual terms. Accept upstream numerical fixes and repeat the independent oracles.

| Action and path | Mechanism |
|---|---|
| A `src/ops/common/sm120_spills.cuh`, M `src/ops/linear_swiglu/q8/q8_linear_swiglu_stream_pair.cu`, M `src/ops/qsa/qsa.cu`, M `src/ops/resident_moe/resident_moe.cu` | Gate the nine-chunk Q8 lead, interleaved Q4 dots and three QSA panels on SM120 without relaxing CTA floors. |
| A `src/ops/common/rmsnorm_row.cuh`, A `src/ops/common/silu_mul_pair.cuh`, M `src/ops/kernel/rmsnorm.cuh`, M `src/ops/kernel/silu_and_mul.cuh` | Share the standalone RMS warp reduction and BF16 SwiGLU product with the packers. |
| M `src/ops/linear/nvfp4/nvfp4_a4.cu`, M `src/ops/linear/nvfp4/nvfp4_a4_quantize.cuh`, M `src/ops/linear/nvfp4/nvfp4_a4_tma_launch.h`, M `src/ops/linear/nvfp4/nvfp4_dispatch.cpp`, M `src/ops/linear/nvfp4/nvfp4_dispatch.h`, M `src/ops/linear/nvfp4/nvfp4_launch.cuh` | Stage BF16 GDN heads, keep shared products in warp registers and feed both terms to size-matched TMA panels down to 52 columns. |
| **M `src/ops/kernel/speculative_round.cuh`**, **M `src/ops/launcher/speculative_round.cu`**, **M `src/ops/launcher/speculative_round.h`**, **M `src/ops/wrapper/speculative_round.cpp`** | Address immutable selector planes in both device consumers. Preserve RNG, commit and tree chains. Constrain sparse register use on SM120a only. |
| M `src/ops/candidate_selector/bf16/candidate_selector_path.cu`, M `src/ops/wrapper/candidate_selector.cpp` | Generate confidence independently of the sampled draw. |
| M `src/ops/kernel/embed_gather.cuh`, M `src/ops/launcher/embed_gather.cu`, M `src/ops/launcher/embed_gather.h`, M `src/ops/ple/ple.cu`, M `src/ops/wrapper/embedding.cpp` | Expand embeddings, prepare masked draft rows and rotations, and gather PLE with vectorized stores. |
| M `src/ops/context_kv_materialize/context_kv_materialize.cpp`, M `src/ops/context_kv_materialize/materialize.cu`, M `src/ops/qsa/qsa_prepare.cu`, M `src/ops/qsa/qsa_select.cu` | Prepare grouped attention inputs and materialize only valid packed columns. |
| **M `src/ops/linear_attention/gated_delta_net/chunked/launch.h`**, **M `src/ops/linear_attention/gated_delta_net/chunked/prepare.cu`**, **M `src/ops/linear_attention/gated_delta_net/gated_delta_net.cpp`**, M `src/ops/linear_attention/gated_delta_net/launch.h`, M `src/ops/linear_attention/gated_delta_net/recurrent.cu`, M `src/ops/linear_attention/gated_delta_net/recurrent.cuh`, M `src/ops/linear_attention/gated_delta_net/replay.cpp` | Combine raw projected gates and convolution in live lanes, mask the final tile, and publish the three saved raw columns after preparation. |
| M `src/ops/rmsnorm_rope/kernel.cuh`, M `src/ops/rmsnorm_rope/launch.cu`, M `src/ops/rmsnorm_rope/launch.h`, M `src/ops/rmsnorm_rope/rmsnorm_rope.cpp` | Reuse proposal-local FP32 rotations in the D128 Q/K norm while retaining the original head reduction and BF16 cast. |
| **M `src/ops/offloaded_sparse_moe/cuda/moe_layer.cu`**, M `src/ops/offloaded_sparse_moe/cuda/wide_expert.cu`, M `src/ops/offloaded_sparse_moe/cuda/wide_expert.h` | Keep compact planning and inverse scatter packing, then produce suffix means and all-column inverse RMS from represented injected streams. |

## Serving and product references

Preserve advertised protocol behavior and the same public Engine for generation and scoring. Keep SSD settings specific to the RTX profile. Archive wave records unchanged when updating live guidance.

| Action and path | Mechanism |
|---|---|
| M `src/serve/openai_chat_http.cpp`, M `src/serve/openai_responses_http.cpp`, M `src/serve/serve_options.cpp` | Keep stream correlation, SSD response policy and help for both cache budgets. |
| **M `docs/cli.md`**, **M `docs/maintainer/dflash.md`**, M `docs/perplexity.md`, **M `docs/qwen3_8-flash-next.md`**, **M `docs/serving.md`** | Explain residency, controller behavior, scoring and request counter attribution. |
| **A `ARCHITECTURE.md`**, **A `FINAL_SUMMARY.md`**, **M `README.md`**, **A `VERIFY_RTX.md`** | Publish the current package identity, controlled comparisons, quality gates and architecture. |
| A `docs/gb10/20261227-changelog.md`, A `docs/gb10/20261228-changelog.md`, A `docs/waves/WAVE_1_ARCHITECTURE.md`, A `docs/waves/WAVE_1_FINAL_SUMMARY.md`, A `docs/waves/WAVE_2_ARCHITECTURE.md`, A `docs/waves/WAVE_2_FINAL_SUMMARY.md`, A `docs/waves/WAVE_3_ARCHITECTURE.md`, A `docs/waves/WAVE_3_FINAL_SUMMARY.md`, A `docs/waves/WAVE_4_ARCHITECTURE.md`, A `docs/waves/WAVE_4_FINAL_SUMMARY.md`, A `docs/waves/WAVE_5_ARCHITECTURE.md`, A `docs/waves/WAVE_5_FINAL_SUMMARY.md`, A `docs/waves/WAVE_6_ARCHITECTURE.md`, A `docs/waves/WAVE_6_FINAL_SUMMARY.md`, **A `docs/waves/WAVE_7_ARCHITECTURE.md`**, **A `docs/waves/WAVE_7_FINAL_SUMMARY.md`** | Retain the immutable historical records and dated branch accounting. |

## Tests and benchmarks

Keep real host tests separate from CUDA qualification and require a matched workload before accepting a speed claim. Preserve upstream oracle improvements and reapply packed-tail and recovery coverage. No inference benchmark source changed.

| Action and path | Mechanism |
|---|---|
| **M `tests/README.md`**, **A `tests/offline/CMakeLists.txt`**, A `tests/offline/configure.sh`, A `tests/offline/container.sh`, A `tests/offline/cubins.sh`, **A `tests/offline/images.sh`**, A `tests/offline/profile.sh`, A `tests/offline/workspace.sh`, **A `tests/run_offline.sh`** | Pin test images, check both installed products and reject skipped offline tests. |
| A `tests/offline/test_gdn_pair.cpp`, A `tests/offline/test_profile.cpp`, **A `tests/offline/test_tap_norm.cpp`** | Verify the active profile and route boundaries, compile the represented-input FP64 and exact-composition oracles. |
| **A `tests/offline/test_packed_device.cpp`**, A `tests/offline/test_stock_aio.cpp`, A `tests/offline/test_vision_file.cpp`, A `tests/offline/test_workspace.cpp` | Check native direct I/O, file-backed vision, packed graph replay with immutable proposals and changing row order, masked rotations and arena capacity. |
| **A `tests/models/qwen4_exp/test_ngram_volume_ssd_cache.cpp`**, **A `tests/models/qwen4_exp/test_pair_width.cpp`** | Check 8/16 concurrent calls, anchor overlap, failed reads, lookahead bytes, issue thresholds and rejection resets. |
| A `tests/models/qwen4_exp/test_ple_directory.cpp`, **M `tests/models/qwen4_exp/test_vision_window.cpp`**, M `tests/models/qwen4_exp/tests.cmake`, M `tests/runtime/test_draft_length.cpp` | Protect both ways at production capacity under cold and warm sweeps, vision bounds and acceptance pricing. |
| **M `tests/ops/test_speculative_round.cpp`** | Poison unused law ranks and check reversed tokenwise and block acceptance against the independent oracle. |
| M `tests/ops/test_candidate_selector.cpp`, M `tests/ops/test_context_kv_materialize.cpp`, **M `tests/ops/test_gated_delta_net.cpp`**, M `tests/ops/test_gated_delta_net_replay_record_conv.cpp`, M `tests/ops/test_offloaded_moe_layer.cu`, M `tests/ops/test_ple.cpp`, M `tests/ops/test_qsa.cpp` | Protect independent selection, packed KV writes, projected GDN gates and partial tiles, recurrent state, PLE row bytes, attention, resident inverse routing and exact scattered A4 codes. |

# 2026-12-28 · Astra Wave 8 and GB10 rebase notes

## Range and scope

The upstream base is `origin/main` at `cdb0b6a2be4c2d8b653a0e0d56c3074d4749a91c`. Milestone HEAD before appending this tracking entry is `703d3c90f56f1142d3512b64e05f4f5c1bd8579d`. The packaged product revision is `5842c80fa95ab184c9e2cfaac2f9e64ec359ceb0`.

* Upstream through milestone including the SSD seed and historical wave records, 166 files changed, 11153 insertions(+), 1000 deletions(-).
* Wave 7 head `b4c69233b1f3399678b60b1050c6cff75eb7d96c` through milestone, 38 files changed, 1686 insertions(+), 304 deletions(-).
* The integrated `cuda-kernel-toolkit/` is intentionally excluded from file enumeration. It has no changes in this range. A, M and D indicate additions, modifications and deletions relative to upstream. **Bold paths** changed in Wave 8. The preceding Wave 7 entry remains intact.

The [release record](../waves/WAVE_8_FINAL_SUMMARY.md) separates offline observations from open live gates. The [design](../waves/WAVE_8_ARCHITECTURE.md) covers file-system metadata, early and predicted reads, rank-aware pricing, prepared attention queries, joint GDN controls and shared-score routing. Only the optional SSD profile selects these changes. The stock GB10 path retains its own launch and memory policy.

## Why retain architecture-specific choices

GB10 uses 48 SMs and a unified 128 GiB LPDDR5X pool. Keep its wave sizing, zero-staging mapped paths and fully device-resident MoE over upstream 170-SM constants and host offloading. Grace has 20 big.LITTLE ARMv9.2 cores. Measure CPU thread counts and affinity independently. Its Tensor Core FP32 accumulation throughput has 1:1 parity with FP16 accumulation for the relevant path. Prefer FP32 accumulation and preserve `__vsub4` emulation and FMA contraction safeguards. Bandwidth-bound decode rewards amortization, with different speculative widths and sliced-K schedules from the discrete card.

The 60 W SM120a target has 24,467 MiB of GDDR7 ECC and a 20.48 GB SSD PLE table. Its 832 MiB host tier, 768 MiB GPU tier and demand pricing address this particular capacity and I/O path. Reuse exact tags, bounded read ownership and mathematical boundaries on GB10 or gfx1151. Prefer resident tables where UMA permits. Re-measure native launch shapes, page policy and synchronization costs. The offline checks do not qualify a speed or quality claim on any GPU.

## Build, converter and tools

Keep separate SM121a and SM120a targets and the original GB10 build path. Accept upstream toolchain fixes while preserving the explicit native-only package gate. Keep the converter recipes, artifact encoding and existing benchmark tools. Synthetic reader comparisons belong to the SSD fixture.

| Action and path | Mechanism |
|---|---|
| A `.containerignore`, **A `Containerfile`**, A `build_fedora.sh` | Pin the offline CUDA bases, restrict build inputs, stamp the Wave 8 package and install both native tools. |
| M `CMakeLists.txt`, M `cmake/GenerateBuildId.cmake`, M `cmake/InfernixTargets.cmake`, A `cmake/SplitCudaLink.sh`, M `src/ops/CMakeLists.txt` | Stamp build identity and bound device linking by module with the VQ2 codebook linked to its consumers. |

## In-tree interfaces, core, artifact and runtime

Keep the GPU and host ledgers distinct on RTX. Preserve mapped UMA defaults on GB10. Merge upstream validation, scheduling and accounting fixes with the appropriate platform-specific policy.

| Action and path | Mechanism |
|---|---|
| **M `include/infernix/ops/gdn_input_proj.h`** | Specify the joint RHT16 and BF16 control projection with caller-owned operands and scratch. |
| M `include/infernix/ops/candidate_selector.h`, M `include/infernix/ops/speculative_round.h` | Expose independent confidence, a replay-time device permutation, compact verification and the wider sparse law pitch. |
| M `include/infernix/ops/linear.h`, M `include/infernix/ops/linear_swiglu.h` | Define eligibility, operand shapes and caller-owned scratch for the two epilogue consumers. |
| M `include/infernix/ops/embedding.h`, **M `include/infernix/ops/offloaded_sparse_moe.h`**, M `include/infernix/ops/ple.h`, M `include/infernix/ops/rmsnorm_rope.h` | Specify expanded and masked embeddings, cached rotations, row transfers, shared-score resident routing plans and simultaneous tap mean and inverse RMS. |
| M `include/infernix/ops/context_kv_materialize.h`, M `include/infernix/ops/gated_delta_net.h`, **M `include/infernix/ops/qsa.h`** | Keep recording, projected gate inputs, partial convolution tiles and the FP16 split-query view consistent. |
| M `src/artifact/file_io.cpp`, M `src/artifact/materializer.cpp`, A `src/core/direct_upload.h`, M `src/core/read_only_file.h`, M `src/core/read_only_file_posix.cpp` | Use bounded direct upload and aligned I/O, handle final blocks, reuse asynchronous contexts and retain complete batches in input order. |
| M `src/core/device.cu`, A `src/core/pinned_gate.cuh` | Share the stream-ordered publication gate across upload and PLE consumers. |
| M `src/core/host_memory.cpp`, M `src/core/host_memory.h` | Allow small-page lazy backing for the CPU-only sparse Clock while retaining dense mapped memory elsewhere. |
| A `src/core/ssd_weights.h` | Parse bounded worker counts and cache capacities, retaining an explicit SSD mode and optional first-use census. |
| M `src/runtime/engine/model_instance.cpp`, **M `src/runtime/engine/qwen4_exp_instance.cpp`** | Resolve scoring residency, charge exact tags, optional census, independent anchor and first-draft rings and prompt scratch, report worker capacity and retain device experts. |
| M `src/runtime/speculative/gamma_downshift.h` | Include controller configuration in equality under Clang. |

## Models, experts and PLE

Prefer GB10 resident MoE and mapped memory when resolving offload conflicts. Accept upstream model mathematics, configuration and template fixes with adaptations. Preserve verified-prefix identity, abort cleanup and the request-invariant route.

| Action and path | Mechanism |
|---|---|
| M `src/models/inkling2/execution/dspark.cpp` | Defer device-specific sliding split queries until drafter planning. |
| M `src/models/qwen3_5/frontend/chat_template.cpp`, M `src/models/qwen3_5/frontend/chat_template.h` | Probe disabled-thinking spelling without changing protocol semantics. |
| M `src/models/qwen3_5/execution/vision_weight_stream.cpp`, M `src/models/qwen3_5/execution/vision_weight_stream.h`, A `src/models/qwen3_5/load/vision_file.h`, M `src/models/qwen3_5/load/vision_overlay.cpp`, M `src/models/qwen3_5/load/vision_overlay.h` | Carry optional file-backed vision objects through binding and streaming. |
| M `src/models/qwen4_exp/load.cpp`, M `src/models/qwen4_exp/model.h` | Own the detached vision data, enforce residency and release uploaded expert scales. |
| M `src/models/qwen4_exp/execution/dflash2.cpp`, M `src/models/qwen4_exp/execution/dflash2.h` | Bind independent confidence, combine mask selection with row gather and keep one FP32 rotation table per proposal. |
| **M `src/models/qwen4_exp/execution/forward.cpp`**, M `src/models/qwen4_exp/execution/forward.h` | Select joint GDN RHT16 controls, once-per-head queries and shared-score plans. Fuse prefill controls and convolution and co-produce a tap and inverse RMS at eligible BF16 boundaries. Keep ordered reduction diagnostic. |
| **M `src/models/qwen4_exp/program/dflash2_program.cpp`**, M `src/models/qwen4_exp/program/graph_set.cpp`, **A `src/models/qwen4_exp/program/pair_width.h`** | Keep immutable pairs and one-use repeats. Price solo work by logical misses and reached ranks. Start a known draft early and predict at most one future lead. |
| **M `src/models/qwen4_exp/program/ngram_volume.cpp`**, **M `src/models/qwen4_exp/program/ngram_volume.h`** | Warm btrfs metadata at open, merge anchor, lead and remaining demand, split medium AIO bursts and share the positional pool under pressure. |
| A `src/models/qwen4_exp/program/ple_access.h`, A `src/models/qwen4_exp/program/ple_directory.h`, **A `src/models/qwen4_exp/program/ple_lookahead.h`**, A `src/models/qwen4_exp/program/ple_reader.h` | Compute the EOS-aware first-draft hash, limit bad predictions and warm known prompt rows after releasing the gate. |
| M `src/models/qwen4_exp/program/program.h`, **M `src/models/qwen4_exp/program/program_impl.h`** | Own and drain the readers, predict from licensed history, account for demand and hints, and report reached and rejected ranks in the optional census. |
| M `src/models/qwen4_exp/program/vision_program.cpp`, M `src/models/qwen4_exp/program/vision_window.h` | Bound the streamed upload window by measured free memory, the 23,550 MiB ceiling and allocation granularity. |

## Ops and quantization

Keep the GB10 sliced-K and launch bounds. Restrict shorter live ranges to SM120 and measure linked code after rebasing. Preserve FP32 accumulation, semantic BF16 casts and both residual terms. Accept upstream numerical fixes and repeat the independent oracles.

| Action and path | Mechanism |
|---|---|
| **M `src/ops/gdn_input_proj/nvfp4/nvfp4_gdn_input_plan.h`**, **M `src/ops/wrapper/gdn_input_proj.cpp`** | Validate the 35B joint control projection and scope the BF16 rotated operand to the projection. |
| **M `src/ops/qsa/qsa.cu`**, **M `src/ops/qsa/qsa_prepare.cu`** | Round Q to BF16, form the H256 FP16 query once, then stage it into split attention. Reuse shared storage after the QK barrier. |
| A `src/ops/common/sm120_spills.cuh`, M `src/ops/linear_swiglu/q8/q8_linear_swiglu_stream_pair.cu`, M `src/ops/resident_moe/resident_moe.cu` | Gate the nine-chunk Q8 lead, interleaved Q4 dots and constrained schedules on SM120 without relaxing CTA floors. |
| **A `src/ops/common/rmsnorm_row.cuh`**, A `src/ops/common/silu_mul_pair.cuh`, M `src/ops/kernel/rmsnorm.cuh`, M `src/ops/kernel/silu_and_mul.cuh` | Share the RMS reduction, permute pair stores only for the new packer and retain the BF16 SwiGLU product. |
| **M `src/ops/linear/nvfp4/nvfp4_a4.cu`**, **M `src/ops/linear/nvfp4/nvfp4_a4_quantize.cuh`**, M `src/ops/linear/nvfp4/nvfp4_a4_tma_launch.h`, M `src/ops/linear/nvfp4/nvfp4_dispatch.cpp`, M `src/ops/linear/nvfp4/nvfp4_dispatch.h`, M `src/ops/linear/nvfp4/nvfp4_launch.cuh`, **M `src/ops/linear/nvfp4/shapes/n12288_k2048.cu`** | Issue BF16 controls alongside RHT16 at T=2–16. Stage gated heads directly in K16 lane order and preserve the two-term TMA panel route from 52 columns. |
| M `src/ops/kernel/speculative_round.cuh`, M `src/ops/launcher/speculative_round.cu`, M `src/ops/launcher/speculative_round.h`, M `src/ops/wrapper/speculative_round.cpp` | Address immutable selector planes in both device consumers. Preserve RNG, commit and tree chains. Constrain sparse register use on SM120a only. |
| M `src/ops/candidate_selector/bf16/candidate_selector_path.cu`, M `src/ops/wrapper/candidate_selector.cpp` | Generate confidence independently of the sampled draw. |
| M `src/ops/kernel/embed_gather.cuh`, M `src/ops/launcher/embed_gather.cu`, M `src/ops/launcher/embed_gather.h`, M `src/ops/ple/ple.cu`, M `src/ops/wrapper/embedding.cpp` | Expand embeddings, prepare masked draft rows and rotations, and gather PLE with vectorized stores. |
| M `src/ops/context_kv_materialize/context_kv_materialize.cpp`, M `src/ops/context_kv_materialize/materialize.cu`, M `src/ops/qsa/qsa_select.cu` | Prepare grouped attention inputs and materialize only valid packed columns. |
| M `src/ops/linear_attention/gated_delta_net/chunked/launch.h`, M `src/ops/linear_attention/gated_delta_net/chunked/prepare.cu`, M `src/ops/linear_attention/gated_delta_net/gated_delta_net.cpp`, M `src/ops/linear_attention/gated_delta_net/launch.h`, M `src/ops/linear_attention/gated_delta_net/recurrent.cu`, M `src/ops/linear_attention/gated_delta_net/recurrent.cuh`, M `src/ops/linear_attention/gated_delta_net/replay.cpp` | Combine raw projected gates and convolution in live lanes, mask the final tile, and publish the three saved raw columns after preparation. |
| M `src/ops/rmsnorm_rope/kernel.cuh`, M `src/ops/rmsnorm_rope/launch.cu`, M `src/ops/rmsnorm_rope/launch.h`, M `src/ops/rmsnorm_rope/rmsnorm_rope.cpp` | Reuse proposal-local FP32 rotations in the D128 Q/K norm while retaining the original head reduction and BF16 cast. |
| **M `src/ops/offloaded_sparse_moe/cuda/moe_layer.cu`**, M `src/ops/offloaded_sparse_moe/cuda/wide_expert.cu`, M `src/ops/offloaded_sparse_moe/cuda/wide_expert.h` | Compute the shared score inside the top-eight warp with the original FP32 dot. Keep compact plans, inverse scatter packing, suffix means and inverse RMS. |

## Serving and product references

Preserve advertised protocol behavior and the same public Engine for generation and scoring. Keep SSD settings specific to the RTX profile. Archive wave records unchanged when updating live guidance.

| Action and path | Mechanism |
|---|---|
| M `src/serve/openai_chat_http.cpp`, M `src/serve/openai_responses_http.cpp`, M `src/serve/serve_options.cpp` | Keep stream correlation, SSD response policy and help for both cache budgets. |
| M `docs/cli.md`, **M `docs/maintainer/dflash.md`**, M `docs/perplexity.md`, **M `docs/qwen3_8-flash-next.md`**, **M `docs/serving.md`** | Explain residency, controller behavior, scoring and request counter attribution. |
| **A `ARCHITECTURE.md`**, **A `FINAL_SUMMARY.md`**, **M `README.md`**, **A `VERIFY_RTX.md`** | Publish the current package identity, controlled comparisons, quality gates and architecture. |
| A `docs/gb10/20261227-changelog.md`, A `docs/gb10/20261228-changelog.md`, A `docs/waves/WAVE_1_ARCHITECTURE.md`, A `docs/waves/WAVE_1_FINAL_SUMMARY.md`, A `docs/waves/WAVE_2_ARCHITECTURE.md`, A `docs/waves/WAVE_2_FINAL_SUMMARY.md`, A `docs/waves/WAVE_3_ARCHITECTURE.md`, A `docs/waves/WAVE_3_FINAL_SUMMARY.md`, A `docs/waves/WAVE_4_ARCHITECTURE.md`, A `docs/waves/WAVE_4_FINAL_SUMMARY.md`, A `docs/waves/WAVE_5_ARCHITECTURE.md`, A `docs/waves/WAVE_5_FINAL_SUMMARY.md`, A `docs/waves/WAVE_6_ARCHITECTURE.md`, A `docs/waves/WAVE_6_FINAL_SUMMARY.md`, A `docs/waves/WAVE_7_ARCHITECTURE.md`, A `docs/waves/WAVE_7_FINAL_SUMMARY.md`, **A `docs/waves/WAVE_8_ARCHITECTURE.md`**, **A `docs/waves/WAVE_8_FINAL_SUMMARY.md`** | Retain the immutable historical records and dated branch accounting. |

## Tests and benchmarks

Keep real host tests separate from CUDA qualification and require a matched workload before accepting a speed claim. Preserve upstream oracle improvements and reapply packed-tail and recovery coverage. No inference benchmark source changed.

| Action and path | Mechanism |
|---|---|
| **M `tests/README.md`**, A `tests/offline/CMakeLists.txt`, A `tests/offline/configure.sh`, A `tests/offline/container.sh`, A `tests/offline/cubins.sh`, **A `tests/offline/images.sh`**, A `tests/offline/profile.sh`, A `tests/offline/workspace.sh`, **A `tests/run_offline.sh`** | Use the available pinned LLVM 24 fixture, check both installed Wave 8 products and reject skipped tests. |
| **A `tests/offline/test_gdn_pair.cpp`**, A `tests/offline/test_profile.cpp`, A `tests/offline/test_tap_norm.cpp` | Check the active profile and compile the independent control and rotated-parent oracle, two-term pack and tap tests. |
| A `tests/offline/test_packed_device.cpp`, A `tests/offline/test_stock_aio.cpp`, A `tests/offline/test_vision_file.cpp`, A `tests/offline/test_workspace.cpp` | Check native direct I/O, file-backed vision, packed graph replay with immutable proposals and changing row order, masked rotations and arena capacity. |
| **A `tests/models/qwen4_exp/test_ngram_volume_ssd_cache.cpp`**, **A `tests/models/qwen4_exp/test_pair_width.cpp`** | Check eight metadata walks, exact merged bytes, busy and failed predictions, split thresholds, conditional calibration and per-rank diagnostics. |
| A `tests/models/qwen4_exp/test_ple_directory.cpp`, M `tests/models/qwen4_exp/test_vision_window.cpp`, M `tests/models/qwen4_exp/tests.cmake`, M `tests/runtime/test_draft_length.cpp` | Protect both ways at production capacity under cold and warm sweeps, vision bounds and acceptance pricing. |
| **M `tests/ops/test_offloaded_moe_layer.cu`**, **M `tests/ops/test_qsa.cpp`** | Check shared gate dots and dispatch replay, BF16-rounded H256 in place, represented attention and packed tails. |
| M `tests/ops/test_speculative_round.cpp` | Poison unused law ranks and check reversed tokenwise and block acceptance against the independent oracle. |
| M `tests/ops/test_candidate_selector.cpp`, M `tests/ops/test_context_kv_materialize.cpp`, M `tests/ops/test_gated_delta_net.cpp`, M `tests/ops/test_gated_delta_net_replay_record_conv.cpp`, M `tests/ops/test_ple.cpp` | Protect independent selection, packed KV writes, projected GDN gates and partial tiles, recurrent state, PLE row bytes, attention, resident inverse routing and exact scattered A4 codes. |

# 2026-12-28 · Astra Wave 9 and GB10 rebase notes

## Range and scope

The upstream base is `origin/main` at `cdb0b6a2be4c2d8b653a0e0d56c3074d4749a91c`. Milestone HEAD before appending this tracking entry is `05a56f95932c0128cdc1020c78b189c72dbb6929`. The packaged product revision is `f44e6ba750f0a522712c5a33a91e6d252192622d`.

* Upstream through milestone including the SSD seed and historical wave records, 174 files changed, 12387 insertions(+), 1018 deletions(-).
* Wave 8 head `aed039fb3f77af64592e5e6a90e1d18820bdecc3` through milestone, 28 files changed, 1421 insertions(+), 313 deletions(-).
* The integrated `cuda-kernel-toolkit/` is intentionally excluded from file enumeration. It has no changes in this range. A, M and D indicate additions, modifications and deletions relative to upstream. **Bold paths** changed in Wave 9. The preceding Wave 8 entry remains intact.

The [release record](../waves/WAVE_9_FINAL_SUMMARY.md) separates offline observations from open live gates. The [design](../waves/WAVE_9_ARCHITECTURE.md) covers the captured GDN dependency violation, coherent activation reads, opt-in controls, deferred Clock insertion, hybrid issue and the paired KV, PLE and GDN audit. Only the optional SSD profile selects these changes. The stock GB10 path retains its own launch and memory policy.

## Why retain architecture-specific choices

GB10 uses 48 SMs and a unified 128 GiB LPDDR5X pool. Keep its wave sizing, zero-staging mapped paths and fully device-resident MoE over upstream 170-SM constants and host offloading. Grace has 20 big.LITTLE ARMv9.2 cores. Measure CPU thread counts and affinity independently. Its Tensor Core FP32 accumulation throughput has 1:1 parity with FP16 accumulation for the relevant path. Prefer FP32 accumulation and preserve `__vsub4` emulation and FMA contraction safeguards. Bandwidth-bound decode rewards amortization, with different speculative widths and sliced-K schedules from the discrete card.

The 60 W SM120a target has 24,467 MiB of GDDR7 ECC and a 20.48 GB SSD PLE table. Its 832 MiB host tier, 768 MiB GPU tier and demand pricing address this particular capacity and I/O path. Reuse exact tags, bounded read ownership and mathematical boundaries on GB10 or gfx1151. Prefer resident tables where UMA permits. Re-measure native launch shapes, page policy and synchronization costs. The offline checks do not qualify a speed or quality claim on any GPU.

## Build, converter and tools

Keep separate SM121a and SM120a targets and the original GB10 build path. Accept upstream toolchain fixes while preserving the explicit native-only package gate. Keep the converter recipes, artifact encoding and existing benchmark tools. Synthetic reader comparisons belong to the SSD fixture.

| Action and path | Mechanism |
|---|---|
| A `.containerignore`, **A `Containerfile`**, A `build_fedora.sh` | Pin the offline CUDA bases, restrict build inputs, stamp the Wave 9 package and install both native tools. |
| M `CMakeLists.txt`, M `cmake/GenerateBuildId.cmake`, M `cmake/InfernixTargets.cmake`, A `cmake/SplitCudaLink.sh`, M `src/ops/CMakeLists.txt` | Stamp build identity and bound device linking by module with the VQ2 codebook linked to its consumers. |

## In-tree interfaces, core, artifact and runtime

Keep the GPU and host ledgers distinct on RTX. Preserve mapped UMA defaults on GB10. Merge upstream validation, scheduling and accounting fixes with the appropriate platform-specific policy.

| Action and path | Mechanism |
|---|---|
| M `include/infernix/ops/gdn_input_proj.h` | Specify the joint RHT16 and BF16 control projection with caller-owned operands and scratch. |
| M `include/infernix/ops/candidate_selector.h`, M `include/infernix/ops/speculative_round.h` | Expose independent confidence, a replay-time device permutation, compact verification and the wider sparse law pitch. |
| M `include/infernix/ops/linear.h`, M `include/infernix/ops/linear_swiglu.h` | Define eligibility, operand shapes and caller-owned scratch for the two epilogue consumers. |
| M `include/infernix/ops/embedding.h`, M `include/infernix/ops/offloaded_sparse_moe.h`, M `include/infernix/ops/ple.h`, M `include/infernix/ops/rmsnorm_rope.h` | Specify expanded and masked embeddings, cached rotations, row transfers, shared-score resident routing plans and simultaneous tap mean and inverse RMS. |
| M `include/infernix/ops/context_kv_materialize.h`, M `include/infernix/ops/gated_delta_net.h`, M `include/infernix/ops/qsa.h` | Keep recording, projected gate inputs, partial convolution tiles and the FP16 split-query view consistent. |
| M `src/artifact/file_io.cpp`, M `src/artifact/materializer.cpp`, A `src/core/direct_upload.h`, M `src/core/read_only_file.h`, M `src/core/read_only_file_posix.cpp` | Use bounded direct upload and aligned I/O, handle final blocks, reuse asynchronous contexts and retain complete batches in input order. |
| M `src/core/device.cu`, A `src/core/pinned_gate.cuh` | Share the stream-ordered publication gate across upload and PLE consumers. |
| M `src/core/host_memory.cpp`, M `src/core/host_memory.h` | Allow small-page lazy backing for the CPU-only sparse Clock while retaining dense mapped memory elsewhere. |
| A `src/core/ssd_weights.h` | Parse bounded worker counts and cache capacities, retaining an explicit SSD mode and optional first-use census. |
| M `src/runtime/engine/model_instance.cpp`, M `src/runtime/engine/qwen4_exp_instance.cpp` | Resolve scoring residency, charge exact tags, optional census, independent anchor and first-draft rings and prompt scratch, report worker capacity and retain device experts. |
| M `src/runtime/speculative/gamma_downshift.h` | Include controller configuration in equality under Clang. |

## Models, experts and PLE

Prefer GB10 resident MoE and mapped memory when resolving offload conflicts. Accept upstream model mathematics, configuration and template fixes with adaptations. Preserve verified-prefix identity, abort cleanup and the request-invariant route.

| Action and path | Mechanism |
|---|---|
| M `src/models/inkling2/execution/dspark.cpp` | Defer device-specific sliding split queries until drafter planning. |
| M `src/models/qwen3_5/frontend/chat_template.cpp`, M `src/models/qwen3_5/frontend/chat_template.h` | Probe disabled-thinking spelling without changing protocol semantics. |
| M `src/models/qwen3_5/execution/vision_weight_stream.cpp`, M `src/models/qwen3_5/execution/vision_weight_stream.h`, A `src/models/qwen3_5/load/vision_file.h`, M `src/models/qwen3_5/load/vision_overlay.cpp`, M `src/models/qwen3_5/load/vision_overlay.h` | Carry optional file-backed vision objects through binding and streaming. |
| M `src/models/qwen4_exp/load.cpp`, M `src/models/qwen4_exp/model.h` | Own the detached vision data, enforce residency and release uploaded expert scales. |
| M `src/models/qwen4_exp/execution/dflash2.cpp`, M `src/models/qwen4_exp/execution/dflash2.h` | Bind independent confidence, combine mask selection with row gather and keep one FP32 rotation table per proposal. |
| **A `src/models/qwen4_exp/execution/gdn_control.h`** | Require explicit opt-in for each experimental control width class. Pair alone never enables the grid. |
| **M `src/models/qwen4_exp/execution/forward.cpp`**, M `src/models/qwen4_exp/execution/forward.h` | Default to separate projections. Select qualified shapes for experimental RHT16 control, once-per-head queries and shared-score plans. Fuse prefill controls and convolution and co-produce a tap and inverse RMS at eligible BF16 boundaries. Keep ordered reduction diagnostic. |
| **M `src/models/qwen4_exp/program/dflash2_program.cpp`**, M `src/models/qwen4_exp/program/graph_set.cpp`, A `src/models/qwen4_exp/program/pair_width.h` | Keep immutable pairs and one-use repeats. Price solo work by logical misses and reached ranks. Start the first draft early and finish host admission after gate release before predicting a new lead. |
| **M `src/models/qwen4_exp/program/ngram_volume.cpp`**, **M `src/models/qwen4_exp/program/ngram_volume.h`** | Warm btrfs metadata at open, merge anchor, lead and remaining demand, choose single-issuer AIO or pooled pread by distinct block count and completed stalls, and bind deferred Clock insertion to one gather. |
| A `src/models/qwen4_exp/program/ple_access.h`, A `src/models/qwen4_exp/program/ple_directory.h`, A `src/models/qwen4_exp/program/ple_lookahead.h`, A `src/models/qwen4_exp/program/ple_reader.h` | Compute the EOS-aware first-draft hash, limit bad predictions and warm known prompt rows after releasing the gate. |
| M `src/models/qwen4_exp/program/program.h`, **M `src/models/qwen4_exp/program/program_impl.h`** | Own and drain the readers, predict from licensed history, release the gate before optional insertion and charge deferred time to the same lanes. Keep volume totals separate from per-lane demand. |
| M `src/models/qwen4_exp/program/vision_program.cpp`, M `src/models/qwen4_exp/program/vision_window.h` | Bound the streamed upload window by measured free memory, the 23,550 MiB ceiling and allocation granularity. |

## Ops and quantization

Keep the GB10 sliced-K and launch bounds. Restrict shorter live ranges to SM120 and measure linked code after rebasing. Preserve FP32 accumulation, semantic BF16 casts and both residual terms. Accept upstream numerical fixes and repeat the independent oracles.

| Action and path | Mechanism |
|---|---|
| M `src/ops/gdn_input_proj/nvfp4/nvfp4_gdn_input_plan.h`, M `src/ops/wrapper/gdn_input_proj.cpp` | Validate the 35B joint control projection and scope the BF16 rotated operand to the projection. |
| M `src/ops/qsa/qsa.cu`, M `src/ops/qsa/qsa_prepare.cu` | Round Q to BF16, form the H256 FP16 query once, then stage it into split attention. Reuse shared storage after the QK barrier. |
| A `src/ops/common/sm120_spills.cuh`, M `src/ops/linear_swiglu/q8/q8_linear_swiglu_stream_pair.cu`, M `src/ops/resident_moe/resident_moe.cu` | Gate the nine-chunk Q8 lead, interleaved Q4 dots and constrained schedules on SM120 without relaxing CTA floors. |
| A `src/ops/common/rmsnorm_row.cuh`, A `src/ops/common/silu_mul_pair.cuh`, M `src/ops/kernel/rmsnorm.cuh`, M `src/ops/kernel/silu_and_mul.cuh` | Share the RMS reduction, permute pair stores only for the new packer and retain the BF16 SwiGLU product. |
| **M `src/ops/linear/bf16/bf16_skinny.cuh`**, **M `src/ops/linear/nvfp4/shapes/n12288_k2048.cu`** | Use coherent cached activation loads on the opt-in grid to prevent hoisting above the control wait. Retain the immutable weight prefetch and reduction order. |
| M `src/ops/linear/nvfp4/nvfp4_a4.cu`, M `src/ops/linear/nvfp4/nvfp4_a4_quantize.cuh`, M `src/ops/linear/nvfp4/nvfp4_a4_tma_launch.h`, M `src/ops/linear/nvfp4/nvfp4_dispatch.cpp`, M `src/ops/linear/nvfp4/nvfp4_dispatch.h`, M `src/ops/linear/nvfp4/nvfp4_launch.cuh` | Keep the joint projection launch and checks behind the model opt-ins. Stage gated heads directly in K16 lane order and preserve the two-term TMA panel route from 52 columns. |
| M `src/ops/kernel/speculative_round.cuh`, M `src/ops/launcher/speculative_round.cu`, M `src/ops/launcher/speculative_round.h`, M `src/ops/wrapper/speculative_round.cpp` | Address immutable selector planes in both device consumers. Preserve RNG, commit and tree chains. Constrain sparse register use on SM120a only. |
| M `src/ops/candidate_selector/bf16/candidate_selector_path.cu`, M `src/ops/wrapper/candidate_selector.cpp` | Generate confidence independently of the sampled draw. |
| M `src/ops/kernel/embed_gather.cuh`, M `src/ops/launcher/embed_gather.cu`, M `src/ops/launcher/embed_gather.h`, M `src/ops/ple/ple.cu`, M `src/ops/wrapper/embedding.cpp` | Expand embeddings, prepare masked draft rows and rotations, and gather PLE with vectorized stores. |
| M `src/ops/context_kv_materialize/context_kv_materialize.cpp`, M `src/ops/context_kv_materialize/materialize.cu`, M `src/ops/qsa/qsa_select.cu` | Prepare grouped attention inputs and materialize only valid packed columns. |
| M `src/ops/linear_attention/gated_delta_net/chunked/launch.h`, M `src/ops/linear_attention/gated_delta_net/chunked/prepare.cu`, M `src/ops/linear_attention/gated_delta_net/gated_delta_net.cpp`, M `src/ops/linear_attention/gated_delta_net/launch.h`, M `src/ops/linear_attention/gated_delta_net/recurrent.cu`, M `src/ops/linear_attention/gated_delta_net/recurrent.cuh`, M `src/ops/linear_attention/gated_delta_net/replay.cpp` | Combine raw projected gates and convolution in live lanes, mask the final tile, and publish the three saved raw columns after preparation. |
| M `src/ops/rmsnorm_rope/kernel.cuh`, M `src/ops/rmsnorm_rope/launch.cu`, M `src/ops/rmsnorm_rope/launch.h`, M `src/ops/rmsnorm_rope/rmsnorm_rope.cpp` | Reuse proposal-local FP32 rotations in the D128 Q/K norm while retaining the original head reduction and BF16 cast. |
| M `src/ops/offloaded_sparse_moe/cuda/moe_layer.cu`, M `src/ops/offloaded_sparse_moe/cuda/wide_expert.cu`, M `src/ops/offloaded_sparse_moe/cuda/wide_expert.h` | Compute the shared score inside the top-eight warp with the original FP32 dot. Keep compact plans, inverse scatter packing, suffix means and inverse RMS. |

## Serving and product references

Preserve advertised protocol behavior and the same public Engine for generation and scoring. Keep SSD settings specific to the RTX profile. Archive wave records unchanged when updating live guidance.

| Action and path | Mechanism |
|---|---|
| M `src/serve/openai_chat_http.cpp`, M `src/serve/openai_responses_http.cpp`, M `src/serve/serve_options.cpp` | Keep stream correlation, SSD response policy and help for both cache budgets. |
| M `docs/cli.md`, **M `docs/maintainer/dflash.md`**, M `docs/perplexity.md`, **M `docs/qwen3_8-flash-next.md`**, **M `docs/serving.md`** | Explain residency, controller behavior, scoring and request counter attribution. |
| **A `ARCHITECTURE.md`**, **A `FINAL_SUMMARY.md`**, **M `README.md`**, **A `VERIFY_RTX.md`** | Publish the current package identity, controlled comparisons, quality gates and architecture. |
| A `docs/gb10/20261227-changelog.md`, A `docs/gb10/20261228-changelog.md`, A `docs/waves/WAVE_1_ARCHITECTURE.md`, A `docs/waves/WAVE_1_FINAL_SUMMARY.md`, A `docs/waves/WAVE_2_ARCHITECTURE.md`, A `docs/waves/WAVE_2_FINAL_SUMMARY.md`, A `docs/waves/WAVE_3_ARCHITECTURE.md`, A `docs/waves/WAVE_3_FINAL_SUMMARY.md`, A `docs/waves/WAVE_4_ARCHITECTURE.md`, A `docs/waves/WAVE_4_FINAL_SUMMARY.md`, A `docs/waves/WAVE_5_ARCHITECTURE.md`, A `docs/waves/WAVE_5_FINAL_SUMMARY.md`, A `docs/waves/WAVE_6_ARCHITECTURE.md`, A `docs/waves/WAVE_6_FINAL_SUMMARY.md`, A `docs/waves/WAVE_7_ARCHITECTURE.md`, A `docs/waves/WAVE_7_FINAL_SUMMARY.md`, A `docs/waves/WAVE_8_ARCHITECTURE.md`, A `docs/waves/WAVE_8_FINAL_SUMMARY.md`, **A `docs/waves/WAVE_9_ARCHITECTURE.md`**, **A `docs/waves/WAVE_9_FINAL_SUMMARY.md`** | Retain the immutable historical records and dated branch accounting. |

## Tests and benchmarks

Keep real host tests separate from CUDA qualification and require a matched workload before accepting a speed claim. Preserve upstream oracle improvements and reapply packed-tail and recovery coverage. No inference benchmark source changed.

| Action and path | Mechanism |
|---|---|
| **A `tests/offline/gdn_order.awk`**, **A `tests/offline/gdn_order.sh`** | Check the linked control path in both binaries and reject activation reads before its own ACQBULK. |
| **A `tests/offline/test_gdn_control_host.cpp`**, **A `tests/offline/test_lane_state.cpp`** | Simulate every control width through T=16 against FP64, check long KV addressing and guard live and replay GDN state across reordered widths. |
| **M `tests/README.md`**, **A `tests/offline/CMakeLists.txt`**, A `tests/offline/configure.sh`, A `tests/offline/container.sh`, A `tests/offline/cubins.sh`, **A `tests/offline/images.sh`**, A `tests/offline/profile.sh`, A `tests/offline/workspace.sh`, **A `tests/run_offline.sh`** | Use the available pinned LLVM 24 fixture, check both installed Wave 9 products and reject skipped tests. |
| **A `tests/offline/test_gdn_pair.cpp`**, A `tests/offline/test_profile.cpp`, A `tests/offline/test_tap_norm.cpp` | Check the active profile and compile poisoned RMSNorm-to-control replays with independent dots and parent samples, two-term pack and tap tests. |
| A `tests/offline/test_packed_device.cpp`, A `tests/offline/test_stock_aio.cpp`, A `tests/offline/test_vision_file.cpp`, A `tests/offline/test_workspace.cpp` | Check native direct I/O, file-backed vision, packed graph replay with immutable proposals and changing row order, masked rotations and arena capacity. |
| **A `tests/models/qwen4_exp/test_ngram_volume_ssd_cache.cpp`**, A `tests/models/qwen4_exp/test_pair_width.cpp` | Check metadata warming, exact merged payloads in two 75K histories, hints, failed reads, hybrid stall recovery, deferred insertion, calibration and per-rank diagnostics. |
| A `tests/models/qwen4_exp/test_ple_directory.cpp`, M `tests/models/qwen4_exp/test_vision_window.cpp`, M `tests/models/qwen4_exp/tests.cmake`, M `tests/runtime/test_draft_length.cpp` | Protect both ways at production capacity under cold and warm sweeps, vision bounds and acceptance pricing. |
| M `tests/ops/test_offloaded_moe_layer.cu`, M `tests/ops/test_qsa.cpp` | Check shared gate dots and dispatch replay, BF16-rounded H256 in place, represented attention and packed tails. |
| M `tests/ops/test_speculative_round.cpp` | Poison unused law ranks and check reversed tokenwise and block acceptance against the independent oracle. |
| M `tests/ops/test_candidate_selector.cpp`, M `tests/ops/test_context_kv_materialize.cpp`, M `tests/ops/test_gated_delta_net.cpp`, M `tests/ops/test_gated_delta_net_replay_record_conv.cpp`, M `tests/ops/test_ple.cpp` | Protect independent selection, packed KV writes, projected GDN gates and partial tiles, recurrent state, PLE row bytes, attention, resident inverse routing and exact scattered A4 codes. |

# 2026-12-28 · Astra Wave 10 and GB10 rebase notes

## Range and scope

The upstream base is `origin/main` at `cdb0b6a2be4c2d8b653a0e0d56c3074d4749a91c`. Milestone HEAD before appending this tracking entry is `71f6752597dd7e9e9b6b2b9099c4d18f3e0c0b0e`. The packaged product revision is `9ab66715883a70bb1ae78b8ed87506c9bfac027b`.

* Upstream through milestone including the SSD seed and historical wave records, 180 files changed, 13217 insertions(+), 1030 deletions(-).
* Wave 9 head `7baa4c5a36c4fc85f2a40b8a048352d45503b2cc` through milestone, 27 files changed, 1251 insertions(+), 545 deletions(-).
* The integrated `cuda-kernel-toolkit/` is intentionally excluded from file enumeration. It has no changes in this range. A, M and D indicate additions, modifications and deletions relative to upstream. **Bold paths** changed in Wave 10. The preceding Wave 9 entry remains intact. The policy at the start of each subsystem is the default for resolving rebase conflicts.

The [release record](../waves/WAVE_10_FINAL_SUMMARY.md) separates offline observations from open live gates. The [design](../waves/WAVE_10_ARCHITECTURE.md) covers the volume-lifetime read policy, confirmation before draft I/O, packed sparse Clock backing, the paired proposal control and opt-in GDN projection. Wave 10 made no CUDA kernel or quantization changes. Only the optional SSD profile selects these changes. The stock GB10 path retains its own launch and memory policy. The common stack parser now also accepts saved resource reports.

## Why retain architecture-specific choices

GB10 uses 48 SMs and a unified 128 GiB LPDDR5X pool. Keep its wave sizing, zero-staging mapped paths and fully device-resident MoE over upstream 170-SM constants and host offloading. Grace has 20 big.LITTLE ARMv9.2 cores. Measure CPU thread counts and affinity independently. Its Tensor Core FP32 accumulation throughput has 1:1 parity with FP16 accumulation for the relevant path. Prefer FP32 accumulation and preserve `__vsub4` emulation and FMA contraction safeguards. Bandwidth-bound decode rewards amortization, with different speculative widths and sliced-K schedules from the discrete card.

The 60 W SM120a target has 24,467 MiB of GDDR7 ECC and a 20.48 GB SSD PLE table. Its 832 MiB host tier, 768 MiB GPU tier and demand pricing address this particular capacity and I/O path. Reuse exact tags, bounded read ownership and mathematical boundaries on GB10 or gfx1151. Prefer resident tables where UMA permits. Re-measure native launch shapes, page policy and synchronization costs. The offline checks do not qualify a speed or quality claim on any GPU.

## Build, converter and tools

Keep separate SM121a and SM120a targets and the original GB10 build path. Accept upstream toolchain fixes while preserving the explicit native-only package gate. Keep the converter recipes, artifact encoding and existing benchmark tools. Synthetic reader comparisons belong to the SSD fixture.

| Action and path | Mechanism |
|---|---|
| A `.containerignore`, **A `Containerfile`**, A `build_fedora.sh` | Pin the offline CUDA bases, restrict build inputs, stamp the Wave 10 package and install both native tools. |
| M `CMakeLists.txt`, M `cmake/GenerateBuildId.cmake`, M `cmake/InfernixTargets.cmake`, A `cmake/SplitCudaLink.sh`, M `src/ops/CMakeLists.txt` | Stamp build identity and bound device linking by module with the VQ2 codebook linked to its consumers. |
| **M `tools/cuda_stack/check_cuda_stack.py`** | Parse saved linked resource reports with the same normalized symbol keys and maximum STACK and LOCAL as the direct binary check. Keep the upstream allowance unchanged. |

## In-tree interfaces, core, artifact and runtime

Keep the GPU and host ledgers distinct on RTX. Preserve mapped UMA defaults on GB10. Merge upstream validation, scheduling and accounting fixes with the appropriate platform-specific policy.

| Action and path | Mechanism |
|---|---|
| M `include/infernix/ops/gdn_input_proj.h` | Specify the joint RHT16 and BF16 control projection with caller-owned operands and scratch. |
| M `include/infernix/ops/candidate_selector.h`, M `include/infernix/ops/speculative_round.h` | Expose independent confidence, a replay-time device permutation, compact verification and the wider sparse law pitch. |
| M `include/infernix/ops/linear.h`, M `include/infernix/ops/linear_swiglu.h` | Define eligibility, operand shapes and caller-owned scratch for the two epilogue consumers. |
| M `include/infernix/ops/embedding.h`, M `include/infernix/ops/offloaded_sparse_moe.h`, M `include/infernix/ops/ple.h`, M `include/infernix/ops/rmsnorm_rope.h` | Specify expanded and masked embeddings, cached rotations, row transfers, shared-score resident routing plans and simultaneous tap mean and inverse RMS. |
| M `include/infernix/ops/context_kv_materialize.h`, M `include/infernix/ops/gated_delta_net.h`, M `include/infernix/ops/qsa.h` | Keep recording, projected gate inputs, partial convolution tiles and the FP16 split-query view consistent. |
| M `src/artifact/file_io.cpp`, M `src/artifact/materializer.cpp`, A `src/core/direct_upload.h`, M `src/core/read_only_file.h`, M `src/core/read_only_file_posix.cpp` | Use bounded direct upload and aligned I/O, handle final blocks, reuse asynchronous contexts and retain complete batches in input order. |
| M `src/core/device.cu`, A `src/core/pinned_gate.cuh` | Share the stream-ordered publication gate across upload and PLE consumers. |
| M `src/core/host_memory.cpp`, M `src/core/host_memory.h` | Allow small-page lazy backing for the CPU-only sparse Clock while retaining dense mapped memory elsewhere. |
| A `src/core/ssd_weights.h` | Parse bounded worker counts and cache capacities, retaining an explicit SSD mode and optional first-use census. |
| M `src/runtime/engine/model_instance.cpp`, M `src/runtime/engine/qwen4_exp_instance.cpp` | Resolve scoring residency, charge exact tags, optional census, independent anchor and first-draft rings and prompt scratch, report worker capacity and retain device experts. |
| M `src/runtime/speculative/gamma_downshift.h` | Include controller configuration in equality under Clang. |

## Models, experts and PLE

Prefer GB10 resident MoE and mapped memory when resolving offload conflicts. Accept upstream model mathematics, configuration and template fixes with adaptations. Preserve verified-prefix identity, abort cleanup and the request-invariant route.

| Action and path | Mechanism |
|---|---|
| M `src/models/inkling2/execution/dspark.cpp` | Defer device-specific sliding split queries until drafter planning. |
| M `src/models/qwen3_5/frontend/chat_template.cpp`, M `src/models/qwen3_5/frontend/chat_template.h` | Probe disabled-thinking spelling without changing protocol semantics. |
| M `src/models/qwen3_5/execution/vision_weight_stream.cpp`, M `src/models/qwen3_5/execution/vision_weight_stream.h`, A `src/models/qwen3_5/load/vision_file.h`, M `src/models/qwen3_5/load/vision_overlay.cpp`, M `src/models/qwen3_5/load/vision_overlay.h` | Carry optional file-backed vision objects through binding and streaming. |
| M `src/models/qwen4_exp/load.cpp`, M `src/models/qwen4_exp/model.h` | Own the detached vision data, enforce residency and release uploaded expert scales. |
| M `src/models/qwen4_exp/execution/dflash2.cpp`, M `src/models/qwen4_exp/execution/dflash2.h` | Bind independent confidence, combine mask selection with row gather and keep one FP32 rotation table per proposal. |
| A `src/models/qwen4_exp/execution/gdn_control.h` | Require explicit opt-in for each experimental control width class. Pair alone never enables the grid. |
| M `src/models/qwen4_exp/execution/forward.cpp`, M `src/models/qwen4_exp/execution/forward.h` | Default to separate projections. Select qualified shapes for experimental RHT16 control, once-per-head queries and shared-score plans. Fuse prefill controls and convolution and co-produce a tap and inverse RMS at eligible BF16 boundaries. Keep ordered reduction diagnostic. |
| **M `src/models/qwen4_exp/program/dflash2_program.cpp`**, M `src/models/qwen4_exp/program/graph_set.cpp`, **A `src/models/qwen4_exp/program/pair_width.h`** | Keep the replay-time permutation by default. Exchange both complete sparse laws with draws in the off control. Issue only confirmed first drafts and finish host admission after gate release. |
| **M `src/models/qwen4_exp/program/ngram_volume.cpp`**, **M `src/models/qwen4_exp/program/ngram_volume.h`** | Select the shared pread pool permanently on lead installation or cold pressure. Join startup walks, merge disjoint pages, and assign sparse payload offsets once under a single slab writer. |
| A `src/models/qwen4_exp/program/ple_access.h`, A `src/models/qwen4_exp/program/ple_directory.h`, **A `src/models/qwen4_exp/program/ple_lookahead.h`**, A `src/models/qwen4_exp/program/ple_reader.h` | Predict CPU hashes only, confirm the full EOS-aware history and refilter GPU coverage. Keep the separate prompt lookahead and committed anchor paths. |
| M `src/models/qwen4_exp/program/program.h`, **M `src/models/qwen4_exp/program/program_impl.h`** | Drain metadata before serving, clear predictions at admission and resume, expose the first pool reason and CPU plan counts, and charge deferred Clock work to its original consumers. |
| M `src/models/qwen4_exp/program/vision_program.cpp`, M `src/models/qwen4_exp/program/vision_window.h` | Bound the streamed upload window by measured free memory, the 23,550 MiB ceiling and allocation granularity. |

## Ops and quantization

Keep the GB10 sliced-K and launch bounds. Restrict shorter live ranges to SM120 and measure linked code after rebasing. Preserve FP32 accumulation, semantic BF16 casts and both residual terms. Accept upstream numerical fixes and repeat the independent oracles.

| Action and path | Mechanism |
|---|---|
| M `src/ops/gdn_input_proj/nvfp4/nvfp4_gdn_input_plan.h`, M `src/ops/wrapper/gdn_input_proj.cpp` | Validate the 35B joint control projection and scope the BF16 rotated operand to the projection. |
| M `src/ops/qsa/qsa.cu`, M `src/ops/qsa/qsa_prepare.cu` | Round Q to BF16, form the H256 FP16 query once, then stage it into split attention. Reuse shared storage after the QK barrier. |
| A `src/ops/common/sm120_spills.cuh`, M `src/ops/linear_swiglu/q8/q8_linear_swiglu_stream_pair.cu`, M `src/ops/resident_moe/resident_moe.cu` | Gate the nine-chunk Q8 lead, interleaved Q4 dots and constrained schedules on SM120 without relaxing CTA floors. |
| A `src/ops/common/rmsnorm_row.cuh`, A `src/ops/common/silu_mul_pair.cuh`, M `src/ops/kernel/rmsnorm.cuh`, M `src/ops/kernel/silu_and_mul.cuh` | Share the RMS reduction, permute pair stores only for the new packer and retain the BF16 SwiGLU product. |
| M `src/ops/linear/bf16/bf16_skinny.cuh`, M `src/ops/linear/nvfp4/shapes/n12288_k2048.cu` | Use coherent cached activation loads on the opt-in grid to prevent hoisting above the control wait. Retain the immutable weight prefetch and reduction order. |
| M `src/ops/linear/nvfp4/nvfp4_a4.cu`, M `src/ops/linear/nvfp4/nvfp4_a4_quantize.cuh`, M `src/ops/linear/nvfp4/nvfp4_a4_tma_launch.h`, M `src/ops/linear/nvfp4/nvfp4_dispatch.cpp`, M `src/ops/linear/nvfp4/nvfp4_dispatch.h`, M `src/ops/linear/nvfp4/nvfp4_launch.cuh` | Keep the joint projection launch and checks behind the model opt-ins. Stage gated heads directly in K16 lane order and preserve the two-term TMA panel route from 52 columns. |
| M `src/ops/kernel/speculative_round.cuh`, M `src/ops/launcher/speculative_round.cu`, M `src/ops/launcher/speculative_round.h`, M `src/ops/wrapper/speculative_round.cpp` | Address immutable selector planes in both device consumers. Preserve RNG, commit and tree chains. Constrain sparse register use on SM120a only. |
| M `src/ops/candidate_selector/bf16/candidate_selector_path.cu`, M `src/ops/wrapper/candidate_selector.cpp` | Generate confidence independently of the sampled draw. |
| M `src/ops/kernel/embed_gather.cuh`, M `src/ops/launcher/embed_gather.cu`, M `src/ops/launcher/embed_gather.h`, M `src/ops/ple/ple.cu`, M `src/ops/wrapper/embedding.cpp` | Expand embeddings, prepare masked draft rows and rotations, and gather PLE with vectorized stores. |
| M `src/ops/context_kv_materialize/context_kv_materialize.cpp`, M `src/ops/context_kv_materialize/materialize.cu`, M `src/ops/qsa/qsa_select.cu` | Prepare grouped attention inputs and materialize only valid packed columns. |
| M `src/ops/linear_attention/gated_delta_net/chunked/launch.h`, M `src/ops/linear_attention/gated_delta_net/chunked/prepare.cu`, M `src/ops/linear_attention/gated_delta_net/gated_delta_net.cpp`, M `src/ops/linear_attention/gated_delta_net/launch.h`, M `src/ops/linear_attention/gated_delta_net/recurrent.cu`, M `src/ops/linear_attention/gated_delta_net/recurrent.cuh`, M `src/ops/linear_attention/gated_delta_net/replay.cpp` | Combine raw projected gates and convolution in live lanes, mask the final tile, and publish the three saved raw columns after preparation. |
| M `src/ops/rmsnorm_rope/kernel.cuh`, M `src/ops/rmsnorm_rope/launch.cu`, M `src/ops/rmsnorm_rope/launch.h`, M `src/ops/rmsnorm_rope/rmsnorm_rope.cpp` | Reuse proposal-local FP32 rotations in the D128 Q/K norm while retaining the original head reduction and BF16 cast. |
| M `src/ops/offloaded_sparse_moe/cuda/moe_layer.cu`, M `src/ops/offloaded_sparse_moe/cuda/wide_expert.cu`, M `src/ops/offloaded_sparse_moe/cuda/wide_expert.h` | Compute the shared score inside the top-eight warp with the original FP32 dot. Keep compact plans, inverse scatter packing, suffix means and inverse RMS. |

## Serving and product references

Preserve advertised protocol behavior and the same public Engine for generation and scoring. Keep SSD settings specific to the RTX profile. Archive wave records unchanged when updating live guidance.

| Action and path | Mechanism |
|---|---|
| M `src/serve/openai_chat_http.cpp`, M `src/serve/openai_responses_http.cpp`, M `src/serve/serve_options.cpp` | Keep stream correlation, SSD response policy and help for both cache budgets. |
| M `docs/cli.md`, **M `docs/maintainer/dflash.md`**, M `docs/perplexity.md`, **M `docs/qwen3_8-flash-next.md`**, **M `docs/serving.md`** | Explain residency, controller behavior, scoring and request counter attribution. |
| **A `ARCHITECTURE.md`**, **A `FINAL_SUMMARY.md`**, **M `README.md`**, **A `VERIFY_RTX.md`** | Publish the current package identity, controlled comparisons, quality gates and architecture. |
| A `docs/gb10/20261227-changelog.md`, A `docs/gb10/20261228-changelog.md`, **A `docs/waves/WAVE_10_ARCHITECTURE.md`**, **A `docs/waves/WAVE_10_FINAL_SUMMARY.md`**, A `docs/waves/WAVE_1_ARCHITECTURE.md`, A `docs/waves/WAVE_1_FINAL_SUMMARY.md`, A `docs/waves/WAVE_2_ARCHITECTURE.md`, A `docs/waves/WAVE_2_FINAL_SUMMARY.md`, A `docs/waves/WAVE_3_ARCHITECTURE.md`, A `docs/waves/WAVE_3_FINAL_SUMMARY.md`, A `docs/waves/WAVE_4_ARCHITECTURE.md`, A `docs/waves/WAVE_4_FINAL_SUMMARY.md`, A `docs/waves/WAVE_5_ARCHITECTURE.md`, A `docs/waves/WAVE_5_FINAL_SUMMARY.md`, A `docs/waves/WAVE_6_ARCHITECTURE.md`, A `docs/waves/WAVE_6_FINAL_SUMMARY.md`, A `docs/waves/WAVE_7_ARCHITECTURE.md`, A `docs/waves/WAVE_7_FINAL_SUMMARY.md`, A `docs/waves/WAVE_8_ARCHITECTURE.md`, A `docs/waves/WAVE_8_FINAL_SUMMARY.md`, A `docs/waves/WAVE_9_ARCHITECTURE.md`, A `docs/waves/WAVE_9_FINAL_SUMMARY.md` | Retain the immutable historical records and dated branch accounting. |

## Tests and benchmarks

Keep real host tests separate from CUDA qualification and require a matched workload before accepting a speed claim. Preserve upstream oracle improvements and reapply packed-tail and recovery coverage. No inference benchmark source changed.

| Action and path | Mechanism |
|---|---|
| **A `tests/offline/sm120a_stack_wave9.json`**, **A `tests/offline/stack.py`** | Compare both products with all 148 nonzero W9 maxima and reject any new growth or more than 40 inherited project exceptions. |
| **A `tests/offline/clock_footprint.sh`** | Check equal rows and physical work in fresh host processes. Compare sparse RSS at fixed 832 MiB capacity. |
| A `tests/offline/gdn_order.awk`, **A `tests/offline/gdn_order.sh`** | Save each product resource report and reject activation reads before the relevant control path ACQBULK. |
| A `tests/offline/test_gdn_control_host.cpp`, A `tests/offline/test_lane_state.cpp` | Simulate every control width through T=16 against FP64, check long KV addressing and guard live and replay GDN state across reordered widths. |
| **M `tests/README.md`**, **A `tests/offline/CMakeLists.txt`**, A `tests/offline/configure.sh`, A `tests/offline/container.sh`, A `tests/offline/cubins.sh`, **A `tests/offline/images.sh`**, A `tests/offline/profile.sh`, A `tests/offline/workspace.sh`, **A `tests/run_offline.sh`** | Use the available pinned LLVM 24 fixture, check both installed Wave 10 products and reject skipped tests. |
| A `tests/offline/test_gdn_pair.cpp`, A `tests/offline/test_profile.cpp`, A `tests/offline/test_tap_norm.cpp` | Check the active profile and compile poisoned RMSNorm-to-control replays with independent dots and parent samples, two-term pack and tap tests. |
| A `tests/offline/test_packed_device.cpp`, A `tests/offline/test_stock_aio.cpp`, A `tests/offline/test_vision_file.cpp`, A `tests/offline/test_workspace.cpp` | Check native direct I/O, file-backed vision, packed graph replay with immutable proposals and changing row order, masked rotations and arena capacity. |
| **A `tests/models/qwen4_exp/test_ngram_volume_ssd_cache.cpp`**, **A `tests/models/qwen4_exp/test_pair_width.cpp`** | Check sustained lead concurrency, injected pressure, candidate hashes under blocked reads, late completions, full and partial slabs, paired 75K histories and complete proposal permutations. |
| A `tests/models/qwen4_exp/test_ple_directory.cpp`, M `tests/models/qwen4_exp/test_vision_window.cpp`, M `tests/models/qwen4_exp/tests.cmake`, M `tests/runtime/test_draft_length.cpp` | Protect both ways at production capacity under cold and warm sweeps, vision bounds and acceptance pricing. |
| M `tests/ops/test_offloaded_moe_layer.cu`, M `tests/ops/test_qsa.cpp` | Check shared gate dots and dispatch replay, BF16-rounded H256 in place, represented attention and packed tails. |
| M `tests/ops/test_speculative_round.cpp` | Poison unused law ranks and check reversed tokenwise and block acceptance against the independent oracle. |
| M `tests/ops/test_candidate_selector.cpp`, M `tests/ops/test_context_kv_materialize.cpp`, M `tests/ops/test_gated_delta_net.cpp`, M `tests/ops/test_gated_delta_net_replay_record_conv.cpp`, M `tests/ops/test_ple.cpp` | Protect independent selection, packed KV writes, projected GDN gates and partial tiles, recurrent state, PLE row bytes, attention, resident inverse routing and exact scattered A4 codes. |
