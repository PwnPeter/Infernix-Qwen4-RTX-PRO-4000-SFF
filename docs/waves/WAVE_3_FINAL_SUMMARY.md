# Astra Wave 3 release record

**Offline package verified on Fedora x86-64 on 27 December 2026. Live qualification remains open.** Branch `wave3-astra` starts from Astra Wave 2 at `ad06189b` on upstream `cdb0b6a2` plus the SSD seed.

| Release identity | Value |
|---|---|
| Rootless local tag | `localhost/infernix-qwen4-astra:wave3` |
| Manifest pin | `localhost/infernix-qwen4-astra@sha256:8586f3c66a009a5f7828d4c16efbd7e238bfa31d6db96806327ec86977489147` |
| Immutable local image ID | `c9b2766cbc46e3895d816451b3d37457d777290230eb7dc640e3547a4ff532a4` |
| Embedded build ID | `cd138aaecf12db2e436b30fb58207ef13355f867-astra-wave3` |
| Packaged programs | `/usr/local/bin/infernix-serve` and `/usr/local/bin/infernix-perplexity` |

The later test fixture pin and documentation do not change the embedded product revision. The delivered image and the earlier Wave 2 rollback image remain in the local store.

## What changed

- Eligible flat C2 graphs now verify the exact sum of the two live widths. Seven drafts and two drafts occupy **11 target columns instead of 16**, including both anchors. The longest prefix goes first. Acceptance and commit restore the original request order and physical slots. The surviving lane immediately requests its full available C1 block.
- The GPU packs IDs from DFlash2, verifies and accepts on the proposal stream. A reader uses its own event and pinned data for PLE. Widths come from past acceptance, so a change in request difficulty can take several rounds to learn. The trained proposal still computes seven ranks. The SSD gate can wait, and the Engine still synchronizes after acceptance for stop, cancellation and partial commit. General constrained, copy, tree and reproducible paths retain their existing policy.
- The [CUDA changes](ARCHITECTURE.md#work-at-60-w) fuse four-stream embedding expansion, verification PLE gate, normalization, convolution and residual add, and parts of MoE routing, planning and inverse scatter. GDN, QSA and drafter KV use the packed extent. Eligible full prefill bodies capture separately for each physical slot. The existing NVFP4 QKV and attention epilogues remain. No new quantization, pruning, artifact conversion or protocol change was introduced.
- The 768 MiB GPU tier uses two ways per set. The host Clock now uses all 768 MiB of payload. A third simultaneous collision can still bypass a set. Per-request Info counters distinguish GPU hits, host hits, staged duplicates, SSD rows and physical reads, plus packed work and gate waits. [Counter definitions and ablations](ARCHITECTURE.md#reading-a-requests-ple-line) describe attribution.

## Evidence obtained

| Check | Result |
|---|---|
| `./build_fedora.sh` | Passed using the existing Ninja tree in pinned, network-disabled rootless Podman stages with no pulls. CUDA 13.3.1, NVCC 13.3.73, GCC 13.3, `120a-real`. |
| Linked products and image | 74 native `sm_120a` cubins in **each** executable, zero other architectures and zero PTX. Both packaged binaries matched the inspected files byte for byte, resolved their libraries and passed `--help` in the read-only runtime as UID 1000. |
| `./tests/run_offline.sh` | 32/32 host CTest cases passed, zero failures and zero skips. GCC and Clang 24 syntax checks passed with warnings as errors. No GPU device or CDI hook was exposed. |
| Storage and state | Stock seccomp allowed two 64-block direct reads using 16 buffers each. Tests exercised synthetic volume contents, non-power-of-two sizing, coalescing and attribution, shuffled consumers, LRU conflicts, aborts, all 42 shape keys, permutation and cancellation, survivor policy, vision lease boundaries, serving arguments, schemas and SSD scoring normalization. |
| Static kernel inspection | The in-tree toolkit parsed 11,531 symbols from the linked server. The inspected pack, embedding, PLE record, dispatch, count, resident scan/scatter, GDN record, QSA prepare and grouped context KV families reported zero stack and local bytes. The six PLE record variants use 86–90 registers. |
| Compiled only | Seven CUDA families in `astra_ple`, including independent arithmetic and state checks, plus the arena probe and vision uploader. Device execution and graph capture were outside this offline run. |

Early compilation caught a missing standard header and a CUDA launch initializer in routing, and a missing device declaration in the new test. These were fixed before packaging. The initial PLE record specialization used a 1,024-thread bound and spilled 24 bytes. Restricting the 2,048-wide specialization to its actual 256 threads raised its inspected FP32-normalization variant from 64 to 90 registers. Per-symbol SASS changed from 1,176 instructions with six local loads and seven stores to 1,136 with none. Register pressure remains a tradeoff. This checkout lacked the referenced GitHub GPU playbooks and the toolkit CLI environment lacked NumPy, so the checks used its Python 3.11 resource, instruction and wave-analysis modules directly. The old Clang fixture was absent during the first suite invocation. Test commit `3542a3ee` pins a locally available Clang 24 manifest. The complete rerun passed.

## Resource risk and live decision

The supplied Wave 2 leaderboard reports **23,068 MiB VRAM and 6,087 MiB RAM**. The new GPU payload adds 256 MiB. The planning allowance for 79 additional possible graph executables adds 316 MiB. Adding those two terms to the historical peak gives **23,640 MiB**, just 10 MiB below the target. This sensitivity calculation cannot establish actual peak usage. Executable sizes, first capture, allocator behavior, KV growth and concurrent vision can change the result. The host Clock and directory add 285.5 MiB combined before changes to driver memory, pinned buffers and other allocations. The smaller 768 MiB choice preserves more room for graphs than a 1,024 MiB payload.

Wave 2 reported 187.4 tok/s short C2 wall and 439.0 server decode, with 100% of prefill and 82.6% of C2 power samples capped at 60 W. At the supplied 70-SM topology the toolkit models a partially occupied last wave for the 1,536-column embedding kernel. One kernel's wave model cannot choose the best whole-model chunk, so the tested 1,536-token profile stays fixed. The previous 2,048-token configuration had a reported fit failure.

No live GPU, weights, model requests or power telemetry were accessed. **All Wave 3 rates, power consumption, cache hit rates, numerical parity, tool and vision behavior, needle isolation, startup and peak memory are unmeasured.** The [matched runbook](VERIFY_RTX.md) sets the full targets, including 250–300+ tok/s C2 wall, bit-exact decisions, PPL drift no greater than +0.15%, both needles, ≤23,650 MiB VRAM and ≤6,800 MiB RAM. Keep the candidate separate from production until the live gates pass.
