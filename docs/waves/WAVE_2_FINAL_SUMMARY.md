# Astra Wave 2 release record

**Built and checked offline on Fedora, 27 December 2026. Live qualification is pending.** The updated Infernix route starts from upstream `cdb0b6a2` and the supplied SSD seed `1bf8bb2c`. The branch is `wave2-astra`.

| Release identity | Value |
|---|---|
| Local tag | `localhost/infernix-qwen4-astra:wave2` |
| Verified manifest pin | `localhost/infernix-qwen4-astra@sha256:95a4ecc33c74adfc5995b331ca56930c66612017c219e29dcf8d1f4a9e3f1b1d` |
| Immutable local image ID | `b48c8561f80c1f812d5e920aaf88110fafde09c80e5446a3d1005ab121fb1349` |
| Embedded build ID | `9e09d308b19679e2cf3f9c803ebd76a7b8e004e7-astra-wave2` |
| Product commands | `/usr/local/bin/infernix-serve` and `/usr/local/bin/infernix-perplexity` |

The later test-only commit `40d4fe66` adds direct evidence for stock seccomp. Test and documentation commits do not change the embedded product revision. The tag is available in this user's rootless Podman store.

## Changes and costs

- Reused Wave 1's on-demand vision tower and scoped forward scratch, and adopted the four-way host Clock budget approach from Opus Wave 1. The default adds a 512 MiB GPU tier and a 512 MiB host payload. Host Clock metadata costs another 21 MiB and the GPU shadow directory costs 32 MiB at 128 bytes per row. The launch still reserves the full 4,096 MiB host prefix budget. Image encoding now depends on direct disk reads and temporary staging.
- A fused CUDA Op fills device slots and decodes the original E4M3FN bytes with the original scale. Hot decode and verification avoid SSD requests, payload copies and the pinned wait. The CPU still hashes rows and sends selectors. Direct-mapped GPU collisions may cause extra host traffic. Cold prefill and decode can wait for storage. No custom seccomp, `io_uring` dispatch or Wave 1 per-slot graph scheme is required.
- The auto-length DFlash2 pair policy can cap a weak lane independently and prices the physical rectangle with the rebased cost model. Additional graph captures cover control transfers and eligible acceptance paths. This can add startup work and graph memory. The proposal and acceptance boundaries still require host decisions. A shorter logical row can still pay for padded compute.
- The product keeps NVFP4 KV, the existing target kernels, expert activations, all experts, the original artifact formats and the serving API. SSD scoring now resolves automatic n-gram residency to volume. No model file was opened, regenerated, quantized or modified during this run.

## Evidence obtained

| Check | Result |
|---|---|
| `./build_fedora.sh` | Success. Pinned rootless Podman stages, no network or pulls, CUDA 13.3.1 toolkit, NVCC 13.3.73, GCC 13.3, `120a-real`. |
| Linked products | 74 native `sm_120a` cubins in **each** executable, zero other architectures and zero embedded PTX. The packaged binaries matched the inspected files byte for byte. Both resolved their libraries and passed `--help` in the read-only runtime as UID 1000. |
| `./tests/run_offline.sh` | 32/32 host CTest cases passed, 0 failed, 0 skipped. GCC and Clang 24 syntax checks passed with warnings as errors. No NVIDIA device was exposed. |
| Direct reader | With stock seccomp and direct-only SSD mode, two 64-page reads used 16 distinct ring buffers each. The serial fallback would use one. The Clock test verified real synthetic volume data, coalescing, repeated hot reads without disk reads and malformed budgets. |
| Other host checks | Shuffled PLE consumers, collisions, aborts, pair policy against a first-rejection oracle, split vision bytes and truncation, resource boundaries, scheduling, schemas, tools, exact serve arguments and scoring normalization. |
| Linked kernel inspection | Both cached-embed variants had 30 registers, 0 stack bytes and 0 local bytes in the linked server. The in-tree toolkit parsed 200 SASS instructions per exact symbol. This is static evidence only. |

An initial Clang run found that `GammaDownshift`'s default comparison was deleted because its config lacked equality. Added memberwise equality and a copied-state regression test. A preliminary wrapper exited with a shell syntax error after linking because its source changed while running. The cleanup trap ran and the final wrapper completed the full package checks. The cold CUDA compile also reported an existing unused `kGroupsPerRow` in the NVFP4 attention projection. No warning suppression was added. The preliminary unstamped build was superseded by the stamped release above.

## What remains unmeasured

The owner prohibited live GPU activity. No GPU execution, profiling, production artifact load or model request was performed. The CUDA PLE oracle, arena probe and vision uploader were compiled only. Actual GPU graph capture and replay, output equivalence, PPL, `/v1/decide`, tool and reasoning behavior, vision latency, needle isolation, startup, power and peak VRAM/RAM remain open. No model speedup or full-speed seccomp claim follows from the host tests.

The Wave 1 figures of 22,564 MiB VRAM, 90–116 prose and 202–215 code tok/s, and 469.2 server decode tok/s belong to earlier measurements. Server decode did not imply equivalent C2 wall throughput. Whether Wave 2 recovers C1 and reaches the 280 tok/s C2 wall goal requires the [matched live run](VERIFY_RTX.md). Require PPL drift ≤+0.15%, decision error ≤0.0001, both long-context checks, peak VRAM ≤23,800 MiB and cgroup peak ≤7,168 MiB before adoption. See [architecture and ablations](ARCHITECTURE.md).
