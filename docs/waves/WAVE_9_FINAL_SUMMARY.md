# Astra Wave 9 · offline release record

**28 December 2026 · Qwen4 35B A3B NVFP4-FastQ-RHT16 · MS-S1 Max, RTX PRO 4000 Blackwell SFF, SM120a, 24,467 MiB ECC GDDR7, 60 W.**

**Built and checked offline.** The joint GDN input grid is repaired and **off by default**. The three other bisected CUDA routes remain on. Deferred Clock admission and hybrid direct I/O now work with the existing early reads. All 35 host tests passed. No GPU was queried, no server started and no artifact mounted or regenerated. READY, retrieval, model accuracy, throughput, power and live memory peaks are open.

[M] means historical live evidence from the Wave 8 live benchmark leaderboard and archived results. [offline] covers this build, binary inspection and host execution. [E] marks objectives or static estimates. No [E] entry is a measured Wave 9 GPU result.

## Deliverable

| Item | Identity |
|---|---|
| Branch and Wave 8 starting point | `wave9-astra` from `aed039fb` |
| Product revision and OCI revision label | `f44e6ba750f0a522712c5a33a91e6d252192622d` |
| Local tag | `localhost/infernix-qwen4-astra:wave9` |
| Verified full pin | `localhost/infernix-qwen4-astra@sha256:2c285af0b59b10ae898ec08d36176029673216a2a1567ebe94e663499fbfdd60` |
| Immutable image ID | `4500c599e958390bf94744fb15e3a41a616e8e1396f364001308fca8cb7e2190` |
| `infernix-serve` SHA-256 | `7b3e460d7159ef268dddd8d9c03392b6b4fa92fc6c68548af3160d8eff87b337` |
| `infernix-perplexity` SHA-256 | `beeb00486140d16426b6eddf7ac5abe2c15ae157c6470b2b6fc56e6bd082606b` |

The manifest and immutable ID were checked with rootless Podman. Later test and documentation commits do not enter the product revision. `docs/waves/WAVE_9_ARCHITECTURE.md` details the implementation, evidence and switches. The root mirrors are `FINAL_SUMMARY.md` and `ARCHITECTURE.md`. `VERIFY_RTX.md` contains the offline reproduction and a separate procedure for an authorized live window. Wave 2–8 records are unchanged.

## Pourquoi

[M] Astra Wave 8 `5842c80f` loaded in 13.3 s and failed warmup with non-finite logits after 126 ms in the initial comparison. The later isolated failure took 141 ms. The two runs are distinct.

| Astra W8 bisect arm [M] | Warmup [M] |
|---|---|
| Four candidate routes disabled | READY, 582 ms |
| Only router score and its pair extension | READY, 577 ms |
| Only QSA query preparation | READY, 537 ms |
| Only GDN control and its pair extension | **Non-finite logits, 141 ms** |
| Only GDN direct output grouping | READY, 563 ms |

[M] The reader, metadata walk (163.5 ms in the all-off arm), lead, candidate, split AIO, draft tail and stable pricing were active in the successful control. The QSA arm took 45 ms less than the control in this bisect. These arms establish individual startup outcomes. They do not measure throughput or prove that the three successful switches work together.

### Whole-package baselines

[M] Both completed arms used the pinned profile. Short C1 rates are arithmetic means of the two indicated 384-token cases per category. Acceptance is the leaderboard's short C1 aggregate across prose and code. Short C2 entries show the two repetitions and the reported mean. Rates are tokens/s. The thermal and storage histories were different.

| Wave 8 live comparison [M] | Warm Astra W7 control `b4c69233` | Opus W8 `6d46017d` |
|---|---:|---:|
| Peak temperature / median SM clock | 75.6 °C / 937 MHz | 69.2 °C / 967 MHz |
| Ready / two-image vision | 27 s / 0.98 s | 15 s / 0.96 s |
| Peak VRAM / container RAM in MiB | 23,450 / 5,766.9 | 23,450 / 5,903.2 |
| Cold prefill 4K / 25.6K / 51.2K | 5,894.3 / 5,825.8 / 5,837.8 | 6,194.2 / 6,085.3 / 5,946.9 |
| C1 clock / camping → prose | 135.75 / 129.10 → 132.43 | 141.52 / 136.42 → **138.97** |
| C1 timetable / geometry → code | 211.93 / 276.80 → 244.36 | 219.10 / 280.24 → **249.67** |
| Short C1 draft acceptance | 61.74% | 63.66% |
| Short C2 wall | 200.68 / 184.18 → 192.43 | 183.40 / 196.02 → 189.71 |
| Short C2 server | 553.34 / 521.47 → 537.40 | 546.66 / 500.59 → 523.62 |
| 100K prefill / generation / recall | 5,582.3 / 139.59 / found | 5,697.1 / 140.75 / missed |
| 2×75K prefill / wall / server / recall | 5,479.1 / 199.31 / 398.64 / 1 of 2 | 5,748.5 / 203.40 / 403.55 / 0 of 2 |

[M] Opus led both C1 categories and long prefill. It also used more host memory, lost the first short C2 wall repetition and both server repetitions, and missed all three long markers. Both arms passed the reported decide, tools, reasoning and vision checks. These are whole-package observations. They cannot isolate the reader's effect. Long C2 reports aggregate prompt tokens divided by the larger time to first token, then output divided by wall time minus that delay. Short C2 uses the whole wall interval. Server rates sum the individual rates.

## Comment

1. **Fix the ordering defect and contain the risk.** [offline] The small control grid used an explicit read-only activation load during a programmatic CUDA Graph dependency. Its CTAs branch past the rotation wait. In both archived Wave 8 products, 14 vector reads at T=4 and 15 at each T=5–8 preceded the control path's own wait. The source-level pointer barrier did not prevent ptxas from moving them. This can consume stale or non-finite activations. The repaired joint grid requests coherent cached reads. All 8T activation vectors now follow the correct wait at each T=2–8. The T=9–16 MMA path already waits before both branches. The live bisect did not distinguish those widths, and no trace identifies the first bad value.
2. **Keep the stable route available by default.** `INFERNIX_RTX_GDN_CONTROL=0` and `INFERNIX_RTX_GDN_CONTROL_PAIR=0` select separate projections. Enabling only the main switch admits T=2–8. Both must be enabled for T=9–16. T=1 and T>16 bypass the experiment. `QSA_QUERY`, `ROUTER_SCORE`, `ROUTER_SCORE_PAIR`, `GDN_DIRECT_GROUP`, `GDN_PREFILL`, `TAP_RMS` and the packed pair order word remain active where eligible. No new CUDA fusion was accepted without the required device qualification.
3. **Publish ready data first.** Adapted Opus `f3422592` and `6d46017d`. `INFERNIX_RTX_PLE_DEFER_ADMIT=1` moves host Clock insertion after publication on gated directory reads. The same reader consumes a single-use ticket before any prediction or buffer reuse. Errors before release fail the demand. Optional admission failures after release are counted. The measured I/O price still includes admission. There is no new payload ring or permanent worker.
4. **Choose I/O per group.** `INFERNIX_RTX_PLE_HYBRID=1` uses one warm AIO issuer for 2–63 distinct blocks and the shared 16-worker pool during metadata warming or for larger batches. A stall above 300 µs plus 40 µs per page redirects the next 64 eligible groups. This applies independently to anchors, leads, candidate reads and uncovered demand. `PLE_WARM`, `PLE_LEAD`, `PLE_CANDIDATE`, prompt lookahead, rank correction and stable solo pricing remain on. Disabling hybrid restores automatic split AIO. The two new switches can be ablated independently. Predictions can add unused reads and backoff can persist after a transient stall.

## Garde-fous

### Evidence and limits

[offline] Fedora 44 x86-64, rootless Podman, pinned CUDA 13.3.1 images with nvcc 13.3.73. `BUILD_JOBS=8 ./build_fedora.sh` and `BUILD_JOBS=8 tests/run_offline.sh` succeeded with local manifests, `--network=none` and `--pull=never`. Offline test containers used stock seccomp, read-only roots, no GPU devices, CDI, model data or ports. Both packaged tools matched the checked binaries byte for byte, resolved libraries and exited via help. Private logs include inventories, mounts, publication checks and cleanup. The superseded untagged Wave 9 image was removed by its immutable ID. The requested image, shared inputs and rollback images were retained.

* **35 host tests, 0 failed, 0 skipped.** These include the serving profile and schemas, stock Linux AIO, real direct-read bytes, retained groups, short reads, scan protection, stall and admission boundaries, paired histories, KV addresses, GDN state views and every T=1–16 arithmetic shape. The CPU simulator compares complete BF16 controls with FP64 dots and signed RHT16 with a Walsh matrix. It checks poisoned shared tiles, zero-fill, gate values and unique writes. It cannot certify GPU scheduling or every possible floating-point input.
* **Both products individually.** Each has 74 native `sm_120a` cubins, zero PTX and zero other architectures. The in-tree CKT resource parser and stack checker matched all 11,562 normalized entries per product to the Wave 8 baseline. Each has 148 existing nonzero STACK entries, zero LOCAL and **40 inherited over the unchanged allowance**, with zero new or increased stack or local bytes. The absolute allowance is still exceeded. The requested one-way ratchet passes.
* **Exact linked symbols.** The 27 inspected per binary cover four sparse finalizers, four GDN packers, seven skinny controls, the control MMA, two parent projections, two router kernels, query preparation and six split attention kernels. All have nonempty SASS and zero STACK, LOCAL, LDL and STL. No full binary instruction dump or device profiling was used.
* **Resource tradeoff.** The only register changes found were T=5, 6, 7 and 8 of the opt-in grid, respectively 143→147, 145→144, 148→149 and 151→149. [E] CKT models 7→6 blocks/SM at T=5 and 6→7 at T=6. The other widths retain their modeled count. The minimum over the 27 inspected kernels is four blocks/SM. Static capacity does not establish active residency or elapsed time.
* **Device oracles compiled only.** `astra_ple` includes the changed-input, poisoned RMSNorm-to-GDN graph, independent dot and parent checks, router dispatch, query preparation, recurrent and speculative checks. Neither these device cases nor real checkpoints ran. The safe default stays in place even after the static repair.

### Paired needles

[M] The archived `measure_c2_long` driver defines a passing lane as its own marker present and the other absent. It reports `no_cross_lane_bleed` as the conjunction of two passes. Thus 1/2 and 0/2 both force false, even with no foreign marker. Both arms processed 72,929 prompt tokens per lane and returned 1,024 tokens total. The aggregate files cannot recover four independent marker-presence bits.

[offline] The audit traces the physical permutation through selector laws, KV table rows, PLE hashing, GDN records, commit counts and logical publication. Host tests use two synthetic 75K histories, both orders, uneven widths, EOS padding and shared prefixes. Real KV address helpers use disjoint interleaved pages, and real FP16/FP32 state views retain per-slot sentinels. No alias appeared in that coverage. Device allocation, copy-on-write, graph replay, numerical divergence and actual recall are unresolved. The next comparison needs both markers scored separately per lane, solo and swapped pairs, fresh and reused prefixes, stop reasons and first differing indices.

### Open live acceptance

[E] Targets at matched sustained 70–75 °C and 60 W are **145–150 tok/s C1 prose** (clock ≥148 and camping ≥142), **260–270 C1 code**, and **210–220 short C2 wall with ≥570 server**. These are goals. There is no offline basis for a throughput or joules/token prediction. Alternate matched arms against the warm Astra control and Opus Wave 8, recording every repetition, completion and failure with identical inputs, output budgets, cache state, sampling and artifact identities.

Require READY without non-finite logits, boot ≤16 s, vision ≤1.00 s, peak VRAM ≤23,550 MiB, cgroup peak ≤5,950 MiB with the [M] 5,766.9 MiB control as the retention goal, 100K recall and both 75K markers with zero foreign matches. Require bit-identical `/v1/decide` choices and probabilities checked at 1e-16 resolution, tools, reasoning, streams and exact full-corpus PPL drift ≤+0.15% against production. Keep `INFERNIX_DRAFT_EXPERT_PRUNE=0` and the pinned artifacts unchanged. No live gate is certified here.

## Transférabilité

On **GB10 SM121a**, keep 48-SM scheduling, FP32 accumulation and the resident or zero-staging UMA path where it fits. Recheck generated dependency ordering and retune CPU work for the heterogeneous Grace cores. On **Strix Halo gfx1151**, preserve valid-lane masks, exact row identity and publication order. Rebuild the wave, LDS and WMMA mapping and measure CPU contention for shared memory bandwidth. Neither device inherits RTX timing, SSD cutovers or occupancy estimates.
