# Astra Wave 10 · final offline release

**28 December 2026 · Qwen4 35B A3B NVFP4-FastQ-RHT16 · MS-S1 Max, RTX PRO 4000 Blackwell SFF, SM 12.0a, 24,467 MiB GDDR7 ECC, 60 W**

**The default generation reader stays on the 16-worker pool.** A predicted draft can compute row IDs but cannot submit a read. Gated demand releases the GPU before host Clock admission. GDN control remains opt-in. The installed server and scorer passed inspection and all **36 host tests passed with zero skips**.

No GPU was queried, no server was started and no production artifact was opened, converted or replaced. The Wave 10 live decision is open. **[M]** identifies historical live results from the Wave 1–9 live benchmark leaderboards and matched comparisons. **[offline]** identifies compilation, ELF inspection and host tests. **[E]** identifies Wave 10 objectives, with no measured Wave 10 GPU rate, latency or memory peak.

## Delivered package

| Item | Verified value [offline] |
|---|---|
| Branch and starting checkpoint | `wave10-astra` from `7baa4c5a36c4fc85f2a40b8a048352d45503b2cc` |
| PLE change / pair control / package gates | `0d44679c` / `9ab66715` / `592a1116` |
| Last product source revision and OCI revision | `9ab66715883a70bb1ae78b8ed87506c9bfac027b` |
| Local tag | `localhost/infernix-qwen4-astra:wave10` |
| Verified full pin | `localhost/infernix-qwen4-astra@sha256:52c4a4d901c7628fcabe352f93aa64a9a6e8b9a04aa0b4010fb0d2d1a6e0ab7e` |
| Local image ID | `ad0e2bb38c2fcf297fa03d1a1e96de0a6fffac7ef59ddede3fe389003c38d21c` |
| `/usr/local/bin/infernix-serve` SHA-256 | `d64b08a466da99ca4b68be8f05fc2546bc88b1562571d6ea51dc0939419953a6` |
| `/usr/local/bin/infernix-perplexity` SHA-256 | `e5f46069c45b6a7842444ac924645595635cb2e2fb551ac00bba3a8da0e9661f` |

The product stamp tracks sources, build configuration and third-party code. The packaging and documentation commits follow it. The server embeds the product revision with `-astra-wave10`. A further string check found no such literal in the scorer. Its main file includes the generated header but does not use the macro. Both executables were identified by comparing installed and inspected SHA-256 values.

The immutable records are `docs/waves/WAVE_10_FINAL_SUMMARY.md` and `docs/waves/WAVE_10_ARCHITECTURE.md`. Their root mirrors are `FINAL_SUMMARY.md` and `ARCHITECTURE.md`. Earlier wave records remain intact. `VERIFY_RTX.md` separates offline reproduction from the owner's live procedure.

## Pourquoi

[M] Astra W9 booted with zero NaNs and reached **157.65 tok/s with the 100K needle found**. But its short prose average fell to 94.33 tok/s, paired long generation reached only 127.87 tok/s with 0/2 needles, and RAM exceeded the final limit by 55.3 MiB. The following numbers isolate the bad I/O intervals.

| W9 observation [M] | Attributed reader time | Mean GPU gate wait | Cumulative automatic AIO stalls |
|---|---:|---:|---:|
| Astra request 11, prose-clock | 2,241.73 ms | 10,357 µs over 199 waits | 16 |
| Astra request 12 | 1,373.61 ms | 11,915 µs | — |
| Astra request 19, 100K | 211.15 ms | — | — |
| Astra request 20, paired long | 1,656.59 ms | 13,960 µs | — |
| Astra request 21, paired long | 2,048.28 ms | 12,888 µs | 68 |
| Opus W9 prose-clock | 185.97 ms | 595 µs | 0 reported |

[M] The W7 Astra cold reader comparison reported 198 ms and 715 µs without these stalls. The owner’s Wave 9 report points to cold btrfs metadata and competing submissions. The W9 source confirms that the hybrid reader could retry AIO after 64 eligible groups and that speculative work used real storage. A volume counter accumulates across requests, issuers and hints. Its value cannot assign every wait to a specific syscall. Candidates were solo-only. Neither the paired recall failure nor the entire vision delay can be attributed to candidates from these totals. The local shared context supplied the leaderboard. The underlying Wave 9 request traces were unavailable.

## Comment

1. **Keep the selected reader.** Installing the confirmed-lead reader selects pooled issue across the volume, including C2. In automatic modes a slow startup probe, failed or incomplete metadata pass, or slow monitored AIO group also selects the pool until close. Single pages are covered. Startup cancels unfinished walks and joins before serving. Explicit issuer overrides remain available.
2. **Remove speculative disk traffic.** A high-confidence leftover suffix can prepare one CPU hash after the gate. The next actual selector must match the complete padded trigram. A miss recomputes from real history. Both paths recheck current coverage and coalesce confirmed pages with anchors and remaining demand. No candidate can own an SSD worker, a ring, a device tag or a vision read slot.
3. **Retain deferred Clock admission.** Staging and publication precede replacement work. A sparse Clock now packs first writes into per-slab prefixes. The four-way victim policy, 832 MiB host payload, 768 MiB GPU payload and 4,096 MiB host prefix budget remain in place.
4. **Preserve the device path.** `QSA_QUERY`, `ROUTER_SCORE`, `ROUTER_SCORE_PAIR`, `GDN_DIRECT_GROUP`, `GDN_PREFILL`, `TAP_RMS` and the SpecLayout order word remain enabled on eligible SSD calls. `INFERNIX_RTX_PAIR_ORDER=0` independently exercises a full selector-row exchange. Both GDN control switches default to zero.

The tradeoffs matter. The latch can forgo fast warm AIO and increase CPU activity. An outstanding metadata syscall can extend startup. Removing candidate reads gives up the pre-selector disk overlap that might have helped 100K. Sparse packing adds an indexed load and increases the fully populated memory plan. The optional pair control adds nine ordered device copies on a guarded reversal. Neither that control nor its timing has been qualified on hardware.

## Garde-fous

### Evidence and limits

[offline] On Fedora x86-64, `BUILD_JOBS=8 ./build_fedora.sh` used the configured Ninja tree and pinned CUDA 13.3.1 images with NVCC 13.3.73. `BUILD_JOBS=8 ./tests/run_offline.sh` required 36/36 host passes, zero failures and zero skipped, disabled or unrun cases. Rootless Podman used stock seccomp, `--network=none` and `--pull=never`. Offline test containers had read-only roots, no CDI devices, no internal or published port and no weights. The driver DSO was bound read-only for host linkage and CLI help. The toolchain image supplied the x86-64 JPEG library. No dependencies were installed on the host.

The initial focused compilation warned that a forced issuer could reach a feedback counter with no backing state. The completion guard now explicitly rejects calls without automatic feedback. The focused rebuilds and package checks completed without that warning.

| Check [offline] | Outcome and scope |
|---|---|
| Reader policy | Exact threshold and singleton cases, 8,192 later dispatches, late healthy completion, startup failure and forced 0/8/16 issue. The real 130-round fixture held 16 simultaneous `pread` calls, then verified 5,135 distinct page reads, zero AIO groups, anchor reuse, shared-page exclusion, bytes and post-gate admission. |
| Candidate and Clock | Trigram changes including EOS, invalid predictions, committed and pending GPU coverage, failed and displaced reads, stale tickets, full and partial slabs, scans and replacement. Two synthetic 75K histories cover both physical orders. |
| Process peak RSS | In the full run, way-major **238,512 KiB** versus packed **72,140 KiB**. Fresh processes used 6,815,744 slots, 262,154 requests for 262,144 distinct 128-byte rows and 8,196 reads each. The fixture checks bytes and requires at least 64 MiB less peak RSS. All four runs passed. Way-major ranged from 238,512 to 240,100 KiB, packed from 72,140 to 73,516 KiB. These process peaks exclude the model, graph capture and serving workload. |
| Capacity cost | At full occupation the Clock plan increases from 853.125 to 866.17578125 MiB. The additional 13 MiB of positions and 52 KiB of cursors are charged even for a sparse working set. |
| Both linked and installed products | Each contains exactly 74 `sm_120a` cubins, 0 PTX and 0 other architectures. The W9 and W10 `.nv_fatbin` sections in both tools have SHA-256 `e4942bea04fcb06756d4a3710cd1db009b7a37ddccdceec92cf3dc70ae69ad60`. |
| Stack and GDN | Both resource dumps match their W9 predecessors byte for byte. Each has 11,902 entries, 11,562 distinct symbols, 148 with nonzero STACK, zero with nonzero LOCAL and **40 inherited exceptions** to the unchanged project allowance. Zero new or increased STACK/LOCAL. Linked skinny T=2–8 activation loads follow their path's dependency wait. No device replay ran. |
| Profile and API | Host parsing, scoring residency, draft and pair controls, schema cases including decide, and synthetic vision files passed. Help and shared-library resolution passed for both installed binaries. Full PPL, response parity, image latency and model execution remain unmeasured. |

### Final live comparison

[M] The Wave 9 leaderboard covers 28 December 2026, 09:03–09:16 CET, with Astra first and Opus second. Storage warmth and clocks differed. The columns describe whole arms. They cannot establish a causal speedup for an individual switch. Rates are tokens/s. [E] targets give the acceptance criteria for a future run.

| Workload | Astra W9 [M] | Opus W9 [M] | Astra W10 target [E] |
|---|---:|---:|---|
| 4K / 25.6K / 51.2K prefill | 6,129.4 / 6,009.9 / 5,860.8 | 5,882.1 / 5,802.0 / 5,823.9 | ≥6,250 / ≥6,150 / ≥6,050 |
| Short C1 prose / code averages | 94.33 / 202.92 | 130.38 / 245.18 | ≥145, aim 150 / ≥265 |
| Prose clock / camping | 86.21 / 102.45 | 138.22 / 122.53 | Report both |
| Short C2 wall / server aggregate | 191.66 / 513.06 | 181.53 / 525.35 | ≥205, aim 218 / ≥565 |
| 100K C1 prefill / generation / needle | 5,737.6 / 157.65 / True | 5,510.3 / 131.25 / True | Report prefill, ≥157 and True, defend 157.65 |
| 2×75K prefill / wall generation / needles | 5,663.9 / 127.87 / 0 of 2 | 5,389.9 / 184.19 / 1 of 2 | Report prefill, ≥210 and 2 of 2 |
| Ready / two-image latency | 21 s / 2.43 s | 15 s / 1.10 s | Warm ≤16 s / ≤1.00 s |
| Peak VRAM / container RAM in MiB | 23,450 / 6,005.3 | 23,450 / 6,105.4 | ≤23,550 / ≤5,950, goal ≤5,850 |
| Peak temperature / median SM frequency | 71.9 °C / 952 MHz | 77.2 °C / 930 MHz | Match storage state, clocks and temperature at 60 W |

For the live decision, compare W10 to the pinned W9 Astra image, with W9 Opus as a separate reference. Alternate order, match cold and warmed conditions separately, preserve useful work and report both short prompts per category, paired repetitions, ranges, failed arms and worst changes. Separate wall and summed server rates. Collect AIO and pool counts, reader time, actual gate wait, accepted/offered drafts and lane finish times. A zero AIO count alone cannot show that storage became faster.

[E] Keep exact production artifacts and zero draft expert pruning. Require finite warmup and logits, `/v1/decide` parity at `1e-16`, tools, reasoning and vision. Require full-corpus token-weighted PPL change ≤+0.15% against the matching `9891ac7` reference. Check the 100K marker and both 75K markers independently, recording own and foreign presence per lane. A missing own marker alone can fail the aggregate isolation flag. No live gate is waived by the offline suite.

## Wave 1 → Wave 10

Each historical row uses that wave's Astra entry under the stock profile where available. Values are [M] tok/s, with recall beside 100K generation. A dash means no corresponding result. Different thermals, arm order, storage and prompt conditions preclude a controlled trend. The W10 row is [E] only.

| Wave | Main change or failure | 4K PP | C1 prose / code | C2 wall | 100K TG / found |
|---|---|---:|---:|---:|---|
| 1 [M] | Direct storage baseline under stock seccomp | 5,278.0 | 116.6 / 216.6 | 161.1 | — |
| 2 [M] | GPU and host hot rows, paired lane policy | 6,001.2 | 131.3 / 243.8 | 187.4 | 147.5 / yes |
| 3 [M] | Packed verification improved density but short acceptance fell to 49.6% | 6,062.7 | 116.30 / 222.70 | 168.74 | 128.68 / no |
| 4 [M] | Fresh confidence, per-lane pricing and early anchors | 6,100.0 | 131.3 / 247.8 | 195.3 | 140.4 / no |
| 5 [M] | Split reads, direct laws and reduced spills, smaller host tier | 6,131.6 | 134.37 / 257.74 | 184.2 | 135.98 / yes |
| 6 [M] | Sparse Clock, protected sets and cross-round anchors, slow cold bursts | 6,151.8 | 111.8 / 217.7 | 187.65 | 133.8 / no |
| 7 [M] | Parallel readers, SpecLayout, GDN prefill and taps. Paired long reached 204.23 with 2/2 | 6,205.6 | 134.09 / 245.90 | 201.44 | 147.42 / no |
| 8 [M] | GDN control enabled, warmup failed with non-finite logits | — | — | — | — |
| 9 [M] | Safe GDN default, deferred Clock, hybrid retries and speculative I/O | 6,129.4 | 94.33 / 202.92 | 191.66 | 157.65 / yes |
| 10 [E] | Persistent pool selection, CPU-only prediction and compact first admission | ≥6,250 | ≥145 / ≥265 | ≥205 | ≥157 / yes |

## Transférabilité

**GB10 SM121a.** Reuse exact tags, admission ordering, lane ownership and the dependency checks. Prefer resident or mapped rows and device-resident experts where 128 GiB unified memory permits. Size work for 48 SMs and remeasure threading on the 20 heterogeneous Grace cores. The RTX pool width and timing threshold do not set GB10 policy.

**Strix Halo gfx1151.** Carry over the history and replacement tests, sparse first writes and first-consumer accounting where measurements justify them. Re-evaluate the value of duplicate caches on shared LPDDR5X. Validate native HIP dependencies, wave32 reductions, packed data formats and CPU–GPU contention separately. This package supplies no gfx1151 binary or performance result.
