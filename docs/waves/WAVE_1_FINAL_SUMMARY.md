# Wave 1 status · 26 December 2026

**Offline candidate for the RTX PRO 4000 SFF. Live qualification remains open.** The source baseline is `8349564e`, the owner's `9891ac7` plus SSD patch. Product commit `6c658f95` built as `localhost/infernix-qwen4-astra:wave1`. The initial local release manifest is `sha256:85d00e44f563905111da1d70df991f0c019e10e6a13ff07ef50302cde195bd9f`. Rebuilding may change the manifest.

The [implementation](ARCHITECTURE.md) overlaps direct PLE reads with GPU work, bounds the hot set, reuses C2 anchors, fuses control uploads and captures DFlash2 transfers. It scopes prefill scratch, avoids unused intermediate outputs, adds per-slot graphs and a shorter QSA tile scan, and streams the original vision tower on demand. The target math, artifact choices, NVFP4 KV and expert activation policy remain the production choices. No model files were opened or modified. Timing-based draft adaptation stays off pending measurement.

## Evidence

- Fedora x86-64, rootless Podman, CUDA 13.3.1, driver 620.73.04, 70-SM RTX PRO 4000 SFF at its existing 60 W limit. Both linked products contained 74 native `sm_120a` cubins. The [offline gate](tests/run_offline.sh) requires 32 host and 11 CUDA tests with zero skips, plus syntax, image and executable checks.
- Synthetic 1,536-column H=2,048 resource query with NVFP4 KV and 163,840 context gave **589,203,200 → 342,200,832 bytes** for the forward arena, saving 247,002,368 bytes. Actual peak memory also includes weights, cache, graphs, driver and media leases.
- In the synthetic duplicate gather, 4,084 rows needed 1,021 direct block reads. Reversing the same rows needed zero additional reads with the hot set and 1,021 without it. Both direct backends were checked byte for byte. Real cache hit rates are unknown.
- Development checks caught stale build objects, a deleted comparison, fixture type and link errors, a CUDA link placeholder selected at runtime, and the seed scorer's incompatible automatic residency. These were corrected. The stock seccomp profile denied ring setup. [Verification](VERIFY_RTX.md) specifies the narrow opt-in profile and the AIO control. The local toolkit's Python environment lacked NumPy. No modeled timing or occupancy claims are used.

## Remaining live gates

| Workload | Owner baseline | Target | Candidate |
|---|---:|---:|---|
| Cold 4K prefill | 4,838.4 | 5,800–6,800+ tok/s | Unmeasured, also test 25.6K and 51.2K |
| C1 prose / code | 125.6 / 231.9 | 150–175+ / 265–310+ tok/s | Unmeasured |
| C2 aggregate wall rate | 169.8 | 260–340+ tok/s | Unmeasured |
| 100K C1 prefill / decode | Open | ≥4,500 / 100–140+ tok/s | Unmeasured |
| 2 × 80K aggregate prefill / decode | Open | ≥4,200 / 180–250+ tok/s | Unmeasured |
| Peak VRAM | 23,630 MiB | ≤23,000 preferred, ≤23,800 required | Unmeasured |
| PPL change | Reference | ≤+0.15% goal, +0.5% hard limit | Unmeasured |

The recipe labels its historical run `c6065921`. Remeasure the actual seed. C1 uses engine decode counters while C2 includes prompt processing and client overhead. The paired route is enabled in the synthetic FastQ profile. The reported difference alone cannot establish serialization or a fix.

Before promotion require zero OOMs within 7,168 MiB RAM, full context and vision, exact greedy, math, tools and decision parity, all reasoning settings and 100% needle recall. Check cold vision latency, graph capture cost, blocking wakeups, sustained power and per-lane progress. The upstream NemoChonk pool and head changes were excluded after source review. No live throughput or quality improvement is claimed.
