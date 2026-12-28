<p align="center">
  <img src="assets/logo.png" width="96" height="96" alt="Infernix SM120a emblem">
</p>

<h1 align="center">Infernix · Qwen4 35B A3B on RTX PRO 4000 Blackwell&nbsp;SFF</h1>

<p align="center">
  <img src="assets/brand_badges.svg" alt="NVIDIA RTX PRO 4000 Blackwell · Qwen4 35B A3B · SM 12.0a · 60W Cap · Vision" width="740">
</p>

<p align="center">
  SM 12.0a-optimized C++20/CUDA inference engine for <strong>Qwen4-35B-A3B</strong> (FastQ-RHT16 NVFP4 + DFlash2 + zero-stall SSD PLE + vision) running inside an offline, read-only, rootless Podman container under stock seccomp.
</p>

<p align="center">
  <a href="#real-silicon-benchmarks">Benchmarks</a> ·
  <a href="#whats-optimized">What's Optimized</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#license--attribution">License &amp; Attribution</a>
</p>

<p align="center">
  <img src="assets/kpi_cards.svg" alt="Qwen4 35B A3B on NVIDIA RTX PRO 4000 Blackwell SFF — Key Performance Highlights" width="100%">
</p>

<p align="center">
  <img src="assets/vs_stacks.svg" alt="Measured Throughput: This Engine (60W / 2.1 GHz) vs Stock Infernix and Same-GPU Community Stacks" width="100%">
</p>

---

## Hardware & Clock/Power Cap Disclosure

> **Every benchmark below was measured below stock TDP and boost frequency** under a quiet/cool thermal profile:
> - **Power cap:** `60 W` vs `70 W` stock SFF TDP (`-14.3%`, `nvidia-smi --power-limit=60`)
> - **Graphics clock cap:** `180–2,100 MHz` vs `3,090 MHz` stock max boost (`-32.0%`, `nvidia-smi --lock-gpu-clocks=180,2100 --mode=1`)
> - **Envelope:** `24,467 MiB` GDDR7 ECC (`9,001 MHz` mem), CUDA `13.3.1` (`74 × sm_120a` cubins, `0` PTX), rootless Podman **stock seccomp**, `--read-only`, `--network=none`, `163,840`-tok `nvfp4` KV pool across 2 lanes, **`--vision` active**. Uncapped `70 W / 3,090 MHz` cards will score even higher.

---

## Real-Silicon Benchmarks

Measured live on one card at the cap above. Stock is upstream Infernix `9891ac7`; ranges run from release to peak.

### Same-Hardware Head-to-Head (`RTX PRO 4000 Blackwell SFF`, `60 W / 2,100 MHz` cap)

| Benchmark | Stock Infernix | This Engine | Delta |
| :--- | ---: | ---: | ---: |
| Cold Prefill (4K) | 4,690 tok/s | **6,077–6,206 tok/s** | **+30–32%** |
| Cold Prefill (51.2K) | 4,490 tok/s | **5,834–6,019 tok/s** | **+30–34%** |
| Cold Prefill (100K) | 4,410 tok/s | **5,729–5,750 tok/s** | **+30%** |
| Decode C1 (Code) | 238.0 tok/s | **240.2–257.7 tok/s** | **+1–8%** |
| Decode C1 (Prose) | 127.0 tok/s | **133.3–139.0 tok/s** | **+5–9%** |
| Decode C1 (100K) | 138.0 tok/s | **150.8–157.7 tok/s** | **+9–14%** |
| Decode C2 (Short) | 172.0 tok/s | **194.1–201.4 tok/s** | **+13–17%** |
| Decode C2 (2×75K) | 176.0 tok/s | **201.9–204.2 tok/s** | **+15–16%** |
| 1M-Token Perplexity | 5.161 @ 835 tok/s | **5.158 @ 906 tok/s** | **-0.056% PPL** |
| SSD PLE Stalls | 68 | **0** | **Eliminated** |

<sub>*25.6K cold PP **5,960–6,142 tok/s** (+30–34%) · C2 server **563.6** short / **404.6** at 2×75K (**5,612–5,749** PP vs 4,320).*<br>
*1.17 s vision · 36/36 offline tests · peak 23,450 MiB VRAM / 5,844 MiB container RAM at 72.9 °C @ 60 W.*</sub>

### Same-GPU Community Stacks (`RTX PRO 4000 Blackwell SFF`)

| Stack | Hardware | C1 Decode | Source & Notes |
| :--- | :--- | ---: | :--- |
| **This Engine** | **1× 60 W cap** | **240.2–257.7 tok/s** | Measured (NVFP4 + DFlash2 · vision) |
| Basalt (NVFP4) | 2× 70 W | 185.0 avg (387 pk) | [llamaperf](https://llamaperf.com/report/ad9c1ac8-bbc8-4438-8540-15817789eb0c) · [Reddit](https://www.reddit.com/r/LocalLLM/comments/1yiqpkm/15_local_llm_setups_on_2_70_w_rtx_pro_4000_sff/) |
| TensorSharp | 1× 24 GiB | 181.8 DFlash2 | [llamaperf](https://llamaperf.com/gpu/rtx-pro-4000-blackwell) · 155.5 AR / 179.3 MTP |
| Strata | 2× 70 W | 84.0 tok/s | [llamaperf](https://llamaperf.com/report/ad9c1ac8-bbc8-4438-8540-15817789eb0c) |
| llama.cpp | 2× 70 W | 71.0 tok/s | [llamaperf](https://llamaperf.com/report/ad9c1ac8-bbc8-4438-8540-15817789eb0c) |
| vLLM / SGLang / TRT-LLM | 1× 24 GiB | *No SFF benchmark* | 575 W RTX 5090 reference only |

<sub>*Community results verified on 2026-12-28. Upstream 575 W RTX 5090 reference, tok/s: vLLM 299 / SGLang 255 vs Infernix 605.*</sub>

---

## What's Optimized

- **Zero-Stall SSD PLE Direct I/O (`68 → 0` stalls):** Latches the 16-thread positional `ReaderPool` under confirmed-lead/automatic pressure and keeps speculative PLE candidate prep CPU-hash-only, eliminating NVMe contention.
- **Deferred & Sparse-Packed Host Clock Cache:** Releases the GPU publication gate before host Clock replacement and packs first writes into per-slab prefixes (`866 MiB` host Clock, `6.29M` 2-way GPU PLE slots).
- **Fused Native `sm_120a` Prefill & Attention Kernels:** `QSA_QUERY` (single-pass BF16-rounded Hadamard query prep) and fused `GDN_DIRECT_GROUP` / `GDN_PREFILL` drive **`+30–34%` cold prefill** with `0` PTX and `0` new register spills.
- **Resident MoE Routing & Residual Fusion:** `ROUTER_SCORE`, `ROUTER_SCORE_PAIR`, and 4-stream `TAP_RMS` reduce launch and memory overhead across solo and paired decode lanes.
- **DFlash2 Speculative Overlap & Packed Pair Order:** `DRAFT_TAIL` overlap and switchable `SpecLayout` pair-order word (`INFERNIX_RTX_PAIR_ORDER=1`) push server C2 decode to **`563.6 tok/s`**.
- **Exact Quality & Safety Gates:** Passes `1,044,557`-token `perplexity-1m` (`-0.056%` vs `ORDERED_MOE=1` reference), `/v1/decide` `1e-16` parity, tool calling, reasoning, 2-image vision, and `36/36` offline host tests ([`ARCHITECTURE.md`](ARCHITECTURE.md) · [`VERIFY_RTX.md`](VERIFY_RTX.md)).

---

## Quick Start

Requires Linux `x86_64`, **rootless Podman** (`crun`), NVIDIA driver with **CUDA 13.3**, CDI (`nvidia-ctk cdi list`), local `O_DIRECT` SSD storage for weights, and `hf` CLI.

```bash
# 1. Verify tree, build SM 12.0a container, and download SHA-256-pinned weights (43.86 GB)
./scripts/build.sh --check && ./scripts/build.sh
INFERNIX_WEIGHTS=/path/to/ssd/weights ./scripts/weights.sh download

# 2. Start isolated server (stock seccomp, --read-only, --network=none) and query
INFERNIX_WEIGHTS=/path/to/ssd/weights ./scripts/serve.sh start
./scripts/serve.sh health
./scripts/serve.sh chat <<< '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Hello!"}],"max_tokens":32}'
./scripts/serve.sh stop
```

Run `./scripts/serve.sh start --dry-run` to inspect the exact Podman command, or see [`VERIFY_RTX.md`](VERIFY_RTX.md) to run `/usr/local/bin/infernix-perplexity` and `tests/run_offline.sh`.

---

## License & Attribution

- **Engine:** Derived from [**Wallawalla47/Infernix**](https://github.com/Wallawalla47/Infernix) and [**eugene-kamenev/Infernix-dgx-spark-gb10**](https://github.com/eugene-kamenev/Infernix-dgx-spark-gb10) (based on [**Neroued/ninfer**](https://github.com/Neroued/ninfer)).
- **Model Weights (not included):** [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) via [RadixArk](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) and [eugene-kamenev](https://huggingface.co/eugene-kamenev/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix) (`DFlash2` drafter [here](https://huggingface.co/eugene-kamenev/Qwen4-35B-A3B-Dflash2-Infernix)).
- **License & Mandatory Attribution:** **Apache License 2.0** ([`LICENSE`](LICENSE) · [`NOTICE`](NOTICE)) — **attribution required**: anyone using, modifying, or redistributing this work must retain `LICENSE` and `NOTICE` crediting **PwnPeter** and the upstream projects under Apache-2.0 Section 4(c)–(d).
