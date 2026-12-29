<h1 align="center">Infernix · Qwen4 35B A3B on RTX PRO 4000 Blackwell&nbsp;SFF</h1>

<p align="center">
  <img src="assets/brand_badges.svg" alt="NVIDIA RTX PRO 4000 Blackwell SFF · Qwen4 35B A3B · 60W Cap · Vision">
</p>

<p align="center">
  SM 12.0a-optimized C++20/CUDA inference engine for <strong>Qwen4-35B-A3B</strong> (FastQ-RHT16 NVFP4 + DFlash2 + hybrid <code>libaio</code> SSD PLE + vision) on <strong>NVIDIA RTX PRO 4000 Blackwell SFF</strong> (432 GB/s GDDR7 ECC), running inside an offline, read-only, rootless Podman container under stock seccomp — with default-ON <code>GDN_CONTROL</code>, <strong>15 s cold boot</strong>, and verified <strong>zero cross-lane bleed</strong> at 2× 75K context.
</p>

<p align="center">
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#key-optimizations">Key Optimizations</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#license--attribution">License &amp; Attribution</a>
</p>

<p align="center">
  <img src="assets/kpi_cards.svg" alt="Qwen4 35B A3B on NVIDIA RTX PRO 4000 Blackwell SFF — Key Performance Highlights" width="100%">
</p>

<p align="center">
  <img src="assets/vs_stacks.svg" alt="Single-User Decode on RTX PRO 4000 Blackwell SFF (432 GB/s)" width="100%">
</p>

---

## Hardware & Power Cap Disclosure

> **Every benchmark below was measured strictly below stock power and boost limits** under a quiet compact-chassis profile:
> - **GPU & bandwidth:** NVIDIA RTX PRO 4000 Blackwell SFF — 24 GiB GDDR7 ECC (**432 GB/s**), capped to **60 W** TDP (vs 70 W stock, -14.3%) and **180–2,100 MHz** graphics clock (vs 3,090 MHz stock boost, -32.0%). Uncapped stock SFF cards will score higher.
> - **Runtime:** CUDA 13.3.1 (74 × `sm_120a` cubins, 0 PTX), rootless Podman under stock seccomp, `--read-only`, `--network=none`, 163,840-token NVFP4 KV pool across 2 lanes, **vision active by default (1.20 s)**, 38/38 offline tests & 4/4 live contract PASS.

---

## Benchmarks

### Same-Card Comparison (RTX PRO 4000 Blackwell SFF · 60W Cap)

| Task | This Engine | Stock Infernix | vs Stock |
| :--- | ---: | ---: | ---: |
| Prompt 4K | **5,916 tok/s** | 4,690 tok/s | **+26.1%** |
| Prompt 25K | **5,818 tok/s** | 4,589 tok/s | **+26.8%** |
| Prompt 51K | **5,663 tok/s** | 4,490 tok/s | **+26.1%** |
| Prompt 100K | **5,339 tok/s** | 4,410 tok/s | **+21.1%** |
| Decode (1 user) | **129.5 tok/s** | 127.0 tok/s | **+2.0%** |
| Decode Code | **233.8 tok/s** | 238.0 tok/s | -1.8% |
| Decode (2 users) | **185.5 tok/s** | 172.0 tok/s | **+7.8%** |
| Decode (2 users, server) | **535.9 tok/s** | 470.1 tok/s | **+14.0%** |
| 100K Context (1 user) | **129.7 tok/s** | 138.0 tok/s | -6.0% |
| 2× 75K Context (2 users) | **196.7 tok/s** | 176.0 tok/s | **+11.8%** |
| Vision (2 images) | **1.20 s** | — | Active |
| Cold Boot | **15 s** | 36 s | **-58%** |

<sub>*Host RAM: 5,588 MiB (vs 5,771 MiB stock). Verified zero cross-lane bleed at 2× 75K (5,229 tok/s prompt) · 644 async `libaio` calls (9,711 blocks) under stock seccomp · stack spills reduced 40 → 37.*</sub>

### Same-GPU Community Stacks (RTX PRO 4000 Blackwell SFF · 432 GB/s Only)

| Stack | Setup | Format | Decode | Notes |
| :--- | :--- | :--- | ---: | :--- |
| **This Engine (Code)** | 1× SFF (60W cap) | NVFP4 | **233.8 tok/s** | 5,916 tok/s prompt · 15 s boot |
| **This Engine (Prose)** | 1× SFF (60W cap) | NVFP4 | **129.5 tok/s** | 535.9 2-user · 1.20 s vision |
| [Basalt v0.7.3](https://github.com/jesdga95/basalt/blob/main/docs/community/runs/qwen4-35b-a3b/5339c0c6f121.json) | 1× SFF (70W stock) | NVFP4 | 310.1 tok/s | 165.1 prose · +17% power budget |
| [Basalt Sweep Avg](https://llamaperf.com/report/ad9c1ac8-bbc8-4438-8540-15817789eb0c) | 2× SFF (70W stock) | NVFP4 | 185.0 tok/s | 387 peak across sweep |
| [Strata](https://www.reddit.com/r/LocalLLM/comments/1yiqpkm/15_local_llm_setups_on_2_70_w_rtx_pro_4000_sff/) | 2× SFF (70W stock) | Mixed | 84.0 tok/s | 15-setup SFF benchmark |
| [llama.cpp](https://www.reddit.com/r/LocalLLM/comments/1yiqpkm/15_local_llm_setups_on_2_70_w_rtx_pro_4000_sff/) | 2× SFF (70W stock) | GGUF | 71.0 tok/s | 15-setup SFF benchmark |

<sub>*Strictly limited to verified **NVIDIA RTX PRO 4000 Blackwell SFF** (432 GB/s, 70 W stock) cards — Full-Height 672 GB/s / 140 W cards are excluded for a fair comparison. No verified public SFF Qwen4-35B-A3B benchmarks exist for `vLLM`, `SGLang`, `TensorRT-LLM`, or `ExLlamaV3` as of 2026-12-29.*</sub>

---

## Key Optimizations

- **Default-ON `GDN_CONTROL=1` & `GDN_CONTROL_PAIR=1`:** Fused Gated DeltaNet speculative control (`T=2..16`) enabled by default across solo and paired lanes, verified by SASS dependency gates with zero NaNs.
- **Two-Tile `ScorePair` QSA Specialization:** Compact 8-byte descriptor (down from 264 B) with single-compare job lookup and dense-pass clear skipping for bit-identical attention scores.
- **Burst-Safe Hybrid SSD PLE (`libaio`):** Routes large prompt scans (`>= 24` blocks) to the 16-thread `ReaderPool` while keeping warm decode reads on async `libaio` with bounded cooldown recovery under stock seccomp.
- **Zero Cross-Lane Bleed Audit (`bench/rtx_needle_audit.py`):** Verified 0 cross-lane bleed across solo and barrier-synchronized `2× 75K` dual-lane runs (196.7 tok/s).
- **Fast Startup & Clean Binary Hygiene:** 15 s cold boot (-58% vs stock), 5,588 MiB host RAM, 74 native `sm_120a` cubins (0 PTX), 2-image vision active (1.20 s), and 38/38 passing offline tests ([`ARCHITECTURE.md`](ARCHITECTURE.md) · [`VERIFY_RTX.md`](VERIFY_RTX.md)).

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

Run `./scripts/serve.sh start --dry-run` to inspect the Podman command, or see [`VERIFY_RTX.md`](VERIFY_RTX.md) for `bench/rtx_needle_audit.py`, perplexity checks, and `tests/run_offline.sh`.

---

## License & Attribution

- **Engine:** Derived from [**Wallawalla47/Infernix**](https://github.com/Wallawalla47/Infernix) and [**eugene-kamenev/Infernix-dgx-spark-gb10**](https://github.com/eugene-kamenev/Infernix-dgx-spark-gb10) (based on [**Neroued/ninfer**](https://github.com/Neroued/ninfer)).
- **Model Weights (not included):** [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) via [RadixArk](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) and [eugene-kamenev](https://huggingface.co/eugene-kamenev/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix) (`DFlash2` drafter [here](https://huggingface.co/eugene-kamenev/Qwen4-35B-A3B-Dflash2-Infernix)).
- **License & Mandatory Attribution:** **Apache License 2.0** ([`LICENSE`](LICENSE) · [`NOTICE`](NOTICE)) — **attribution required**: anyone using, modifying, or redistributing this work must retain `LICENSE` and `NOTICE` crediting **PwnPeter** and the upstream projects under Apache-2.0 Section 4(c)–(d).
