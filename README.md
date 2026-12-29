<p align="center">
  <img src="assets/logo.png" width="96" height="96" alt="Infernix SM120a emblem">
</p>

<h1 align="center">Infernix · Qwen4 35B A3B on RTX PRO 4000 Blackwell&nbsp;SFF</h1>

<p align="center">
  <img src="assets/brand_badges.svg" alt="NVIDIA RTX PRO 4000 Blackwell · Qwen4 35B A3B · SM 12.0a · 60W Cap · Vision" width="740">
</p>

<p align="center">
  SM 12.0a-optimized C++20/CUDA inference engine for <strong>Qwen4-35B-A3B</strong> (FastQ-RHT16 NVFP4 + DFlash2 + hybrid <code>libaio</code> SSD PLE + vision) on <strong>RTX PRO 4000 Blackwell SFF</strong> (<code>432 GB/s</code> GDDR7 ECC, <code>70 W</code> stock capped to <code>60 W</code>), running inside an offline, read-only, rootless Podman container under stock seccomp — with default-ON <code>GDN_CONTROL</code>, <strong><code>15 s</code> cold boot</strong>, and verified <strong><code>0</code> cross-lane bleed</strong> at <code>2×75K</code>.
</p>

<p align="center">
  <a href="#real-silicon-benchmarks">Benchmarks</a> ·
  <a href="#whats-new-in-v11">What's New in v1.1</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#license--attribution">License &amp; Attribution</a>
</p>

<p align="center">
  <img src="assets/kpi_cards.svg" alt="Qwen4 35B A3B on NVIDIA RTX PRO 4000 Blackwell SFF (432 GB/s) — v1.1 Key Performance Highlights" width="100%">
</p>

<p align="center">
  <img src="assets/vs_stacks.svg" alt="Measured Throughput v1.1: This Engine (60W cap) vs Stock Infernix and RTX PRO 4000 Blackwell SFF (432 GB/s) Community Stacks" width="100%">
</p>

---

## Hardware & Clock/Power Cap Disclosure

> **Every benchmark below was measured strictly below stock TDP and boost frequency** under a quiet compact-chassis thermal profile:
> - **GPU & memory bandwidth:** **NVIDIA RTX PRO 4000 Blackwell SFF Edition** — `24,467 MiB` (`24 GiB`), **`432 GB/s` GDDR7 ECC** (`9,001 MHz` mem), **`70 W` stock TDP (capped to `60 W`, `-14.3%`)** via `nvidia-smi --power-limit=60` *(all comparisons below strictly cover `RTX PRO 4000 Blackwell SFF` `432 GB/s` cards only, excluding the Full-Height `672 GB/s / 140 W` variant)*.
> - **Graphics clock cap & live thermal clock:** `180–2,100 MHz` lock vs `3,090 MHz` stock max boost (`-32.0%`, `nvidia-smi --lock-gpu-clocks=180,2100 --mode=1`). Under sustained `60 W` warm-chassis load, `v1.1` settled at **`900 MHz` median SM clock**, so **both raw `tok/s` and clock-normalized `tok/s per GHz`** are reported below.
> - **Runtime envelope:** CUDA `13.3.1` (`74 × sm_120a` cubins, `0` PTX), rootless Podman **stock seccomp**, `--read-only`, `--network=none`, `163,840`-tok `nvfp4` KV pool across 2 lanes, **`--vision` active (`1.20 s`)**. Uncapped `70 W / 3,090 MHz` SFF cards will score significantly higher.

---

## Real-Silicon Benchmarks

All `This Engine v1.1` figures below were measured live on one `60 W`-capped SFF card (`432 GB/s`, `900 MHz` median SM clock; `38/38` offline host tests, `4/4` live contract PASS; `v1.1.1` carries the exact `v1.1.0` engine build and measurements with strict SFF-only community charts).

### Same-Hardware Head-to-Head (`RTX PRO 4000 Blackwell SFF`, `432 GB/s`, `60 W / 2,100 MHz` cap)

| Benchmark | Stock Infernix | v1.1 Raw | v1.1 per GHz | Delta |
| :--- | ---: | ---: | ---: | ---: |
| Cold Prefill (4K) | 4,690 tok/s | **5,915.9 tok/s** | **6,573 /GHz** | **+26.1% raw** |
| Cold Prefill (25.6K) | 4,589 tok/s | **5,818.4 tok/s** | **6,465 /GHz** | **+26.8% raw** |
| Cold Prefill (51.2K) | 4,490 tok/s | **5,663.2 tok/s** | **6,292 /GHz** | **+26.1% raw** |
| Cold Prefill (100K C1) | 4,410 tok/s | **5,339.0 tok/s** | **5,932 /GHz** | **+21.1% raw** |
| Decode C1 (Short Prose) | 127.0 tok/s | **129.5 tok/s** | **143.9 /GHz** | **+2.1% /GHz** |
| Decode C1 (Short Code) | 238.0 tok/s | **233.8 tok/s** | **259.7 /GHz** | **+2.2% /GHz** |
| Decode C2 (Short Wall) | 172.0 tok/s | **185.5 tok/s** | **206.1 /GHz** | **+7.8% raw** |
| Decode C2 (Short Server) | 470.1 tok/s | **535.9 tok/s** | **595.4 /GHz** | **+14.0% raw** |
| Decode C1 (100K) | 138.0 tok/s | **129.7 tok/s** | **144.1 /GHz** | **4/4 PASS** |
| Decode C2 (2×75K, 0 bleed) | 176.0 tok/s | **196.7 tok/s** | **218.5 /GHz** | **+11.8% raw** |
| Cold Boot / Host RAM | 36 s / 5.77 GiB | **15 s / 5,588 MiB** | — | **-53% boot** |

<sub>*Per-GHz deltas compare `v1.1` (`900 MHz` warm) against `v1.0.0` (`945 MHz` cooler chassis): `+2.2%` 4K PP/GHz (`6,573` vs `6,431`), `+2.5%` 25.6K PP/GHz, `+2.1–2.2%` C1/GHz, and **`218.5 tok/s/GHz` all-time record at `2×75K C2`** (`5,229.3` PP).*<br>
*Live contract `4/4 PASS` (`/v1/decide`, tools, reasoning, 2-image vision **`1.20 s`**) · **`644` async `libaio` calls (`9,711` blocks)** under stock seccomp · stack ratchet **`40 → 37`**.*</sub>

### Same-GPU Community Landscape (`RTX PRO 4000 Blackwell SFF · 432 GB/s` Only, verified 2026-12-29)

| Stack | SFF Config | Precision | C1 Decode | Notes & Source |
| :--- | :--- | :--- | ---: | :--- |
| **This Engine v1.1 (Code)** | **1× 60W cap** | Quant NVFP4 | **233.8** | 259.7/GHz · 5,916 PP · 15 s boot |
| **This Engine v1.1 (Prose)** | **1× 60W cap** | Quant NVFP4 | **129.5** | 143.9/GHz · 535.9 C2 srv · 1.20 s vision |
| Basalt v0.7.3 | 1× 70W stock | Quant NVFP4 | 310.1 | [JSON](https://github.com/jesdga95/basalt/blob/main/docs/community/runs/qwen4-35b-a3b/5339c0c6f121.json) · agg (165.1 prose) · +16.7% TDP |
| Basalt NVFP4 (sweep) | 2× 70W stock | Quant NVFP4 | 185.0 | [llamaperf](https://llamaperf.com/report/ad9c1ac8-bbc8-4438-8540-15817789eb0c) · avg (387 peak) |
| Strata | 2× 70W stock | Quant mixed | 84.0 | [Reddit](https://www.reddit.com/r/LocalLLM/comments/1yiqpkm/15_local_llm_setups_on_2_70_w_rtx_pro_4000_sff/) · 15-setup SFF sweep |
| llama.cpp | 2× 70W stock | Quant GGUF | 71.0 | [Reddit](https://www.reddit.com/r/LocalLLM/comments/1yiqpkm/15_local_llm_setups_on_2_70_w_rtx_pro_4000_sff/) · 15-setup SFF sweep |

<sub>*All rates in tok/s on verified **NVIDIA RTX PRO 4000 Blackwell SFF** (`432 GB/s` GDDR7 ECC, `70 W` stock TDP; our card is capped to `60 W`). Non-SFF variants (such as the Full-Height `672 GB/s / 140 W` card) and unverified-TDP entries are strictly excluded for an apples-to-apples comparison.*<br>
*`vLLM` / `SGLang` / `TensorRT-LLM` / `ExLlamaV3`: no verified public `RTX PRO 4000 Blackwell SFF` (`432 GB/s`) Qwen4-35B-A3B benchmark found as of 2026-12-29.*</sub>

---

## What's New in v1.1

- **Default-ON `GDN_CONTROL=1` & `GDN_CONTROL_PAIR=1` (`0` NaN):** Enables fused Gated DeltaNet speculative control (`T=2..16`) across solo and paired lanes by default — verified by both `gdn_order.awk` and `gdn_order_mma.awk` SASS gates, adding `+2.1–2.5%` per-GHz throughput.
- **Two-Tile `ScorePair` QSA Specialization:** Launches compact `<= 2`-tile QSA prefill passes with an 8-byte `ScorePair` descriptor (`264 B → 8 B`), single-compare `MmaWorkMap<2>` lookup, and all-dense clear skipping with bit-identical scores.
- **Burst-Safe Bounded Hybrid SSD PLE `libaio` (`644` Async Calls):** Routes prompt scans and `>= 24`-block bursts straight to the 16-thread `ReaderPool` while keeping `1–23`-block warm decode reads on async `libaio` with a bounded 10 s escalating cooldown under stock Podman seccomp.
- **Verified `0` Cross-Lane Bleed at `2×75K` (`218.5 tok/s/GHz`):** Includes `bench/rtx_needle_audit.py` separating recall, garbled tokens, misses, and bleed across `solo-A/B` and barrier-synchronized `pair-AB/BA` arms.
- **Faster Cold Boot (`15 s`), Lower RAM (`5,588 MiB`) & Tighter Stack Hygiene (`40 → 37` Spills):** Cuts startup `-53%` vs `v1.0.0`, eliminates 3 SM 12.0a stack spills (`74 × sm_120a` cubins, `0` PTX), keeps 2-image vision active (`1.20 s`), and passes `38/38` offline host CTests ([`ARCHITECTURE.md`](ARCHITECTURE.md) · [`VERIFY_RTX.md`](VERIFY_RTX.md)).

---

## Quick Start

Requires Linux `x86_64`, **rootless Podman** (`crun`), NVIDIA driver with **CUDA 13.3**, CDI (`nvidia-ctk cdi list`), local `O_DIRECT` SSD storage for weights, and `hf` CLI.

```bash
# 1. Verify tree, build v1.1 SM 12.0a container, and download SHA-256-pinned weights (43.86 GB)
./scripts/build.sh --check && ./scripts/build.sh
INFERNIX_WEIGHTS=/path/to/ssd/weights ./scripts/weights.sh download

# 2. Start isolated server (stock seccomp, --read-only, --network=none) and query
INFERNIX_WEIGHTS=/path/to/ssd/weights ./scripts/serve.sh start
./scripts/serve.sh health
./scripts/serve.sh chat <<< '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Hello!"}],"max_tokens":32}'
./scripts/serve.sh stop
```

Run `./scripts/serve.sh start --dry-run` to inspect the exact Podman command, or see [`VERIFY_RTX.md`](VERIFY_RTX.md) to run `bench/rtx_needle_audit.py`, `/usr/local/bin/infernix-perplexity`, and `tests/run_offline.sh`.

---

## License & Attribution

- **Engine:** Derived from [**Wallawalla47/Infernix**](https://github.com/Wallawalla47/Infernix) and [**eugene-kamenev/Infernix-dgx-spark-gb10**](https://github.com/eugene-kamenev/Infernix-dgx-spark-gb10) (based on [**Neroued/ninfer**](https://github.com/Neroued/ninfer)).
- **Model Weights (not included):** [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) via [RadixArk](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) and [eugene-kamenev](https://huggingface.co/eugene-kamenev/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix) (`DFlash2` drafter [here](https://huggingface.co/eugene-kamenev/Qwen4-35B-A3B-Dflash2-Infernix)).
- **License & Mandatory Attribution:** **Apache License 2.0** ([`LICENSE`](LICENSE) · [`NOTICE`](NOTICE)) — **attribution required**: anyone using, modifying, or redistributing this work must retain `LICENSE` and `NOTICE` crediting **PwnPeter** and the upstream projects under Apache-2.0 Section 4(c)–(d).
