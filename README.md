<p align="center">
  <img src="assets/logo.png" width="96" height="96" alt="Infernix SM120a emblem">
</p>

<h1 align="center">Infernix · Qwen4 35B A3B on RTX PRO 4000 Blackwell SFF</h1>

<p align="center">
  <img src="assets/brand_badges.svg" alt="NVIDIA RTX PRO 4000 Blackwell · Qwen4 35B A3B · SM 12.0a 60W Cap" width="704">
</p>

<p align="center">
  SM 12.0a-optimized C++20/CUDA inference engine for <strong>Qwen4-35B-A3B</strong> (FastQ-RHT16 NVFP4 + DFlash2 + zero-stall SSD PLE + vision) running inside an offline, read-only, rootless Podman container under stock seccomp.
</p>

<p align="center">
  <a href="#real-silicon-benchmarks">Benchmarks</a> ·
  <a href="#whats-optimized">What's Optimized</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#upstream--license">License</a>
</p>

<p align="center">
  <img src="assets/kpi_cards.svg" alt="Qwen4 35B A3B on NVIDIA RTX PRO 4000 Blackwell SFF — Key Performance Highlights" width="100%">
</p>

<p align="center">
  <img src="assets/vs_stacks.svg" alt="Measured Throughput: This Engine (60W / 2.1 GHz) vs Stock Infernix (60W)" width="100%">
</p>

---

## Hardware & Clock/Power Cap Disclosure

> **Every benchmark below was measured below stock TDP and boost frequency** under a quiet/cool thermal profile:
> - **Power cap:** `60 W` vs `70 W` stock SFF TDP (`-14.3%`, `nvidia-smi --power-limit=60`)
> - **Graphics clock cap:** `180–2,100 MHz` vs `3,090 MHz` stock max boost (`-32.0%`, `nvidia-smi --lock-gpu-clocks=180,2100 --mode=1`)
> - **Envelope:** `24,467 MiB` GDDR7 ECC (`9,001 MHz` mem), CUDA `13.3.1` (`74 × sm_120a` cubins, `0` PTX), rootless Podman **stock seccomp**, `--read-only`, `--network=none`, `163,840`-tok `nvfp4` KV pool across 2 lanes, **`--vision` active**. Uncapped `70 W / 3,090 MHz` cards will score even higher.

---

## Real-Silicon Benchmarks

Measured live on **NVIDIA RTX PRO 4000 Blackwell SFF (`60 W / 2,100 MHz` cap)** on 2026-12-28 (rates in **tok/s**):

| Metric / Stack | Hardware / Fidelity | Cold PP (`4K` / `25.6K` / `51.2K`) | Decode `C1` (`Prose` / `Code` / `100K`) | Decode `C2` (`Short` / `2×75K`) | Quality / Memory / Notes |
|---|---|---:|---:|---:|---|
| **This Engine (Optimized)** | **Measured · `60 W` SFF (`24 GiB`, NVFP4+PLE)** | **`6,077–6,206` / `5,960–6,142` / `5,834–6,019`** | **`133.3–139.0` / `240.2–257.7` / `150.8–157.7`** | **`194.1–201.4` (`563.6` srv) / `201.9–204.2`** | **`-0.056%` 1M PPL (`5.158 @ 906 tok/s`) · `0` SSD stalls · `36/36` tests · `1.17 s` vision** |
| **Stock Infernix (`9891ac7`)** | **Measured · `60 W` SFF (`24 GiB`, NVFP4+PLE)** | `4,690` / `4,590` / `4,490` | `127` / `238` / `138` (`4,410` PP) | `172` / `176` (`4,320` PP) | Ref 1M PPL `5.161 @ 835 tok/s` · **`+30–34%` PP & `+13–17%` C2 gained** |
| `Wallawalla47/Infernix` stock | Upstream ref · `575 W` RTX 5090 (`32 GiB`) | `30,341` | `605` | `725` (`C4`) | 9.6× power budget & 32 GiB VRAM |
| `sfumato-ai/seppia` (BUSL-1.1) | Upstream ref · `575 W` RTX 5090 (`28.5 GiB`) | `35,387` | `847.9` | `1,056` (`C4`) | Exceeds 24 GiB VRAM without host/SSD offload |
| `jesdga95/basalt v0.11.0` | Upstream ref · `575 W` RTX 5090 (`32 GiB`) | `34,121` (`+12%` vs stock) | `541` (`-11%`) | `627` (`C4`, `-14%`) | Our `+30–34%` PP gain surpasses its `+12%` edge |
| `NInfer` / `vLLM v0.36` / `SGLang v1.0.1` | Upstream ref · `575 W` RTX 5090 (`32 GiB`) | Lower on 160K | `461` / `299` / `255` | Lower | 1.3×–2.4× slower than stock Infernix |

*`100K` C1 prefill: **`5,729–5,750 tok/s`** (`+30%`, needle `True`). `2×75K` C2 prefill: **`5,612–5,749 tok/s`** (`+30%`, `404.6 tok/s` server TG). Peak footprint: `23,450 MiB` VRAM / `5,844 MiB` container RAM (`72.9 °C` @ `60 W`).*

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

## Upstream & License

- **Engine:** Derived from [**Wallawalla47/Infernix**](https://github.com/Wallawalla47/Infernix) and [**eugene-kamenev/Infernix-dgx-spark-gb10**](https://github.com/eugene-kamenev/Infernix-dgx-spark-gb10) (based on [**Neroued/ninfer**](https://github.com/Neroued/ninfer)).
- **Model Weights (not included):** [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) via [RadixArk](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) and [eugene-kamenev](https://huggingface.co/eugene-kamenev/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix) (`DFlash2` drafter [here](https://huggingface.co/eugene-kamenev/Qwen4-35B-A3B-Dflash2-Infernix)).
- **License:** **Apache License 2.0** ([`LICENSE`](LICENSE)).
