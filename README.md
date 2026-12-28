<p align="center">
  <img src="assets/logo.png" width="128" height="128" alt="Infernix SM120a emblem">
</p>

# Infernix · Qwen4 35B A3B on RTX PRO 4000 Blackwell SFF (Wave 10)

Full **Wave 10 SM 12.0a-optimized C++20/CUDA inference engine** for **Qwen4-35B-A3B** (FastQ-RHT16 NVFP4 + DFlash2 speculative decoding + SSD-backed PLE + vision) tuned for a single **24 GiB NVIDIA RTX PRO 4000 Blackwell SFF (`SM 12.0a`, `60 W` TDP)** running inside an offline, read-only, rootless Podman container under **stock seccomp**.

Based on [**Wallawalla47/Infernix**](https://github.com/Wallawalla47/Infernix) (and [**eugene-kamenev/Infernix-dgx-spark-gb10**](https://github.com/eugene-kamenev/Infernix-dgx-spark-gb10), derived from [**Neroued/ninfer**](https://github.com/Neroued/ninfer)), licensed under **Apache-2.0** ([`LICENSE`](LICENSE)).

[Benchmarks](#real-silicon-benchmarks-60-w-tdp) · [1M-Token Perplexity](#exact-1044557-token-perplexity-gate) · [Architecture (Waves 1–10)](#key-optimizations-waves-110) · [Quick Start](#quick-start) · [Upstream & License](#upstream-and-license)

---

## Hardware & Qualification Constraints

> **Important Benchmark Envelope Disclosure (Power & Clock Cap):**
> Every benchmark in this repository was measured under a **quiet/cool balanced thermal profile** with **both TDP and graphics frequency deliberately capped below stock**:
> - **Power limit capped at `60 W`** vs `70 W` stock SFF TDP (`-14.3%`, `nvidia-smi --power-limit=60`)
> - **Graphics clock capped at `180–2,100 MHz`** vs `3,090 MHz` stock max boost (`-32.0%`, `nvidia-smi --lock-gpu-clocks=180,2100 --mode=1`)
>
> On an uncapped stock `70 W / 3,090 MHz` RTX PRO 4000 Blackwell SFF, compute-bound prefill (`PP`) and dense/MoE GEMMs will achieve even higher throughput.

Every benchmark below was measured live on real silicon under strict, production-identical constraints:

| Parameter | Value |
|---|---|
| **GPU** | NVIDIA RTX PRO 4000 Blackwell SFF (`SM 12.0a`, `24,467 MiB` GDDR7 ECC) |
| **Power & Clock Envelope** | **`60 W` TDP cap** (stock `70 W`) · **`180–2,100 MHz` graphics clock cap** (stock max boost `3,090 MHz`, `-32.0%`) · `9,001 MHz` memory clock |
| **Toolchain** | CUDA `13.3.1` (`NVCC 13.3.73`), native `sm_120a` (`74` cubins, `0` PTX, `0` new stack/local spills) |
| **Container Isolation** | Rootless Podman, **stock seccomp** (`Seccomp: 2`), `--read-only`, `--network=none`, `--cap-drop=ALL`, `7,168 MiB` RAM limit |
| **Artifacts (exact pinned)** | `Qwen4-35B-A3B-NVFP4-FastQ-RHT16` (`22.83 GB`) + SSD-backed PLE n-gram table (`20.48 GB`, `O_DIRECT`) + `DFlash2` drafter (`549.5 MB`), `INFERNIX_DRAFT_EXPERT_PRUNE=0` |
| **Serving Profile** | **`163,840`-token** shared `nvfp4` KV pool across **2 concurrent lanes**, `1,536`-token prefill chunks, `4,096 MiB` host prefix tier, **`--vision` active** |
| **Quality & Contract Gates** | Exact `1,044,557`-token `perplexity-1m` delta `<= +0.15%`, `/v1/decide` `1e-16` parity, tool calling, reasoning, 2-image vision, `36/36` offline host tests |

---

## Real-Silicon Benchmarks (`60 W` TDP)

Measured live on **NVIDIA RTX PRO 4000 Blackwell SFF (`60 W` TDP, CUDA `13.3.1`, stock Podman seccomp)** on 2026-12-28. All rates are **tokens/s** unless noted.

### Wave 10 Live Shootout vs Stock Baseline

| Workload / Metric | Stock Prod (`9891ac7`) | **Wave 10 Champion (`Astra W10`, `9ab66715`)** | Co-Champion (`Opus W10`, `5460f56c`) | Wave 1–10 All-Time Record | Gain vs Stock |
|---|---:|---:|---:|---|---:|
| **Exact `perplexity-1m` (`1,044,557` tok)** | ref `5.160721` (`835.1 tok/s`) | **`5.157848` (`-0.0557%`)** @ `905.5 tok/s` | `5.163302` (`+0.0500%`) @ **`919.7 tok/s`** | **Both PASS (`<= +0.15%`) by 3×** | `-0.0557%` PPL / `+8.4%` rate |
| **Host Tests / ELF / Spills** | — | **`36/36 PASS`**, `74 × sm_120a`, `0` PTX, `0` new spills | `PASS`, `sm_120a`, `0` PTX, `0` new spills | 100% PASS | — |
| **`SSD_aio_stalls` (PLE Direct I/O)** | N/A | **`0` (`68 → 0` eliminated)** | `18` (`max_wait 9.6 ms`) | **`0` stalls** | Eliminated |
| **Cold Prefill `4K`** | `4,690` | **`6,076.9`** | `5,912.4` | `6,205.6` (W7 cold) | **`+29.6%` (`+32.3%` peak)** |
| **Cold Prefill `25.6K`** | `4,590` | **`5,959.5`** | `5,819.8` | `6,141.7` (W7 cold) | **`+29.8%` (`+33.8%` peak)** |
| **Cold Prefill `51.2K`** | `4,490` | **`5,834.2`** | `5,810.5` | `6,019.3` (W7 cold) | **`+29.9%` (`+34.1%` peak)** |
| **Short C1 Prose avg** | `127` | **`133.26`** (`138.12` / `128.40`) | **`134.73`** (`136.44` / `133.03`) | `138.97` (W8 cold) | **`+4.9%` (`+9.4%` peak)** |
| **Short C1 Code avg** | `238` | **`240.20`** (`216.2` / `264.2`) | `236.29` (`198.8` / `273.8`) | `257.74` (W5/W7 peak) | **`+0.9%` (`+8.3%` peak)** |
| **Short C2 Wall Aggregate** | `172` | **`194.12`** | `183.78` | `201.44` (W7 peak) | **`+12.9%` (`+17.1%` peak)** |
| **Short C2 Server Decode Agg** | — | **`563.57`** (`570.89` rep2, lane 0 `439.88`) | `525.76` | **`563.57` (Wave 10 Record)** | — |
| **`100K` C1 Prefill / Decode / Needle** | `4,410 / 138` | **`5,728.6 / 150.80` (`True`)** | `5,485.5 / 131.84` (`False`) | `5,750.3` (W5) / **`157.65`** (W9) | **`+29.9%` PP / `+9.3%` TG** |
| **`2×75K` C2 Prefill / Wall TG / Srv TG** | `4,320 / 176` | **`5,611.9 / 201.92`** (`404.58` srv, `1/2`) | `5,352.3 / 196.39` (`390.98` srv, **`2/2`**) | `5,748.5` (W8) / **`204.23`** (W7) | **`+29.9%` PP / `+14.7%` TG** |
| **Boot to Ready** | `15 s` | `32 s` (`0` NaN) | **`15 s`** (`0` NaN) | `15 s` (W8–W10) | — |
| **Peak VRAM / Container RAM** | `23.6 GiB / 4.6 GiB` | **`23,450 MiB / 5,844.1 MiB`** | `23,450 MiB / 6,080.6 MiB` | `5,766.9 MiB` (W7 cold) | Within `7,168 MiB` cgroup |
| **Peak Temp / Median SM Clock** | — | **`72.9 °C / 945.0 MHz`** | `78.1 °C / 930.0 MHz` | `67–73 °C` @ `60 W` TDP | — |
| **Contract (`decide` / tool / reason / vision)** | PASS | **`PASS` (`1.17 s` 2-image vision)** | `PASS` (`1.60 s` 2-image vision) | `0.96 s` (W8), `1e-16` `/v1/decide` | 100% PASS |

### Exact `1,044,557`-Token Perplexity Gate

Evaluated with `infernix-perplexity` (`context=4096`, `stride=2048`, `prefill-chunk=1536`, `kv=nvfp4`, `--expert-a4-activations`) against the strict `ORDERED_MOE=1` reference build (all GPU wave switches disabled):

| Corpus Domain (`tokens`) | Strict Reference (`ORDERED_MOE=1`) | **Wave 10 Champion (`Astra W10`)** | Co-Champion (`Opus W10`) |
|---|---:|---:|---:|
| `chinese_reference` (`262,022`) | `6.663341` | **`6.655754`** (`-0.114%`) | `6.662570` (`-0.012%`) |
| `english_long_form` (`261,408`) | `9.529259` | `9.538302` (`+0.095%`) | `9.540530` (`+0.118%`) |
| `english_reference` (`261,223`) | `6.618766` | **`6.606880`** (`-0.180%`) | `6.620022` (`+0.019%`) |
| `ninfer_code` (`259,904`) | `1.676175` | **`1.675777`** (`-0.024%`) | `1.677426` (`+0.075%`) |
| **OVERALL (`1,044,557` tokens)** | **`5.160721`** (`835.1 tok/s`) | **`5.157848` (`-0.0557%`, `905.5 tok/s`)** | **`5.163302` (`+0.0500%`, `919.7 tok/s`)** |

### Competitive Stacks Context (Verified 2026-12-28)

| Stack / Engine | Hardware / Power | Weight Fidelity | Cold PP (`tok/s`) | Decode `C1` (`tok/s`) | Decode `C2` / `C4` (`tok/s`) | Notes |
|---|---|---|---|---|---|---|
| **This Repo (`Wave 10 Champion`)** | **RTX PRO 4000 SFF (`60 W`, `24 GiB`)** | **NVFP4-FastQ + SSD PLE (`-0.0557%` 1M PPL)** | **`6,077–6,206` (`4K`) · `5,960–6,142` (`25.6K`) · `5,834–6,019` (`51.2K`)** | **`133.3–139.0` prose · `240.2–257.7` code · `150.8–157.7` @ `100K`** | **`194.1–201.4` wall C2 · `563.6` srv C2 · `201.9` @ `2×75K`** | **+30–34% PP & +13–17% C2 vs stock Infernix at 60 W** |
| `Wallawalla47/Infernix` stock (`9891ac7`) | RTX PRO 4000 SFF (`60 W`, `24 GiB`) | NVFP4-FastQ + SSD PLE | `4,490–4,690` | `127` prose / `238` code | `172` wall C2 | Baseline measured on identical card & 60 W limit |
| `Wallawalla47/Infernix` stock | RTX 5090 (`575 W`, `32 GiB`) | NVFP4 / FP8 | `30,341` | `605` | `725` C4 | 9.6× power budget & 32 GiB VRAM |
| `sfumato-ai/seppia` (BUSL-1.1) | RTX 5090 (`575 W`, `28.5 GiB` VRAM) | NVFP4 + DFlash2 | `35,387` | `847.9` | `1,056` C4 | Exceeds 24 GiB VRAM without host/SSD offload |
| `jesdga95/basalt v0.11.0` | RTX 5090 (`575 W`, `32 GiB`) | NVFP4 + MXFP8 | `34,121` (`+12%` vs stock Infernix) | `541` (`-11%`) | `627` C4 (`-14%`) | Our Wave 10 PP gain (`+30–34%`) surpasses its `+12%` delta |
| `NInfer` / `vLLM v0.36` / `SGLang v1.0.1` | RTX 5090 (`575 W`, `32 GiB`) | NVFP4 / FP8 | Lower on 160K | `461` / `299` / `255` | Lower | 1.3×–2.4× slower than stock Infernix |

---

## Key Optimizations (Waves 1–10)

Full wave-by-wave engineering designs and verification records are preserved in [`ARCHITECTURE.md`](ARCHITECTURE.md), [`FINAL_SUMMARY.md`](FINAL_SUMMARY.md), [`VERIFY_RTX.md`](VERIFY_RTX.md), and [`docs/waves/`](docs/waves/):

1. **Zero-Stall SSD PLE Direct I/O (`SSD_aio_stalls: 68 → 0`)**: Latches the 16-thread positional `ReaderPool` under confirmed-lead/automatic pressure and keeps speculative `PLE_CANDIDATE` preparation strictly CPU-hash-only — eliminating speculative NVMe contention while recovering `+39 tok/s` C1 prose, `+37 tok/s` C1 code, and `+74 tok/s` `2×75K` C2 vs Wave 9.
2. **Deferred & Sparse-Packed Host Clock Cache**: Releases the GPU publication gate before host Clock replacement work and packs first writes into per-slab prefixes (`866 MiB` planned host Clock, `6,291,456` two-way GPU PLE slots, cutting container RAM `-116 MiB` below Wave 7).
3. **Native `sm_120a` CUDA Kernels (Zero PTX, Zero New Spills)**:
   - `QSA_QUERY` (BF16-rounded Hadamard query preparation once per split NVFP4 attention call)
   - `ROUTER_SCORE` & `ROUTER_SCORE_PAIR` (shared resident MoE routing score for solo and paired lanes)
   - `GDN_DIRECT_GROUP` & `GDN_PREFILL` (fused Gated Delta Net prefill convolution & gate preparation)
   - `TAP_RMS` (fused 4-stream residual inverse-RMS tap in NVFP4 packer lane order)
   - `SpecLayout` packed pair-order word (`INFERNIX_RTX_PAIR_ORDER=1`, independently switchable) and `DRAFT_TAIL` DFlash2 overlap
4. **Strict Linked Stack & Dependency Ordering Verification**: Automated offline gates enforce `74 × sm_120a` cubins, `0` PTX, `<= 40` inherited stack exceptions (`0` new/increased STACK or LOCAL), and branch-local GDN dependency ordering across both `infernix-serve` and `infernix-perplexity`.

---

## Quick Start

### Requirements

- Linux `x86_64`, **rootless Podman** with `crun`, NVIDIA driver compatible with **CUDA 13.3**, and NVIDIA Container Toolkit CDI (`nvidia-ctk cdi list`).
- Local SSD filesystem supporting `O_DIRECT` (do **not** place the PLE `.ngram` volume on tmpfs or NFS/SMB).
- Git, Bash, GNU coreutils, Python 3, and the Hugging Face CLI (`hf`).

### 1. Verify, Build & Download Pinned Weights

```bash
./scripts/build.sh --check     # Verify Containerfile, scripts, and in-repo source tree
./scripts/build.sh             # Build localhost/infernix-qwen4-sm120:wave10 (rootless Podman)
INFERNIX_WEIGHTS=/path/to/ssd/weights ./scripts/weights.sh download
```

`weights.sh` downloads the three digest-pinned artifacts (`43.86 GB` total) and verifies every SHA-256 checksum strictly.

### 2. Start the Isolated Server & Query

```bash
INFERNIX_WEIGHTS=/path/to/ssd/weights ./scripts/serve.sh start
./scripts/serve.sh logs        # Wait for READY
./scripts/serve.sh health
./scripts/serve.sh models
./scripts/serve.sh chat <<'JSON'
{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Say hello in one sentence."}],"max_tokens":32}
JSON
./scripts/serve.sh stop
```

Set `INFERNIX_GPU=<index>` (default `0`) to pick the CDI GPU index. Run `./scripts/serve.sh start --dry-run` to inspect the exact rootless Podman launch command.

### 3. Run the Exact `perplexity-1m` Verification

The built container also installs `/usr/local/bin/infernix-perplexity` alongside `/usr/local/bin/infernix-serve`. See [`VERIFY_RTX.md`](VERIFY_RTX.md) for the exact rootless Podman scorer invocation and offline test suite (`tests/run_offline.sh`).

### 4. Historical Benchmarks

Earlier 60 W recipe measurements and the standalone benchmark harness remain in [`benchmarks/`](benchmarks/) (`benchmarks/measure.py`, `benchmarks/rtx-pro-4000-sff-60w-refresh.json`, `benchmarks/rtx-pro-4000-sff-60w.json`).

---

## Upstream and License

- **Upstream Engine**: Derived from [**Wallawalla47/Infernix**](https://github.com/Wallawalla47/Infernix) and [**eugene-kamenev/Infernix-dgx-spark-gb10**](https://github.com/eugene-kamenev/Infernix-dgx-spark-gb10), based on [**Neroued/ninfer**](https://github.com/Neroued/ninfer).
- **Model Artifacts**: [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) via [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4), [eugene-kamenev/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix](https://huggingface.co/eugene-kamenev/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix), and [eugene-kamenev/Qwen4-35B-A3B-Dflash2-Infernix](https://huggingface.co/eugene-kamenev/Qwen4-35B-A3B-Dflash2-Infernix). This repository contains **no model weights**.
- **License**: **Apache License 2.0** ([`LICENSE`](LICENSE)).
