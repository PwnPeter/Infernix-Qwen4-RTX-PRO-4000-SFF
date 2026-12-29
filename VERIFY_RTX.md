# Build & Verification Guide — Infernix Qwen4 35B A3B (`SM 12.0a`, v1.2.0)

## 1. Prerequisites

- **Hardware:** NVIDIA RTX PRO 4000 Blackwell SFF (`24 GiB` GDDR7, `SM 12.0a`) or compatible `sm_120a` Blackwell GPU + local `O_DIRECT`-capable NVMe SSD for the `20.48 GB` PLE volume
- **Software:** Linux `x86_64`, **rootless Podman** (`crun`, stock seccomp), NVIDIA driver with **CUDA 13.3**, NVIDIA Container Toolkit CDI (`nvidia-ctk cdi list`), `hf` CLI

## 2. Verify Tree, Build Image & Download Pinned Weights

```bash
# Check required build inputs and script syntax
./scripts/build.sh --check

# Build SM 12.0a container image (74 x sm_120a cubins, 0 PTX)
INFERNIX_BUILD_JOBS=4 ./scripts/build.sh

# Download SHA-256-pinned model + SSD PLE + DFlash2 drafter artifacts (43.86 GB total)
INFERNIX_WEIGHTS=/path/to/ssd/weights ./scripts/weights.sh download
```

Expected pinned artifact sizes under `$INFERNIX_WEIGHTS`:

| File | Bytes |
| :--- | ---: |
| `Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix.infernix` | 22,827,107,584 |
| `Qwen4-35B-A3B-NVFP4-Infernix.infernix.ngram` | 20,480,462,848 |
| `Qwen4-35B-A3B-DFlash2-Infernix.infernix` | 549,497,344 |

## 3. Serve Under Rootless Podman Stock Seccomp

```bash
# Inspect exact container launch command without starting
INFERNIX_WEIGHTS=/path/to/ssd/weights ./scripts/serve.sh start --dry-run

# Launch isolated read-only, network-disabled server with --vision and DFlash2 active
INFERNIX_WEIGHTS=/path/to/ssd/weights ./scripts/serve.sh start
./scripts/serve.sh health
./scripts/serve.sh metrics
```

## 4. Dual-Lane Long-Context Needle Audit & Perplexity Verification

Verify zero cross-lane bleed at `2×75K` concurrent context (dry-run or against a running server):

```bash
python3 bench/rtx_needle_audit.py --dry-run
python3 bench/rtx_needle_audit.py --base-url http://127.0.0.1:8080 --out /tmp/needles.json
```

Run `/usr/local/bin/infernix-perplexity` inside the container image against the pinned artifacts to verify `1M`-token perplexity parity (`5.158` vs `5.161` reference), or run `tests/run_offline.sh` on a CUDA 13.3 host to verify all `41/41` offline host CTests, `74 × sm_120a` cubins (`0` PTX, `<= 13` stack exceptions), and both GDN SASS ordering gates.
