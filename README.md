<p align="center">
  <img src="assets/logo.png" width="128" height="128" alt="Infernix recipe emblem">
</p>

# Infernix · Qwen4 35B A3B on RTX PRO 4000 SFF

FastQ-RHT16 NVFP4 with DFlash2 and vision on one **24 GB NVIDIA RTX PRO 4000 Blackwell SFF (SM120)**. Infernix reads the PLE table from NVMe and serves through an offline rootless Podman container.

[Quick start](#quick-start) · [Benchmark](#benchmark-at-60-w) · [Runtime isolation](#runtime-isolation) · [Upstream](#upstream-and-license)

| Serving profile | Setting |
| --- | --- |
| Weights | FastQ-RHT16 NVFP4, DFlash2 draft and PLE sidecar |
| Context | **163,840 tokens shared across 2 request lanes**, NVFP4 KV |
| Storage | **43.86 GB** (40.85 GiB) for the three artifacts, including the 20.48 GB SSD-backed PLE table |
| Smoke test | Text, two-shape vision and continued chat with 4,056 cached tokens. **23,348 MiB** resident VRAM. |

The 163,840-token pool is the combined KV budget for both requests. Display or background GPU use may require a smaller context.

## Quick start

**Requirements** · Linux x86-64, rootless Podman with `crun`, an NVIDIA driver compatible with CUDA 13.3 and a working NVIDIA Container Toolkit CDI device. Check the device with `nvidia-ctk cdi list`. Setup also uses Git, Bash, GNU coreutils, `tar`, Python 3, the Hugging Face CLI (`hf`) and network access. The build uses pinned CUDA 13.3.1 images on Ubuntu 24.04.

**1. Build the image and fetch the weights**

```bash
./scripts/build.sh --check     # Verify the pinned source and apply the patch in a temporary directory
./scripts/build.sh             # Build the local image without GPU passthrough
./scripts/weights.sh download  # Download the three pinned artifacts and verify their SHA-256 digests
```

The weights directory defaults to `weights/`. Use `INFERNIX_WEIGHTS=/absolute/ssd/path` for both download and startup to place it elsewhere. Use a dedicated directory on a local SSD filesystem that supports `O_DIRECT`. Keep the artifacts off tmpfs, network shares and filesystems that lack direct I/O. Allow additional disk space for container images and the build.

**2. Start the server and send a request**

```bash
./scripts/serve.sh start
./scripts/serve.sh logs       # Wait for the model to load
./scripts/serve.sh health
./scripts/serve.sh models
./scripts/serve.sh chat <<'JSON'
{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Say hello in one sentence."}],"max_tokens":32}
JSON
./scripts/serve.sh stop
```

`chat` and `responses` accept JSON on stdin. Set `INFERNIX_GPU` to select an NVIDIA CDI index. It defaults to `0`. `./scripts/serve.sh start --dry-run` prints the launch command without loading weights.

## Benchmark at 60 W

| Workload | Median throughput |
| --- | ---: |
| Prefill · 4,025 input tokens | **3,349.54 tok/s** |
| Prose decode · 384 generated tokens | **131.75 tok/s** |
| Code decode · 384 generated tokens | **232.34 tok/s** |

These rates come from server metrics on one card, using serial requests in a **131,072-token shared NVFP4 KV pool** with two lanes configured and prefix reuse disabled. The serving smoke test above used the same engine, weights and draft with a larger pool.

Three matched rounds followed AB, BA, AB, with two prose and two code prompts per arm per round. The table shows medians of the per-round medians. Decoded outputs and draft counts matched between arms. One round had unusually low reference throughput. The median paired difference stayed within 0.23% for all three metrics, so the results do not establish a speedup over the reference. [Sanitized measurements](benchmarks/rtx-pro-4000-sff-60w.json)

To repeat the sample, start on a free GPU at the same power limit:

```bash
INFERNIX_CONTEXT=131072 INFERNIX_HOST_CONTEXT_MIB=0 INFERNIX_MEMORY_MIB=1536 \
  ./scripts/serve.sh start
# Wait for ./scripts/serve.sh health to succeed.
python3 benchmarks/measure.py
python3 benchmarks/measure.py --reverse
./scripts/serve.sh stop
```

The benchmark leaves GPU power settings and services as they are. It reports engine counters independently of the `podman exec` wrapper. For comparisons, alternate the order of the images and hold the power cap, context and prompts fixed. Measuring concurrent throughput requires a separate two-request test.

## Runtime isolation

- **Network.** The server binds to loopback inside `--network=none`. The client uses `podman exec`. The container publishes no host port and mounts neither a host home directory nor a container socket.
- **Files and devices.** Podman passes one CDI GPU and the three read-only artifact files. The root filesystem is read-only, all Linux capabilities are dropped and privilege escalation is disabled. A bounded tmpfs holds temporary files and CUDA cache.
- **SELinux.** Private labels apply to the dedicated artifact mounts by default. If a host rejects NVIDIA access under SELinux, `INFERNIX_DISABLE_SELINUX_LABEL=1` disables label separation for this container alone. Rootless execution, the isolated network and read-only mounts still apply.
- **Host memory.** Weight and PLE reads use direct I/O. An optional 4,096 MiB host tier retains reusable session state. The cgroup sets both its RAM limit and its combined memory-plus-swap limit to 7,168 MiB. Stop the container before restarting with a smaller context or prefix tier.

## Upstream and license

- **Engine.** The recipe pins [Infernix `89497340`](https://github.com/eugene-kamenev/Infernix-dgx-spark-gb10/commit/89497340add53dce3b7a9300bfdbf5a8f3453efb). The [SM120 patch](patches/sm120-ssd.patch) targets `120a-real`, splits CUDA device-link operator groups, adds bounded `O_DIRECT` reads for the artifact and PLE volume, and carries the tested vision memory and native Qwen chat-template changes. The build checks for an SM120a cubin. Base CUDA images are digest-pinned. A clean local binary digest can differ with the build environment.
- **Updates.** The [weekly workflow](.github/workflows/check-upstream.yml) and `./scripts/check-upstream.sh` compare public metadata and report revision drift. To repin, update the [pins](scripts/pins.sh), regenerate or rebase the patch as needed, and update artifact hashes and sizes when they change. Verify the patch with `build.sh --check`, rebuild and repeat text, vision, continued-chat and matched throughput tests on the target GPU before replacing a qualified recipe.
- **Model.** [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) reaches this recipe through [RadixArk NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) and the [pinned FastQ conversion and PLE sidecar](https://huggingface.co/eugene-kamenev/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix/tree/a13ef5e6f277a2413a31fe0dd1f437895013036b). The [pinned DFlash2 conversion](https://huggingface.co/eugene-kamenev/Qwen4-35B-A3B-Dflash2-Infernix/tree/6fe4a264fa12f3bf4a6a27c91290e50144fc0ca5) credits the upstream drafter.
- **License.** The patch and wrappers use [Apache 2.0](LICENSE). Infernix and its GB10 port are upstream work. This repository distributes scripts, the compatibility patch and measurements. Setup fetches weights and CUDA under their upstream terms.
