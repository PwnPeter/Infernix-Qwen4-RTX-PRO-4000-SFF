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
| Prefill | **1,536 tokens per chunk** |
| Checks | Two-image recognition, one tool call, 4,056 tokens reused in a continued chat, 3/3 markers retrieved in 38,966 input tokens |

The 163,840-token pool is the combined KV budget for both requests. Display or background GPU use may require a smaller context.

## Quick start

**Requirements** · Linux x86-64, rootless Podman with `crun`, an NVIDIA driver compatible with CUDA 13.3 and a working NVIDIA Container Toolkit CDI device. Check the device with `nvidia-ctk cdi list`. Setup also uses Git, Bash, GNU coreutils, `tar`, Python 3, the Hugging Face CLI (`hf`) and network access. The build uses pinned CUDA 13.3.1 images on Ubuntu 24.04. Package installation needs network access. The compile step runs offline.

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

On this card, 1,536-token prefill chunks with automatic DFlash2 lengths and the optional `UniverTrees` path disabled raised prefill throughput by **55%**. Each of the three paired runs improved by 51–55%. The 2,048-token configuration failed the memory check with the same context and vision settings.

The generation gains varied. Two of three paired code results were within 1% of the previous recipe. Two-client throughput rose in two runs and fell by 1.2% in the third. We retained the original DFlash2 checkpoint after a short comparison with [IncoAI](https://huggingface.co/agostino-code/Qwen4-35B-A3B-DFlash2-IncoAI-Infernix). A fixed seven-token proposal window with adaptive downshift was slower on these prompts.

**Check the output budget.** In a separate 24-question technical quiz with a 768-token answer cap, the previous recipe scored 22/24 with one truncated answer. The candidate scored 19/24 with four truncations. Both answered 3/5 correctly when we replayed the five questions missed by either version with a 2,048-token cap. Two candidate answers still ran out of space. The quiz is a small diagnostic and does not establish equal quality.

| Workload · tokens/s | `89497340` · 512 | `c6065921` · 1,536 | Change |
| --- | ---: | ---: | ---: |
| Prefill · 4,025 input tokens | 3,119.6 | **4,838.4** | +55.1% |
| Prose · 384 output tokens | 121.8 | **125.6** | +3.1% |
| Code · 384 output tokens | 224.4 | **231.9** | +3.3% |
| Two concurrent requests · aggregate¹ | 151.8 | **169.8** | +11.9% |

The two columns use the same FastQ weights, NVFP4 KV, shared 163,840-token budget, two lanes, 4,096 MiB host prefix tier and SSD-backed PLE. Both use a 60 W power limit. Peak sampled GPU memory in the candidate throughput runs was **23,630 MiB**.

Each column summarizes three runs. Each run starts with a warm-up and a prefill probe, then generates 384 tokens on each of two prose and two code prompts. The first three rows use engine counters and the median of the three run medians. Prompts use greedy sampling, reasoning disabled and zero cached input tokens. Generated text can vary even at temperature zero. Small changes in decode speed may reflect the output or thermals.

¹ The last row measures both clients together. Two local HTTP requests start together with the last two prompts in `measure.py` and 256 output tokens each. The rate is 512 divided by elapsed wall time, including prefill. The default benchmark covers the first three rows. Add `--two-clients` to run the same pair through Podman. Its wall time includes two extra `podman exec` invocations, so the rate can be lower than direct HTTP.

[Per-prompt measurements and hashes](benchmarks/rtx-pro-4000-sff-60w-refresh.json) · [Earlier 131,072-token run](benchmarks/rtx-pro-4000-sff-60w.json)

To repeat the serial benchmark on a free GPU at the same power limit, use a fresh server for each round and reverse the prompts in round two.

```bash
./scripts/serve.sh start
# Wait for ./scripts/serve.sh health to succeed.
python3 benchmarks/measure.py  # Add --reverse for round two.
./scripts/serve.sh stop
```

The benchmark reads server counters independently of the `podman exec` wrapper and leaves the GPU power setting unchanged.

## Runtime isolation

- **Network.** The server binds to loopback inside `--network=none`. The client uses `podman exec`. The container publishes no host port and mounts neither a host home directory nor a container socket.
- **Files and devices.** Podman passes one CDI GPU and the three read-only artifact files. The root filesystem is read-only, all Linux capabilities are dropped and privilege escalation is disabled. A bounded tmpfs holds temporary files and CUDA cache.
- **SELinux.** Private labels apply to the dedicated artifact mounts by default. If a host rejects NVIDIA access under SELinux, `INFERNIX_DISABLE_SELINUX_LABEL=1` disables label separation for this container alone. Rootless execution, the isolated network and read-only mounts still apply.
- **Host memory.** Weight and PLE reads use direct I/O. An optional 4,096 MiB host tier retains reusable session state. The cgroup sets both its RAM limit and its combined memory-plus-swap limit to 7,168 MiB. Stop the container before restarting with a smaller context or prefix tier.

## Upstream and license

- **Engine.** The recipe pins [Infernix `c6065921`](https://github.com/eugene-kamenev/Infernix-dgx-spark-gb10/commit/c6065921b6b1e824bd0ff71050474a47e7ca78da). The [SM120 patch](patches/sm120-ssd.patch) targets `120a-real`, splits CUDA device-link operator groups, adds bounded `O_DIRECT` reads for the artifact and PLE volume, and carries the tested vision memory and native Qwen chat-template changes. The build checks for an SM120a cubin. Base CUDA images are digest-pinned. A clean local binary digest can differ with the build environment.
- **Updates.** The [weekly workflow](.github/workflows/check-upstream.yml) and `./scripts/check-upstream.sh` compare public metadata and report revision drift. To repin, update the [pins](scripts/pins.sh), regenerate or rebase the patch as needed, and update artifact hashes and sizes when they change. Verify the patch with `build.sh --check`, rebuild and repeat text, vision, continued-chat and matched throughput tests on the target GPU before replacing a qualified recipe.
- **Model.** [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) reaches this recipe through [RadixArk NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) and the [pinned FastQ conversion and PLE sidecar](https://huggingface.co/eugene-kamenev/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix/tree/a3907a25a16b38ba82c20ee1e9513c54e7789285). The [pinned DFlash2 conversion](https://huggingface.co/eugene-kamenev/Qwen4-35B-A3B-Dflash2-Infernix/tree/6fe4a264fa12f3bf4a6a27c91290e50144fc0ca5) credits the upstream drafter.
- **License.** The patch and wrappers use [Apache 2.0](LICENSE). Infernix and its GB10 port are upstream work. This repository distributes scripts, the compatibility patch and measurements. Setup fetches weights and CUDA under their upstream terms.
