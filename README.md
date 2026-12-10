# Qwen4 35B A3B on RTX PRO 4000 SFF

Run Qwen4-35B-A3B with Infernix on one **NVIDIA RTX PRO 4000 Blackwell SFF Edition** (24 GB, SM120). This recipe builds an x86-64 CUDA server from pinned source, uses FastQ-RHT16 NVFP4 weights with DFlash2, and reads the 20.48 GB PLE sidecar from a local NVMe SSD. Vision and two request lanes are enabled. The API listens only inside a rootless, offline Podman container.

| Benchmark on one card at 60 W | Median |
| --- | ---: |
| Prefill, 4,025 input tokens | **3,349.54 tok/s** |
| Prose decode, 384 generated tokens | **131.75 tok/s** |
| Code decode, 384 generated tokens | **232.34 tok/s** |

These are server-native rates from serial requests on the two-lane **131,072-token shared NVFP4 KV pool**, with prefix reuse disabled. Three paired rounds alternated AB, BA, AB. Each arm ran two prose and two code prompts per round. Values are the medians of the per-round medians. The decode prompts produced identical output and matching draft counts between the reference and candidate. One pair had unusually low reference throughput. The median paired difference remained within 0.23% across all three metrics, so these runs do not establish a speedup over the reference. [Sanitized measurements](benchmarks/rtx-pro-4000-sff-60w.json)

The serving configuration uses a **163,840-token shared pool**. That is the combined KV budget, so two requests cannot each fill 163,840 tokens. A separate smoke test in that configuration passed text, a two-shape vision prompt and a continued chat with 4,056 cached tokens. Measured resident VRAM was 23,348 MiB. The shorter benchmark and the serving smoke test use the same engine, weights and draft, with the settings above.

## Requirements

- Linux x86-64, rootless Podman with `crun`, an NVIDIA driver compatible with CUDA 13.3 and an NVIDIA Container Toolkit CDI device. Inspect device names with `nvidia-ctk cdi list`.
- RTX PRO 4000 Blackwell SFF with available VRAM. A display or another process may require a smaller context.
- A local SSD filesystem supporting `O_DIRECT`. The three model artifacts total 43.86 GB (40.85 GiB), plus space for images and the build. Keep the weights off tmpfs, network shares and filesystems that cannot honor direct I/O.
- Git, Bash, GNU coreutils, `tar`, Python 3 and the Hugging Face CLI (`hf`). The pinned build uses CUDA 13.3.1 with Ubuntu 24.04. Network access is required for the setup downloads and package installation.

## Build and run

From a checkout, run as your usual unprivileged user:

```bash
./scripts/build.sh --check     # Fetch only source, verify the revision and apply the patch in a temporary directory
./scripts/build.sh             # Build the local image; there is no GPU passthrough during the build
./scripts/weights.sh download  # Fetch the three pinned artifacts and verify their complete SHA-256 digests
./scripts/serve.sh start
```

The weights directory defaults to `weights/` in this checkout. To keep it on another filesystem, set `INFERNIX_WEIGHTS` to an absolute path for both the download and start. Use a directory dedicated to this recipe, because Podman privately relabels the individual artifact mounts on SELinux. `INFERNIX_GPU=0` is the default CDI index. On a host where the NVIDIA device is denied by SELinux, `INFERNIX_DISABLE_SELINUX_LABEL=1` opts out of SELinux labeling for this container alone. The process remains unprivileged with an isolated network namespace and read-only mounts.

After startup, call the loopback API from inside the container with the provided client:

```bash
./scripts/serve.sh health
./scripts/serve.sh models
./scripts/serve.sh chat <<'JSON'
{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Say hello in one sentence."}],"max_tokens":32}
JSON
./scripts/serve.sh stop
```

`./scripts/serve.sh logs` shows startup progress. `chat` and `responses` accept JSON on stdin. The server binds to the container's `127.0.0.1:8080` with `--network=none`, no published port, no home directory mount or container socket, all Linux capabilities dropped and a read-only root filesystem. Only the three read-only artifact files and the selected CDI GPU are exposed. CUDA cache and temporary files use a bounded, container-local tmpfs. For offline command inspection, use `./scripts/serve.sh start --dry-run`.

The SSD paths and the 4,096 MiB optional host prefix tier serve different purposes. The SSD path bypasses the normal page cache for model and PLE reads. The prefix tier caches reusable session state in host RAM. The container has a 7,168 MiB memory limit and the same combined memory-plus-swap limit. To turn off prefix reuse or reduce context, stop this container before restarting it with the desired settings.

## Reproduce the throughput sample

Use a free GPU and the same power limit for all runs. The benchmark script does not change power settings or restart services. Its JSON reports the engine's per-request rates instead of timing the `podman exec` wrapper.

```bash
INFERNIX_CONTEXT=131072 INFERNIX_HOST_CONTEXT_MIB=0 INFERNIX_MEMORY_MIB=1536 \
  ./scripts/serve.sh start
# Wait until ./scripts/serve.sh health succeeds.
python3 benchmarks/measure.py
python3 benchmarks/measure.py --reverse
./scripts/serve.sh stop
```

For matched engine comparisons, alternate the order of the two images, use the same context and GPU power cap, and compare several runs. Request throughput depends on prefix reuse, temperature, the prompt and DFlash2 acceptance. Concurrent aggregate throughput requires a separate two-request test.

## Source, patch and maintenance

The [source and artifact pins](scripts/pins.sh) lock Infernix to [`89497340`](https://github.com/eugene-kamenev/Infernix-dgx-spark-gb10/commit/89497340add53dce3b7a9300bfdbf5a8f3453efb). The [SM120 patch](patches/sm120-ssd.patch) supports `120a-real`, splits CUDA device-link operator groups, and adds bounded `O_DIRECT` reads for the artifact and PLE volume. It also carries the tested vision memory and native Qwen chat-template changes. The compiler checks that the image contains an SM120a cubin. Base CUDA images are digest-pinned. A clean rebuild compiles a fresh local binary, so its digest can differ with the build environment.

The weekly GitHub workflow and `./scripts/check-upstream.sh` compare upstream source and weight revisions using public metadata. The workflow reports the result in its job summary. When changing a pin, rebase or regenerate the patch, update its SHA-256 and artifact sizes/hashes when applicable, run `build.sh --check`, and rebuild offline from the runtime's point of view. Repeat text and image smoke tests, a continued chat with prefix reuse, and matched throughput runs on the target GPU before replacing a qualified recipe.

The patch and wrapper are under the [Apache License 2.0](LICENSE). Infernix and its GB10 port are upstream work. The model comes from [Qwen](https://huggingface.co/Qwen/Qwen4-35B-A3B), via the [RadixArk NVFP4 checkpoint](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) and the [pinned FastQ conversion and PLE sidecar](https://huggingface.co/eugene-kamenev/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix/tree/a13ef5e6f277a2413a31fe0dd1f437895013036b). [The pinned Infernix DFlash2 conversion](https://huggingface.co/eugene-kamenev/Qwen4-35B-A3B-Dflash2-Infernix/tree/6fe4a264fa12f3bf4a6a27c91290e50144fc0ca5) credits the upstream drafter. This checkout contains scripts, the compatibility patch and measurements. Weights and CUDA are obtained under their upstream terms during setup.
