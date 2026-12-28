# Verify Astra Wave 10

The offline build and checks below ran on Fedora 44 x86-64. Only the first section is authorized during the offline wave. The RTX procedure is for the owner's reserved live window only. No live result is claimed here.

## Reproduce the package offline

Run from the repository root with rootless Podman and the preloaded [image pins](tests/offline/images.sh). The default build uses six low-priority Ninja jobs and two link jobs. This package used `BUILD_JOBS=8`. It can reuse this checkout's `build-astra/` tree.

```bash
./build_fedora.sh --plan
BUILD_JOBS=8 ./build_fedora.sh
BUILD_JOBS=8 ./tests/run_offline.sh
```

[offline] The build pins the CUDA 13.3.1 development and runtime manifests with `--network=none --pull=never` and `CMAKE_CUDA_ARCHITECTURES=120a-real`. Both linked products must have exactly 74 native cubins, no other architectures and no PTX. The runner compares installed and inspected binaries by SHA-256, resolves their libraries, checks the fixed production settings and runs CLI help only. The host driver DSO is bound read-only for linkage, with no NVIDIA device or CDI hook. Rootless wrappers retain private inventory, mount, port and cleanup records under `.local/astra/`.

The delivered image is `localhost/infernix-qwen4-astra:wave10`, pinned as `localhost/infernix-qwen4-astra@sha256:52c4a4d901c7628fcabe352f93aa64a9a6e8b9a04aa0b4010fb0d2d1a6e0ab7e` with image ID `ad0e2bb38c2fcf297fa03d1a1e96de0a6fffac7ef59ddede3fe389003c38d21c`. An intentional rebuild may have a different manifest. Record the actual digest, ID and binary hashes. Compare with the [release record](FINAL_SUMMARY.md#delivered-package).

All 36 host cases must run. The SSD fixture holds concurrent system calls and checks real content over 130 default lead rounds with no AIO submissions. Injected durations and a metadata error test the pressure latch. Two fresh processes verify equal row and read counts with the same 832 MiB payload and compare peak RSS with `PLE_PACK_CLOCK` off and on. These software tests leave drive latency, gate wait and cgroup peak for the live window.

`tests/offline/gdn_order.sh` saves both linked `cuobjdump -res-usage` reports and inspects exact stored GDN symbols individually. It requires the correct branch-local dependency wait for every T=2–8 activation load and rejects local loads and stores in those paths. The host's Python 3.11 interpreter reads only the text reports. `tests/offline/stack.py` checks per-symbol maxima against [the W9 ceilings](tests/offline/sm120a_stack_wave9.json) and the original [project allowance](tools/cuda_stack/cuda_stack_allowlist.json). Each executable must have zero new or increased stack or local allocations and at most 40 inherited exceptions. The W9 ceilings came from both W9 binaries verified against their [recorded hashes](docs/waves/WAVE_9_FINAL_SUMMARY.md#deliverable). Verify the [scope of the evidence](FINAL_SUMMARY.md#evidence-and-limits) before drawing conclusions about the live route.

## Live safety and input checks

Use the owner's production idle, rollback and thermal controls. Give production priority, inspect service and rollback dependencies and reserve the RTX exclusively before any live invocation. Retain the 60 W limit. Start each measured arm at or below 54.0 °C. Allow up to 90 seconds of idle cooldown. Defer a still-hot arm and record it as unmatched. Keep the system's cooling guard active. Never evict another process or alter the pinned artifacts to fit. Mount only the selected, owner-verified files, readable by container UID 1000. Verify artifact identity against the production inventory as well as checking these sizes.

| File under `/weights` | Bytes |
|---|---:|
| `Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix.infernix` | 22,827,107,584 |
| `Qwen4-35B-A3B-NVFP4-Infernix.infernix.ngram` | 20,480,462,848 |
| `Qwen4-35B-A3B-DFlash2-Infernix.infernix` | 549,497,344 |

The production guard must signal idle and provide a fresh numeric temperature in °C before each arm, including the scorer. Compare fractional values with awk. Apply the 90-second deadline to the owner's idle and thermal event wait. On timeout, record the arm and defer. Never relax the guard, probe the RTX during offline work or use a delay loop.

```bash
: "${temp:?fresh reading from the owner thermal guard required}"
awk -v t="$temp" 'BEGIN { exit !(t ~ /^[0-9]+([.][0-9]+)?$/ && t+0 <= 54.0) }' || exit 1
```

### Device oracles for the reserved window

Run the built synthetic checks first in a separately audited rootless development container. Use the verified devel manifest from `tests/offline/images.sh`, `--pull=never`, stock seccomp, read-only root, no network or port, and the same source and build mounts as the offline wrapper. Bind CDI **only in the owner's live window**. Keep the driver provided by CDI and use the exact binaries from this build. Record the ID, mounts, actual port output, exit and removal. With no model files mounted, run the following inside that container.

```bash
set -euo pipefail
export TMPDIR=/build INFERNIX_SSD_ONLY_WEIGHTS=1 INFERNIX_DRAFT_EXPERT_PRUNE=0
op=/build/tests/offline/astra_ple
"$op" --list
for family in candidate_selector tap_inv_rms packed_verify embedding_expand4 embedding_masked_block ple gated_delta_net_replay_record_conv context_kv_materialize offloaded_moe_layer gdn_control gdn_pair shared_down_pair speculative_round resident_moe linear_swiglu_q8_a16; do
    "$op" "$family"
done
"$op" gated_delta_net --prefill-conv
INFERNIX_RTX_PLE_VECTOR=0 "$op" ple
for codec in int8 k8v4 nvfp4; do "$op" qsa --part "$codec"; done
/build/tests/offline/astra_vision_file
bash /src/tests/offline/workspace.sh /build/tests/offline/astra_arena
```

Require exit zero for every case, including graph replay. Exit 77 fails this gate. Leave `INFERNIX_RTX_GDN_CONTROL` and `INFERNIX_RTX_GDN_CONTROL_PAIR` unset for all primary comparisons. The synthetic test calls the Op directly. Investigate the two opt-ins only in separate authorized diagnostic arms after the device oracles pass. First enable only the main switch, then both. For each width check eager and captured execution with a changing producer and poisoned scratch. Repeated cold and warm starts, finite logits and production parity are required before considering a change of default.

* Run `gdn_control` at every T from 2 through 16. Verify the full BF16 control matrix against the dyadic FP64 oracle, independently decoded parent samples within the reduction criterion and every replay, z and control bit against composition. Run `gdn_pair` with `INFERNIX_RTX_GDN_DIRECT_GROUP` separately set to 1 and 0, checking both gates and padded widths.
* In `offloaded_moe_layer` cover the shared score at T=9, 11, 16, 129 and 1,536, the neighboring fallbacks and the pruned exclusion. Check ties, sorted IDs, weights, shared gate, counts, entry mapping and replay on changed input. With `qsa --part nvfp4` check the transformed in-place query after the required BF16 cast, output bits against ordinary split attention and the decoded FP64 oracle for 1–8 columns. Include packed 3+1 and 5+3.
* For the joint convolution and gate prepare, compare 512, 513, 1,039 and 1,536 columns under both accumulation policies with the FP64 recurrence. Check exact history, V, guard regions and composed output and state bits.
* For `tap_inv_rms`, check the represented four-stream residuals, row-pitched mean and untouched guards exactly, and the per-stream inverse RMS within 2e-6 relative to FP64. Exercise top-eight and precombined BF16 with 256, 257 and 1,536 columns.
* Exercise identity, reversed and identity graph replays across the packed layouts. Check physical prefixes, frontiers, unused suffixes and unmodified selector data. Check shortened and full-pitch sparse laws in tokenwise and block acceptance. Verify the independent confidence plane and equality of sampled IDs and laws with it off and on.
* Keep the GDN recording, shared pack, Q8 SwiGLU, QSA, context KV, resident routing, scatter, vector and offset PLE, masked embedding and both rotation bases in the run. Use the independent arithmetic oracles and exact represented state and byte checks. The workspace probe checks synthetic capacity only.

## Isolated live server

The following Bash example uses the packaged binary and the [tested argument vector](tests/offline/profile.sh). Set `WEIGHTS` to the explicit approved directory. Use one shell for setup, the owner harness and cleanup. The trap removes only this test container. Apply the same thermal and production checks separately for the server and scorer. The example verifies the delivered digest and ID. For an intentional rebuild substitute the locally verified pair and label the run as a separate build. Private inventory must exclude prompts, responses, credentials and environment dumps.

```bash
set -euo pipefail
umask 077
source tests/offline/images.sh
source tests/offline/profile.sh
: "${WEIGHTS:?set the pinned artifact directory}"
[[ $(podman info --format '{{.Host.Security.Rootless}}') == true ]]
podman info --format '{{json .Host.Security}}' | grep -Eq '"seccompEnabled":[[:space:]]*true'
root=$(podman info --format '{{.Store.GraphRoot}}')
mkdir -p .local/astra
log=$(mktemp .local/astra/live.XXXXXXXX)
name=infernix-astra-w10-$$
digest=$(podman image inspect --format '{{.Digest}}' "$ASTRA_TAG")
[[ $digest =~ ^sha256:[0-9a-f]{64}$ ]]
[[ $digest == sha256:52c4a4d901c7628fcabe352f93aa64a9a6e8b9a04aa0b4010fb0d2d1a6e0ab7e ]]
pin="${ASTRA_TAG%:*}@$digest"
[[ $(podman image inspect --format '{{.Digest}}' "$pin") == "$digest" ]]
[[ $(podman image inspect --format '{{.Id}}' "$pin") == ad0e2bb38c2fcf297fa03d1a1e96de0a6fffac7ef59ddede3fe389003c38d21c ]]
{
  date -u
  echo "Qwen4 Infernix $name $ASTRA_TAG $pin"
  podman image inspect --format '{{.Id}}' "$pin"
  df -h / "$root"
  podman images --no-trunc --format '{{.Repository}}:{{.Tag}} {{.ID}} {{.Digest}}'
  podman ps -a --format '{{.Names}} {{.Image}} {{.Status}}'
} >>"$log"
[[ $(stat -Lc %s "$WEIGHTS/$model") == 22827107584 ]]
[[ $(stat -Lc %s "$WEIGHTS/$ple") == 20480462848 ]]
[[ $(stat -Lc %s "$WEIGHTS/$draft") == 549497344 ]]
base=(--pull=never --init --network=none --read-only --log-driver=none
      --user=1000:1000 --device=nvidia.com/gpu=0 --cap-drop=ALL
      --security-opt=no-new-privileges --security-opt=label=disable
      --memory=7168m --memory-swap=7168m --pids-limit=256 --ulimit=memlock=-1:-1
      --tmpfs=/tmp:rw,nosuid,nodev,size=128m --env=HOME=/tmp
      --env=INFERNIX_DRAFT_EXPERT_PRUNE=0 --env=INFERNIX_EXPERTS_ON_GPU=1
      --env=INFERNIX_SSD_ONLY_WEIGHTS=1 --env=INFERNIX_TMP_NO_UNIVER_TREES=1
      --env=INFERNIX_VISION_HEADROOM_MIB=64
      -v "$WEIGHTS/$model:/weights/$model:ro" -v "$WEIGHTS/$ple:/weights/$ple:ro")
finish_astra_trial() {
  local rc=$?
  trap - EXIT
  if [[ -n ${cid:-} ]]; then
    podman rm -f "$cid" >>"$log" || rc=1
    if podman container exists "$cid"; then rc=1; fi
  fi
  { date -u; echo "exit $rc, package retained"; df -h / "$root"; } >>"$log"
  exit "$rc"
}
cid=
trap finish_astra_trial EXIT
cid=$(podman create --name "$name" "${base[@]}" -v "$WEIGHTS/$draft:/weights/$draft:ro" \
      "$pin" "${serve_args[@]}")
podman inspect --format '{{.Id}} {{range .Mounts}}{{.Source}} -> {{.Destination}} rw={{.RW}} {{end}}' "$cid" >>"$log"
echo 'tmpfs /tmp rw, internal 127.0.0.1:18017/tcp' >>"$log"
podman start "$cid" >>"$log"
published=$(podman port "$cid")
printf 'publication %s\n' "${published:-none}" >>"$log"
[[ -z $published ]]
pid=$(podman inspect --format '{{.State.Pid}}' "$cid")
[[ $pid -gt 0 ]]
grep -Eq '^Seccomp:[[:space:]]+2$' "/proc/$pid/status"
# Run the owner's HTTP client inside this network namespace, then exit this shell.
# podman unshare nsenter --net="/proc/$pid/ns/net" -- <client and its arguments>
```

Wait for READY and use `http://127.0.0.1:18017` inside the namespace with the packaged executable. Confirm the shared pool, 6,291,456 two-way GPU PLE slots, 16 available positional workers and 866 MiB of planned host Clock including metadata (the diagnostic truncates 866.17578125 MiB). For the way-major control expect 853 MiB. A zero slot count means this run did not exercise the requested generation tier.

On the normal chain, require `SSD_pool_reason=lead` or an earlier `startup` decision. Expect zero automatic AIO submissions and stalls during requests. Confirm real `pread_reads` on misses. Check for zero `SSD_admit_errors` and inspect `SSD_warm_errors`. Count admission work separately from GPU waiting. A cold startup which cancelled its walk can have fewer than the full number of samples. Compare the first vision call both before and after text traffic. Record time to READY separately from load and capture.

## Quality and resource gates

- [E] Require finite warmup and logits and exact choices for all three production `/v1/decide` cases. Preserve response precision, check bit-identical probabilities against the matching reference and report maximum absolute error at `1e-16` resolution. Check greedy math, text, structured tool arguments, reasoning efforts `none`, `low`, `high`, `xhigh`, streams and two-image vision.
- Test each lane alone and concurrently in both orders. Exercise mixed greedy/sampled pairs, an anchor-only final row, stops, cancellations and partial commits. Check the survivor's first solo allowance and restoration into either physical slot. For guarded reversals compare `INFERNIX_RTX_PAIR_ORDER=1` with `=0`, including the original and shortened sparse pitch. Require equivalent row IDs, proposal laws and licensed prefixes for fixed draws and widths. The off control exchanges the device rows. Only the on path promises immutable selector storage.
- [M] W9 Astra found the 100K marker but scored 0/2 on paired long, while W9 Opus found the solo marker and scored 1/2 paired. [E] Require the 100K marker and both independent 75K markers without leakage. Record own and foreign presence separately for each lane, prompt/output counts, stop reasons, marker positions and first differing indices. The aggregate flag can fail from omission alone. Omit raw markers and request text from records. Run both orders with shared and distinct prefixes, fresh and reused state, warmed captures and at least three repeats. Compare greedy tokens and committed state with the rectangular route. Isolate `INFERNIX_RTX_ORDERED_MOE=1` in a separate diagnostic. Separate sampled quality from greedy recall and verify request invariance with `--reproducible`.

- Run the scorer **after removing the server**, under the same rootless, pinned, read-only isolation and cleanup. In a fresh shell reuse the setup above through `trap finish_astra_trial EXIT` with a fresh name and log. Replace the server creation and start with the following scorer block. Bind `$PWD/eval/corpora/perplexity-1m` to `/corpus:ro` and a private empty directory writable by the mapped UID to `/results:rw`. Use `--entrypoint=/usr/local/bin/infernix-perplexity` before the pin and these arguments after it. Record both mounts, no internal port, actual `podman port` output and the scorer exit status.

```bash
score_args=("/weights/$model" --ngram-volume "/weights/$ple"
    --corpus /corpus/manifest.json --context 4096 --stride 2048
    --prefill-chunk 1536 --expert-a4-activations --kv-dtype nvfp4 --output /results)
corpus="$PWD/eval/corpora/perplexity-1m"
[[ -s $corpus/manifest.json ]]
results=$(mktemp -d "$PWD/.local/astra/ppl.XXXXXXXX")
podman unshare chown 1000:1000 "$results"
cid=$(podman create --name "$name" "${base[@]}" --entrypoint=/usr/local/bin/infernix-perplexity \
      -v "$corpus:/corpus:ro" -v "$results:/results:rw" "$pin" "${score_args[@]}")
podman inspect --format '{{.Id}} {{range .Mounts}}{{.Source}} -> {{.Destination}} rw={{.RW}} {{end}}' "$cid" >>"$log"
published=$(podman port "$cid")
printf 'tmpfs /tmp rw, internal port none, publication %s\n' "${published:-none}" >>"$log"
[[ -z $published ]]
start_status=0
podman start --attach "$cid" || start_status=$?
code=$(podman inspect --format '{{.State.ExitCode}}' "$cid")
printf 'scorer exit %s\n' "$code" >>"$log"
[[ $code == 0 && $start_status == 0 ]]
podman unshare test -s "$results/report.json"
```

Use the identical fixed corpus, stride, chunk, token counts, KV and activation policy for the approved `9891ac7` scorer/reference. Compare token-weighted overall PPL from aggregate NLL. Require `100 * (candidate / baseline - 1) <= 0.15`. Report per-domain changes. A quick subset is diagnostic only. A missing matching reference leaves the gate open.

- [E] Record peak card memory through startup, graph capture, both lanes, longest contexts and vision. Require ≤23,550 MiB on the card, cgroup `memory.peak` ≤5,950 MiB under the 7,168 MiB hard limit, no OOM or spill and a 163,840-token shared pool. The RAM goal is ≤5,850 MiB. Require warm boot to READY within 16 s and two-image vision within 1.00 s. Read the cgroup before container removal and record `memory.events` and available VRAM. A planner allowance cannot establish either peak. Remove each trial by ID even on failure. Preserve data, production, rollback, shared bases and the requested image. Check remaining storage and update the trial record.

## Matched performance comparison

Use the verified W9 Astra product `f44e6ba7` from `7baa4c5a` as arm A and W10 Astra as B. The W9 pin is `localhost/infernix-qwen4-astra@sha256:2c285af0b59b10ae898ec08d36176029673216a2a1567ebe94e663499fbfdd60` with ID `4500c599e958390bf94744fb15e3a41a616e8e1396f364001308fca8cb7e2190`. For a separate comparison use W9 Opus `b9dce4f9` at `localhost/infernix-qwen4-opus@sha256:1cd4c830f634859b33f3c5795579ad03b58fd3cfd749d23bb44b81755d8c2a66` with ID `930000ad7397e0d8fcd2e5038bfde3594673b64e45d8801550a3813a8a282320`. Use each arm's own tag, checked pin and ID in the setup. Apply the same guards, mounts and cleanup. Production `9891ac7` remains the parity and PPL reference.

Alternate ABBA and BAAB. Fix input IDs, output budgets, seed, sampler, concurrency, prefix reuse, temperature band, storage pressure and capture state. Separate fresh process, first capture, warmed work and verified physical cold I/O. A new process resets the PLE directories but cannot establish a cold SSD. Do not drop global caches. Record starts, failures, timeouts, unmatched arms, paired medians, ranges, wins and worst change by workload. Keep uncached input counts and completed output counts for both arms.

The Wave 9 leaderboard measured Astra first and Opus second on 28 December. Its storage and clock conditions differed. Rates are tokens/s. [E] entries are live objectives only.

| Workload | Astra W9 [M] | Opus W9 [M] | Astra W10 target [E] |
|---|---:|---:|---|
| 4K / 25.6K / 51.2K prefill | 6,129.4 / 6,009.9 / 5,860.8 | 5,882.1 / 5,802.0 / 5,823.9 | ≥6,250 / ≥6,150 / ≥6,050 |
| Short C1 prose / code averages | 94.33 / 202.92 | 130.38 / 245.18 | ≥145, aim 150 / ≥265 |
| Prose clock / camping | 86.21 / 102.45 | 138.22 / 122.53 | Report both |
| Short C2 wall / server aggregate | 191.66 / 513.06 | 181.53 / 525.35 | ≥205, aim 218 / ≥565 |
| 100K C1 prefill / generation / needle | 5,737.6 / 157.65 / True | 5,510.3 / 131.25 / True | Report prefill, ≥157 and True, defend 157.65 |
| 2×75K prefill / wall generation / needles | 5,663.9 / 127.87 / 0 of 2 | 5,389.9 / 184.19 / 1 of 2 | Report prefill, ≥210 and 2 of 2 |
| Ready / two-image latency | 21 s / 2.43 s | 15 s / 1.10 s | Warm ≤16 s / ≤1.00 s |
| Peak VRAM / container RAM in MiB | 23,450 / 6,005.3 | 23,450 / 6,105.4 | ≤23,550 / ≤5,950, goal ≤5,850 |
| Peak temperature / median SM frequency | 71.9 °C / 952 MHz | 77.2 °C / 930 MHz | Match storage state, clocks and temperature at 60 W |

Match the archived harness metrics. Average the two short C1 cases per category and show each short C2 repetition as well as their mean. For short C2 divide completed output tokens by the common start-to-last-finish interval. Long C2 divides total prompt tokens by the larger time to first token and total output by wall time minus that larger time to first token. The server metric sums the two reported lane rates. Report both lane finish times, time to first token, server decode, total accepted divided by total offered drafts, and counts per lane. Sample board power, clocks, temperature and power-limit flags over the same token interval. Integrate board power over time and divide by actual uncached input or completed output tokens for that phase.

### Attribute acceptance and PLE traffic

Use the owner's live telemetry filter on the attached process stream. The example disables persistent container logging. Attach the filter with `podman attach --no-stdin --sig-proxy=false "$cid"` before sending work. Retain only aggregate counters and time/resource samples. Run readiness and the owner client inside the isolated network namespace.

1. For a diagnostic arm enable `INFERNIX_RTX_PLE_CENSUS=1` on both fresh processes. Reconcile [row and block counters](ARCHITECTURE.md#reading-a-requests-ple-line) over the complete run. Report demand and warm traffic, unused hints, anchor time and exposed join, gate waits and the coldest request. Separate first-use demand from scan replacements and host hits. Count `SSD_warm_reads` once per volume, separate `warm_reads` and reconcile issued and consumed anchors. W10 `candidate_plans`, `candidate_matches` and `candidate_errors` count CPU work only. W9 physical candidate page counters do not apply. Check `solo_depth`, `solo_reached` and `solo_reject` by rank and compare `io_saved`, `io_added`, `rank_saved` and `rank_added`. Those counts compare alternative decisions on the same history.
2. Isolate deferred versus inline admission with the same dispatch policy. Compare proactive pool selection with `INFERNIX_RTX_PLE_LEAD_POOL=0` and the same confirmed lead. To compare hybrid with split issue use that reactive setting for both arms and record the first latch reason. A latched pair of arms cannot isolate an AIO difference. Compare `INFERNIX_RTX_PLE_PACK_CLOCK=0` with packing on at equal capacity, tracking high-water RAM and hit counts. Then compare automatic issue with explicit `INFERNIX_RTX_PLE_PREAD_THREADS=0`, `8` and `16`. Establish actual device queue depth and service times from owner-approved aggregate storage counters during the same window. For the W9 problem cases 11–13 and 19–21, record deltas of the cumulative volume counters, elapsed reader time, actual gate wait, p90, maximum and total work per completed token. An explicit AIO override bypasses feedback. Its monitored counters alone cannot diagnose stalls. Treat overlapping thread times separately. Compare lookahead off and on, including cancellation, warm misses, and startup.
3. For prose and long contexts report `chained` against the 0–2 historical range, `guarded`, `repeated`, `k1_2`, `k6_7`, `trimmed`, `packed`, `saved_cols`, accepted/offered and each rejection rank. Keep strong code separate. Verify C2 collapse, reversed order, anchor-only tails and the first resumed solo call.
4. Use the [ablation table](ARCHITECTURE.md#ablations) on fresh processes, one factor at a time. Keep the profile, prefix budget, vision, KV capacity and zero pruning fixed. For the solo comparison hold the workload fixed, isolate elapsed versus logical pricing and then isolate rank correction. Compare identical committed output lengths and report trajectory differences. The archived driver is greedy with seed 713. Verify the actual sampler in the measured harness. If the first target or proposal differs, test `INFERNIX_RTX_PACK_TAIL=0` and `INFERNIX_RTX_DFLASH_EMBED=0` independently before attributing the difference to the price. Compare equal useful work before attributing a speedup.
5. For unresolved attribution only, NSYS can trace an authorized model run. NCU must use synthetic inputs and synthetic parameters only. Never load a model in the NCU process.
