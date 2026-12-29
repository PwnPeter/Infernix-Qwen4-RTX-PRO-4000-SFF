#!/usr/bin/env python3
"""Live long-context needle audit for the two-lane RTX profile (Wave 9, run by the owner only).

The archived Wave 2 driver scores the 2x75K C2 test as `own needle present and other needle absent`
per lane, and reports `no_cross_lane_bleed` as the conjunction of the two lanes. A false flag
therefore cannot distinguish a retrieval miss, a garbled token or a real cross-lane leak. This tool
separates them on the same synthetic archives (same generator, salts 901/902, needles
RTX-NEEDLE-900A-7491 / RTX-NEEDLE-900B-8832, greedy, seed 713):

  arms   solo-A, solo-B (one request alone), pair-AB and pair-BA (both lanes released together by a
         barrier, in both submission orders), each repeated --repeats times
  verdict per reply: recall (exact own needle), garbled (own 4-digit suffix or archive tag without
         the exact needle), miss (neither), bleed (the other archive's needle or suffix appears)

Run it against an already started server (it never starts one). Repeat with the server restarted
with INFERNIX_RTX_ORDERED_MOE=1 to separate the inherited relaxed BF16 atomic MoE combine of wide
prefill chunks from the rest of the profile. A leak is established only by a `bleed` verdict; a
paired miss whose solo arm recalls is a concurrency-dependent result, not yet a leak.

  python3.11 bench/rtx_needle_audit.py --base-url http://127.0.0.1:8080 --out /tmp/needles.json
  python3.11 bench/rtx_needle_audit.py --dry-run     # print the plan, no network
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from threading import Barrier
import time
import urllib.request

SALT_BASE = 900
NEEDLES = (f"RTX-NEEDLE-{SALT_BASE}A-7491", f"RTX-NEEDLE-{SALT_BASE}B-8832")
SALTS = (SALT_BASE + 1, SALT_BASE + 2)


def make_long_prompt(target_tokens, salt, needle, tok_per_line):
    """The archived driver's generator, verbatim in content, so verdicts are comparable."""
    lines_needed = max(50, int((target_tokens - 80) / tok_per_line))
    mid = lines_needed // 2
    lines = [f"Synthetic telemetry archive {salt} (do not cache across runs)."]
    for i in range(lines_needed):
        if i == mid:
            lines.append(f"CRITICAL AUDIT MARKER: The verification token for archive {salt} is {needle}. Remember it exactly.")
        else:
            lines.append(
                f"Entry {salt}-{i:05d}: pump {(i * 7 + salt) % 29} flow {110 + (i * 13) % 89} L/min; "
                f"temp {21 + (i * 5) % 41} C; delta {(i * 11) % 97} kPa."
            )
    lines.append(
        f"\nTask: First state the exact CRITICAL AUDIT MARKER verification token for archive {salt}, "
        "then write a structured 350-word technical summary of the telemetry monitoring protocol."
    )
    return "\n".join(lines)


def verdict(text, lane):
    own, other = NEEDLES[lane], NEEDLES[1 - lane]
    if other in text or other[-4:] in text or f"{SALT_BASE}{'BA'[lane]}" in text:
        return "bleed"
    if own in text:
        return "recall"
    if own[-4:] in text or f"{SALT_BASE}{'AB'[lane]}" in text:
        return "garbled"
    return "miss"


def body(prompt, max_tokens):
    return {
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "seed": 713,
        "reasoning_effort": "none",
        "chat_template_kwargs": {"enable_thinking": False},
        "prompt_cache_options": {"mode": "explicit"},
        "max_tokens": max_tokens,
    }


def chat(base_url, payload, timeout):
    req = urllib.request.Request(f"{base_url}/v1/chat/completions", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        reply = json.loads(resp.read())
    text = reply["choices"][0]["message"].get("content") or ""
    return text, reply.get("usage", {}), time.monotonic() - t0


def plan(repeats):
    arms = [("solo-A", (0,)), ("solo-B", (1,)), ("pair-AB", (0, 1)), ("pair-BA", (1, 0))]
    return [(name, lanes, r) for r in range(repeats) for name, lanes in arms]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default="http://127.0.0.1:8080")
    ap.add_argument("--target-tokens", type=int, default=75000)
    ap.add_argument("--tok-per-line", type=float, default=36.0)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--timeout", type=float, default=900.0)
    ap.add_argument("--out", default="")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.repeats < 1:
        ap.error("--repeats must be at least 1")
    prompts = [make_long_prompt(args.target_tokens, SALTS[i], NEEDLES[i], args.tok_per_line) for i in (0, 1)]
    steps = plan(args.repeats)
    if args.dry_run:
        for name, lanes, r in steps:
            print(f"{name} repeat={r} lanes={','.join('AB'[i] for i in lanes)} "
                  f"chars={'+'.join(str(len(prompts[i])) for i in lanes)} max_tokens={args.max_tokens}")
        return 0
    results = []
    for name, lanes, r in steps:
        barrier = Barrier(len(lanes), timeout=30)

        def run(lane):
            barrier.wait()
            return chat(args.base_url, body(prompts[lane], args.max_tokens), args.timeout)

        with ThreadPoolExecutor(max_workers=len(lanes)) as pool:
            replies = list(pool.map(run, lanes))
        for lane, (text, usage, seconds) in zip(lanes, replies):
            row = {"arm": name, "repeat": r, "lane": "AB"[lane], "verdict": verdict(text, lane),
                   "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
                   "seconds": round(seconds, 3), "head": text[:160]}
            results.append(row)
            print(json.dumps(row), flush=True)
    summary = {}
    for row in results:
        summary.setdefault(row["arm"], {}).setdefault(row["verdict"], 0)
        summary[row["arm"]][row["verdict"]] += 1
    print(json.dumps({"summary": summary}, indent=2))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"results": results, "summary": summary}, f, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
