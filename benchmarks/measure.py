#!/usr/bin/env python3
"""Measure server-native prefill and decode on the private recipe container."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from statistics import median
import subprocess
from threading import Barrier
import time

SERVE = Path(__file__).resolve().parents[1] / "scripts" / "serve.sh"
PROMPTS = [
    ("prose-clock", "Describe in detailed, continuous prose the operation of a small hydraulic water clock, including calibration, measurement errors, and a concrete example. Write at least 400 words."),
    ("code-timetable", "Write at least 70 lines of self-contained Python for a deterministic public transport timetable simulator, including tests and a usage example. Begin directly with the source."),
    ("prose-camping", "Write a vivid scene of at least 600 words in which two old friends shelter from a summer storm on a remote walking trail. Begin directly with the opening sentence, vary the rhythms, and develop a small conflict."),
    ("code-geometry", "Write a self-contained Python 3 module for a vector drawing editor that supports rectangle, polygon and circle shapes, hit-testing, bounding boxes, undo and unit tests. Include type hints. Start directly with imports and give at least 80 lines."),
]
PREFILL = "Read these synthetic equipment log entries. " + "\n".join(
    f"Record {i}: station {i % 13} inspected {7 * i % 37} valves; pressure {53 + (13 * i) % 80} kPa."
    for i in range(175)
) + "\nList the three units explicitly used in this excerpt or state when one is absent."


def metrics():
    return json.loads(subprocess.check_output([SERVE, "metrics"], timeout=15))["requests"]


def request_body(prompt, max_tokens):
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


def measure(prompt, max_tokens):
    seen = {row["id"] for row in metrics()}
    payload = request_body(prompt, max_tokens)
    payload.update(stream=True, stream_options={"include_usage": True})
    stream = subprocess.check_output([SERVE, "chat"], input=json.dumps(payload).encode(), timeout=305)
    pieces = []
    for line in stream.splitlines():
        if line.startswith(b"data:") and line[5:].strip() != b"[DONE]":
            event = json.loads(line[5:])
            if "error" in event:
                raise RuntimeError("The server returned a stream error")
            for choice in event.get("choices", []):
                pieces.append(choice["delta"].get("content") or "")
    text = "".join(pieces)
    if not text.strip():
        raise RuntimeError("Expected visible text in the event stream")
    rows = [row for row in metrics() if row["id"] not in seen]
    if len(rows) != 1 or rows[0]["reused"]:
        raise RuntimeError("Expected one uncached receipt. Run against an idle benchmark container.")
    row = rows[0]
    receipt = {key: row[key] for key in (
        "prompt_tokens", "output_tokens", "prefill_tok_s", "decode_tok_s",
        "drafts_accepted", "drafts_offered",
    )}
    receipt["output_sha256"] = hashlib.sha256(text.encode()).hexdigest()
    return receipt


def two_clients():
    """Include client and Podman overhead. Verify both requests generated the full budget."""
    seen = {row["id"] for row in metrics()}
    start = Barrier(2, timeout=10)

    def request(prompt):
        body = request_body("For this new task, follow the brief exactly. " + prompt, 256)
        start.wait()
        return json.loads(subprocess.check_output([SERVE, "chat"], input=json.dumps(body).encode(), timeout=305))

    with ThreadPoolExecutor(max_workers=2) as pool:
        begin = time.monotonic()
        replies = list(pool.map(request, [prompt for _, prompt in PROMPTS[-2:]]))
        elapsed = time.monotonic() - begin
    rows = [row for row in metrics() if row["id"] not in seen]
    if len(rows) != 2 or any(row["reused"] or row["output_tokens"] != 256 for row in rows):
        raise RuntimeError("Expected two uncached 256-token completions")
    if not all(reply["choices"][0]["message"]["content"].strip() for reply in replies):
        raise RuntimeError("Both clients must receive visible text")
    return {"wall_seconds": elapsed, "aggregate_tok_s_including_podman": 512 / elapsed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reverse", action="store_true", help="Reverse the four decode prompts")
    parser.add_argument("--two-clients", action="store_true", help="Also measure two simultaneous Podman clients")
    args = parser.parse_args()
    measure("Explain in a few paragraphs how a paper mill works.", 64)
    prefill = measure(PREFILL, 32)
    order = reversed(PROMPTS) if args.reverse else PROMPTS
    rows = {name: measure(prompt, 384) for name, prompt in order}
    if any(row["output_tokens"] != 384 for row in rows.values()):
        raise RuntimeError("Every decode sample must produce exactly 384 tokens")
    summary = {genre + "_tok_s": median(row["decode_tok_s"] for name, row in rows.items()
                                       if name.startswith(genre + "-")) for genre in ("prose", "code")}
    offered = sum(row["drafts_offered"] for row in rows.values())
    accepted = sum(row["drafts_accepted"] for row in rows.values())
    summary["draft_acceptance"] = accepted / offered if offered else None
    result = {"summary": summary, "prefill": prefill, "decode": rows}
    if args.two_clients:
        result["two_clients"] = two_clients()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
