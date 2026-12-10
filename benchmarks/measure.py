#!/usr/bin/env python3
"""Measure server-native prefill and decode on the private recipe container."""

import argparse
import json
from pathlib import Path
from statistics import median
import subprocess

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


def measure(prompt, max_tokens):
    seen = {row["id"] for row in metrics()}
    payload = {
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "seed": 713,
        "reasoning_effort": "none",
        "chat_template_kwargs": {"enable_thinking": False},
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": max_tokens,
    }
    subprocess.run([SERVE, "chat"], input=json.dumps(payload).encode(),
                   stdout=subprocess.DEVNULL, timeout=305, check=True)
    rows = [row for row in metrics() if row["id"] not in seen]
    if len(rows) != 1 or rows[0]["reused"]:
        raise RuntimeError("Expected one uncached receipt. Run against an idle benchmark container.")
    row = rows[0]
    return {key: row[key] for key in (
        "prompt_tokens", "output_tokens", "prefill_tok_s", "decode_tok_s",
        "drafts_accepted", "drafts_offered",
    )}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reverse", action="store_true", help="Reverse the four decode prompts")
    args = parser.parse_args()
    measure("Explain in a few paragraphs how a paper mill works.", 64)
    prefill = measure(PREFILL, 32)
    order = reversed(PROMPTS) if args.reverse else PROMPTS
    rows = {name: measure(prompt, 384) for name, prompt in order}
    if any(row["output_tokens"] != 384 for row in rows.values()):
        raise RuntimeError("Every decode sample must produce exactly 384 tokens")
    summary = {genre + "_tok_s": median(row["decode_tok_s"] for name, row in rows.items()
                                       if name.startswith(genre + "-")) for genre in ("prose", "code")}
    print(json.dumps({"summary": summary, "prefill": prefill, "decode": rows}, indent=2))


if __name__ == "__main__":
    main()
