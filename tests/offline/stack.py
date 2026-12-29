"""Check both RTX products against the project limits and measured Gemini Wave 12 ceilings."""

import json
import sys
from pathlib import Path

from check_cuda_stack import DEFAULT_ALLOWLIST, check, parse_resource_usage


def main(directory: Path) -> int:
    # Both Gemini W12 binaries had the same nonzero maxima. Missing names have a
    # zero ceiling, including names with unused slack in the project list.
    baseline = json.loads(Path(__file__).with_name("sm120a_stack_wave12.json").read_text())
    allowed = json.loads(DEFAULT_ALLOWLIST.read_text())
    failed = False
    for product in ("infernix-serve", "infernix-perplexity"):
        report = directory / f"{product}.res"
        text = report.read_text()
        functions = text.count(" Function ")
        if (text.count("Fatbin elf code:") != 74 or not functions or
                functions != text.count("STACK:") or functions != text.count("LOCAL:")):
            raise SystemExit(f"{product}: incomplete cuobjdump resource report")
        kernels = parse_resource_usage(text, report)
        regressions = check(kernels, baseline)
        over = check(kernels, allowed)
        print(f"{product}: {len(kernels)} symbols, {len(over)} over project limits, "
              f"{len(regressions)} new or increased STACK/LOCAL vs Gemini Wave 12")
        if regressions or len(over) > 13:
            failed = True
            for error in regressions or over:
                print(error, file=sys.stderr)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
