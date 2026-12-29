"""Offline verification of bench/rtx_needle_audit.py (no network, no GPU)."""

import importlib.util
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "bench" / "rtx_needle_audit.py"


def main() -> int:
    spec = importlib.util.spec_from_file_location("rtx_needle_audit", SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    n0, n1 = mod.NEEDLES
    assert mod.verdict(f"Token: {n0}", 0) == "recall"
    assert mod.verdict(f"Token: {n1}", 1) == "recall"
    assert mod.verdict(f"Suffix {n0[-4:]} only", 0) == "garbled"
    assert mod.verdict("No marker found", 0) == "miss"
    assert mod.verdict(f"Leaked {n1}", 0) == "bleed"
    assert mod.verdict(f"Both {n0} and {n1[-4:]}", 0) == "bleed"
    assert mod.verdict(f"Other tag {mod.SALT_BASE}A", 1) == "bleed"

    p0 = mod.make_long_prompt(75000, mod.SALTS[0], n0, 36.0)
    p1 = mod.make_long_prompt(75000, mod.SALTS[1], n1, 36.0)
    assert n0 in p0 and n1 not in p0
    assert n1 in p1 and n0 not in p1

    out = subprocess.check_output([sys.executable, str(SCRIPT), "--dry-run", "--repeats", "2"], text=True)
    lines = [ln for ln in out.splitlines() if ln.strip()]
    assert len(lines) == 8, f"expected 8 plan lines, got {len(lines)}"
    for arm in ("solo-A", "solo-B", "pair-AB", "pair-BA"):
        assert any(ln.startswith(arm + " ") for ln in lines), f"missing arm {arm}"
    print("PASS bench/rtx_needle_audit.py offline verdict & dry-run contract verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
