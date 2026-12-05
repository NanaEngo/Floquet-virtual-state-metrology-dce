#!/usr/bin/env python3
"""Derive the tabulated DCE operating point from the archived scan.

``data/dce_optimum_final.json`` is cited by the manuscript but had no producer in
the active tree. Its content is the maximum of ``data/dce_optimum_scan.json``, so
it is rebuilt here from that scan and checked against the archived file: if the
two disagree the script aborts rather than quietly replacing a published number.

Output: ``data/dce_optimum_final.json`` (rewritten, with a provenance block).
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCAN = ROOT / "data" / "dce_optimum_scan.json"
TARGET = ROOT / "data" / "dce_optimum_final.json"
TOLERANCE = 1e-6


def main() -> int:
    """Rebuild the operating point and assert agreement with the archive.

    Returns:
        int: 0 when the file is written.
    """
    rows = json.loads(SCAN.read_text())
    best = max(rows, key=lambda row: row["qfi_peak"])
    archived = json.loads(TARGET.read_text())

    fact = {
        "eta": float(best["eta"]),
        "gd": float(best["gd"]),
        "qfi_peak": float(best["qfi_peak"]),
    }
    checks = {
        "eta": abs(fact["eta"] - archived["best_point"]["eta"]),
        "gd": abs(fact["gd"] - archived["best_point"]["gd"]),
        "qfi_peak": abs(fact["qfi_peak"] - archived["best_point"]["qfi_peak"]),
    }
    for key, deviation in checks.items():
        assert deviation < TOLERANCE, (
            f"{key}: scan maximum {fact[key]:.10g} != archived "
            f"{archived['best_point'][key]:.10g} (deviation {deviation:.2e})")

    archived["best_point"] = fact
    archived["provenance"] = {
        "producer": "scripts/derive_dce_optimum_final.py",
        "inputs": "data/dce_optimum_scan.json",
        "rule": "argmax of the peak QFI over the fixed-detuning scan",
        "archived_deviation": checks,
    }
    TARGET.write_text(json.dumps(archived, indent=2) + "\n")
    print(f"operating point eta={fact['eta']:.4f} gd={fact['gd']:.5f} "
          f"qfi={fact['qfi_peak']:.2f}; deviations {checks}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
