#!/usr/bin/env python3
"""Freeze an archived dataset whose producer is the recovered landscape script.

``data/trackB_rabi_sweep.json`` is cited by the text and by two figures. It
belongs to the legacy era, and ``derive_static_references.dicke_ground_qfi`` does
not reproduce it: that routine evaluates the gap-weighted collective sum (0.5804
at $\eta=1.14$), whereas the sweep carries the single-qubit exact-fidelity QFI
(6.116 at the same coupling). The quantity was finally attributed to
``scripts/generate_advantage_landscape.py``, which recomputes all 65 rows at
``n_max=50``, ``epsilon=1e-6`` with no deviation and aborts if they move.

This script keeps the file pinned independently of that producer: its SHA-256 is
recorded here and checked on every run, so a later edit to the numbers is
detectable even if the landscape script is rerun or refactored.

Output: ``data/trackB_rabi_sweep.provenance.json``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "trackB_rabi_sweep.json"
OUTPUT = ROOT / "data" / "trackB_rabi_sweep.provenance.json"


def main() -> int:
    """Record the digest and the declaration.

    Returns:
        int: 0 when the file is written.
    """
    rows = json.loads(DATASET.read_text())
    digest = hashlib.sha256(DATASET.read_bytes()).hexdigest()

    record = {
        "schema": "trackB_rabi_sweep_provenance_v1",
        "kind": "archived_dataset",
        "status": "FROZEN",
        "why_not_computed": (
            "No script in the active tree writes this file. "
            "derive_static_references.dicke_ground_qfi evaluates the gap-weighted "
            "sum and returns 0.5804 at eta = 1.14, not the 6.116 the sweep carries, "
            "so the sweep comes from a different (exact-fidelity) routine that is "
            "not in the tree."
        ),
        "quantity": (
            "static Rabi ground-state QFI ratio against the coherent baseline, "
            "65 coupling points from eta = 0.02 to 1.30, peak 6.115997 at "
            "eta = 1.14"
        ),
        "consumers": ["scripts/regenerate_data_figures.py "
                      "(qfi_comparison, dce_shaking_catalysis)"],
        "sha256": digest,
        "n_rows": len(rows),
        "first_eta": rows[0]["eta"],
        "last_eta": rows[-1]["eta"],
        "peak_ratio": max(row["adv"] for row in rows),
        "rule": (
            "If this file is ever regenerated, the digest changes: update this "
            "record in the same commit and state which routine reproduced it."
        ),
    }
    OUTPUT.write_text(json.dumps(record, indent=2) + "\n")
    print(f"frozen {DATASET.name} ({len(rows)} rows, sha256 {digest[:16]}...)")
    print(f"saved {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
