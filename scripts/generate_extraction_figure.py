"""Produce the extraction-law figure (Track B, Section VII).

Two panels are generated from archived artifacts only:

(a) retention of the peak quantum Fisher information against the
    dimensionless accumulated loss ``x = kappa * tau_int`` for the
    single-qubit and collective ``N = 32`` Dicke families, the descriptive
    one-variable curve of the main text, and the bare transmissivity bound;
(b) retention at the physical coplanar-waveguide linewidth against the
    cavity Fock truncation ``N_cav``.

Every plotted number is read from ``data/extraction_law.json`` or from the
``kappa_sweep`` blocks of the four Dicke+DCE loss artifacts; no quantity is
computed in this script beyond the plotted ratios and the parametric
envelope of panel (a).  The envelope is obtained by drawing ``R_0``,
``x_c`` and ``beta`` uniformly from their reported marginal 95% intervals
with a fixed seed, and is therefore a parameter-interval envelope, not a
joint bootstrap band.

Run with::

    mamba run -n qom python scripts/generate_extraction_figure.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
FIG_DIR = Path(__file__).resolve().parents[1] / "figures"

SEED = 42
ENVELOPE_DRAWS = 400

# Okabe-Ito colors: distinguishable in grayscale and for deuteranopia.
COLOR_SINGLE = "#0072B2"
COLOR_COLLECTIVE = "#D55E00"
COLOR_FIT = "#333333"
COLOR_BOUND = "#767676"

# (file, n_cav) for the four truncation artifacts of the Dicke+DCE campaign.
TRUNCATION_SOURCES = (
    ("dicke_dce_loss_adjusted.json", 6),
    ("dicke_dce_loss_adjusted_n10.json", 10),
    ("dicke_dce_loss_adjusted_n12.json", 12),
)
PHYSICAL_KAPPA_REL = 0.041


def _load(name: str) -> dict:
    """Load one archived JSON artifact from ``data/``."""
    with (DATA_DIR / name).open() as handle:
        return json.load(handle)


def truncation_sequence() -> tuple[list[int], list[float]]:
    """Return the sampled cavity truncations and their physical-linewidth retention.

    Returns:
        A pair ``(n_cav, retention)`` where ``n_cav`` is the cavity Fock
        truncation (dimensionless count) and ``retention`` is the peak QFI at
        ``kappa_rel = 0.041`` divided by the zero-loss peak at the same
        truncation (dimensionless fraction).
    """
    n_values: list[int] = []
    retention: list[float] = []

    for name, n_cav in TRUNCATION_SOURCES:
        sweep = _load(name)["kappa_sweep"]
        zero = next(row for row in sweep if row["kappa_rel"] == 0.0)
        physical = next(
            row for row in sweep if abs(row["kappa_rel"] - PHYSICAL_KAPPA_REL) < 1e-9
        )
        n_values.append(n_cav)
        retention.append(physical["qfi_peak"] / zero["qfi_peak"])

    for row in _load("extraction_law.json")["truncation_bound"]["table"]:
        n_values.append(int(row["n_cav"]))
        retention.append(float(row["retention"]))

    order = np.argsort(n_values)
    return [n_values[i] for i in order], [retention[i] for i in order]


def main() -> None:
    """Render and save the two-panel extraction-law figure."""
    law = _load("extraction_law.json")
    fit = law["master_curve"]
    rows = law["extraction_rows"]

    r0 = float(fit["r0"])
    x_c = float(fit["x_c"])
    beta = float(fit["beta"])
    x_c_lo, x_c_hi = (float(value) for value in fit["x_c_ci95"])
    beta_lo, beta_hi = (float(value) for value in fit["beta_ci95"])

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 10.5,
            "axes.labelsize": 10.5,
            "axes.titlesize": 11.0,
            "legend.fontsize": 9.5,
            "xtick.labelsize": 11.5,
            "ytick.labelsize": 11.5,
            "axes.linewidth": 0.7,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, (curve_axis, trunc_axis) = plt.subplots(
        1, 2, figsize=(6.5, 2.8), constrained_layout=True
    )

    single = [row for row in rows if row["family"] == "single_qubit"]
    collective = [row for row in rows if row["family"] == "collective_N32"]

    for family, color, marker, label in (
        (single, COLOR_SINGLE, "o", "single-qubit DCE"),
        (collective, COLOR_COLLECTIVE, "s", r"collective $N=32$ Dicke+DCE"),
    ):
        positive = [row for row in family if row["kappa_t"] > 0.0]
        x_values = np.array([row["kappa_t"] for row in positive], dtype=float)
        y_values = np.array([row["retention"] for row in positive], dtype=float)
        curve_axis.plot(
            x_values,
            y_values,
            linestyle="none",
            marker=marker,
            markersize=4.0,
            markerfacecolor="none",
            markeredgecolor=color,
            markeredgewidth=0.9,
            label=label,
        )

    x_grid = np.geomspace(2e-4, 2.0, 400)
    envelope_rng = np.random.default_rng(SEED)
    draws = envelope_rng.uniform(
        low=(x_c_lo, beta_lo), high=(x_c_hi, beta_hi), size=(ENVELOPE_DRAWS, 2)
    )
    envelopes = np.array(
        [r0 / (1.0 + (x_grid / xc) ** bt) for xc, bt in draws]
    )
    curve_axis.fill_between(
        x_grid,
        np.percentile(envelopes, 2.5, axis=0),
        np.percentile(envelopes, 97.5, axis=0),
        color=COLOR_FIT,
        alpha=0.15,
        linewidth=0.0,
        label="parameter-interval envelope",
    )
    curve_axis.plot(
        x_grid,
        r0 / (1.0 + (x_grid / x_c) ** beta),
        color=COLOR_FIT,
        linewidth=1.2,
        label="one-variable fit",
    )
    curve_axis.plot(
        x_grid,
        np.exp(-x_grid),
        color=COLOR_BOUND,
        linestyle="--",
        linewidth=0.9,
        label=r"bare transmissivity $e^{-\kappa\tau_{\rm int}}$",
    )
    curve_axis.axvline(x_c, color=COLOR_BOUND, linestyle=":", linewidth=0.9)
    curve_axis.annotate(
        rf"$x_c={x_c:.3f}$",
        xy=(x_c, 0.12),
        xytext=(2.6 * x_c, 0.30),
        fontsize=9.5,
        color=COLOR_FIT,
        arrowprops={"arrowstyle": "-", "linewidth": 0.7, "color": COLOR_FIT},
    )
    curve_axis.set_xscale("log")
    curve_axis.set_yscale("log")
    curve_axis.set_xlim(1e-4, 2.0)
    curve_axis.set_ylim(5e-3, 1.6)
    curve_axis.set_xlabel(r"accumulated loss $x=\kappa\tau_{\rm int}$ (dimensionless)")
    curve_axis.set_ylabel(r"retention $R_Q$ (dimensionless)")
    curve_axis.set_title("(a) Extraction barrier")
    curve_axis.legend(loc="lower left", frameon=False)

    n_cav, retention = truncation_sequence()
    trunc_axis.plot(
        n_cav,
        retention,
        marker="o",
        markersize=4.0,
        linewidth=1.0,
        color=COLOR_COLLECTIVE,
        markerfacecolor="none",
        markeredgewidth=0.9,
    )
    trunc_axis.set_yscale("log")
    trunc_axis.set_xticks(n_cav)
    trunc_axis.set_yticks([0.16, 0.12, 0.08, 0.06, 0.045, 0.03, 0.025])
    trunc_axis.set_yticklabels(["16", "12", "8", "6", "4.5", "3.0", "2.5"])
    trunc_axis.minorticks_off()
    trunc_axis.set_xlabel(r"cavity truncation $N_{\rm cav}$ (count)")
    trunc_axis.set_ylabel(r"retention at $\kappa/2\pi=246$ MHz (%)")
    trunc_axis.set_title("(b) Truncation sequence")
    trunc_axis.grid(axis="y", linewidth=0.4, alpha=0.4)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        output = FIG_DIR / f"figB_extraction_law.{suffix}"
        fig.savefig(output, format=suffix)
        print(f"Regenerated {output}")


if __name__ == "__main__":
    main()
