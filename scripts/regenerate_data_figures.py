#!/usr/bin/env python3
"""Regenerate the six Track B figures that had no producer script.

These six figures are included by the manuscript and the Supplemental Material
but no script wrote them, so nothing tied the drawn curves to the archived JSON.
Each function here reads one artefact, draws one figure and refuses to run if a
required series is missing: a figure that cannot be traced is not produced
silently.

Sources and what they carry:

* ``trackB_rabi_sweep.json`` — static Rabi QFI ratio against the coherent
  baseline, 65 coupling points (``qfi_comparison``, panel (a) of
  ``dce_shaking_catalysis``).
* ``dce_loss_adjusted_qfi.json`` — peak DCE QFI against the extraction rate
  (panel (b) of ``dce_shaking_catalysis``).
* ``dce_optimum_scan.json`` — 2-D fixed-detuning scan over ``(eta, g_d/g_0)``
  (``figB_dce_optimum_map``).
* ``dicke_no_go_boundaries.json`` — retention against temperature and against
  cavity loss (``figB_dicke_no_go``).
* ``thermal_competition.json`` — declared thermal stressor rows, used for the
  screening figure ``no_go_boundaries``.
* ``dicke_sensitivity.json`` — coupling, size and detuning sweeps
  (``figB_sensitivity``).

Output: the six PDFs in ``figures/``.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIGS = ROOT / "figures"


def load(name: str):
    """Read one artefact from ``data/``.

    Args:
        name: File name including extension.

    Returns:
        object: Parsed JSON.
    """
    path = DATA / name
    assert path.exists(), f"missing artefact {name}"
    return json.loads(path.read_text())


def fig_qfi_comparison() -> dict:
    """Static Rabi QFI ratio against coupling, with the squeezed baseline.

    Returns:
        dict: Peak ratio and the coupling where it occurs.
    """
    rows = load("trackB_rabi_sweep.json")
    eta = np.array([row["eta"] for row in rows])
    ratio = np.array([row["adv"] for row in rows])
    squeezed = eta + np.sqrt(1.0 + eta ** 2)  # exp(2 asinh(eta) / 2) with r=asinh(eta)/2

    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    ax.plot(eta, ratio, "-", color="#b2182b", lw=1.6,
            label="static Rabi ground state")
    ax.plot(eta, squeezed, "--", color="#2166ac", lw=1.2,
            label=r"squeezed baseline $e^{2r}$, $r=\frac{1}{2}\mathrm{asinh}\,\eta$")
    peak = int(np.argmax(ratio))
    ax.plot(eta[peak], ratio[peak], "o", ms=5, color="#b2182b")
    ax.annotate(f"{ratio[peak]:.3f}", (eta[peak], ratio[peak]),
                textcoords="offset points", xytext=(-28, 2), fontsize=7)
    ax.set_xlabel(r"coupling $\eta = g_0/\omega_c$ (dimensionless)")
    ax.set_ylabel(r"$F_Q$ ratio to coherent baseline (dimensionless)")
    ax.legend(fontsize=6.5, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGS / "qfi_comparison.pdf", bbox_inches="tight")
    plt.close(fig)
    return {"peak_ratio": float(ratio[peak]), "peak_eta": float(eta[peak]),
            "n_points": int(eta.size)}


def fig_shaking_catalysis() -> dict:
    """Static QFI against coupling (symlog) and DCE peak against extraction loss.

    Returns:
        dict: Peak ratio and the DCE peak at zero extraction loss.
    """
    rows = load("trackB_rabi_sweep.json")
    eta = np.array([row["eta"] for row in rows])
    ratio = np.array([row["adv"] for row in rows])
    sweep = load("dce_loss_adjusted_qfi.json")["kappa_sweep"]
    kappa_mhz = np.array([row["kappa_2pi_MHz"] for row in sweep])
    qfi = np.array([row["peak_qfi"] for row in sweep])

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    ax = axes[0]
    ax.plot(eta, ratio, "o-", ms=2.6, lw=1.3, color="#b2182b")
    for threshold, label in ((0.1, "USC"), (1.0, "DSC")):
        ax.axvline(threshold, color="0.5", ls=":", lw=0.9)
        ax.text(threshold, 1.05, label, fontsize=6.5, color="0.35",
                rotation=90, va="bottom", ha="right")
    ax.set_xscale("symlog", linthresh=0.1)
    ax.set_yscale("symlog", linthresh=1.0)
    peak_index = int(np.argmax(ratio))
    ax.set_ylim(top=float(ratio.max()) * 1.65)
    ax.annotate(
        rf"${ratio[peak_index]:.2f}\times$",
        xy=(eta[peak_index], ratio[peak_index]),
        xytext=(-10, 12),
        textcoords="offset points",
        ha="center",
        fontsize=7,
        color="#b2182b",
    )
    ax.set_xlabel(r"coupling $\eta$ (dimensionless)")
    ax.set_ylabel(r"$F_Q$ ratio to coherent baseline (dimensionless)")
    ax.set_title("(a) static Rabi", fontsize=8)

    ax = axes[1]
    ax.plot(kappa_mhz, qfi, "o-", ms=3.2, lw=1.3, color="#1b7837")
    ax.set_yscale("log")
    ax.set_xlabel(r"extraction rate $\kappa/2\pi$ (MHz)")
    ax.set_ylabel(r"peak $F_Q$ (rad$^{-2}$, coherent units)")
    ax.set_title("(b) DCE under extraction loss", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGS / "dce_shaking_catalysis.pdf", bbox_inches="tight")
    plt.close(fig)
    return {"static_peak": float(ratio.max()),
            "dce_peak_lossless": float(qfi[0]),
            "dce_peak_at_largest_kappa": float(qfi[-1]),
            "kappa_max_MHz": float(kappa_mhz[-1])}


def fig_dce_optimum_map() -> dict:
    """Two-dimensional fixed-detuning DCE scan with line cuts.

    Returns:
        dict: Grid shape, peak value and the coordinates of the peak.
    """
    rows = load("dce_optimum_scan.json")
    eta = np.array(sorted({row["eta"] for row in rows}))
    gd = np.array(sorted({row["gd"] for row in rows}))
    grid = np.full((gd.size, eta.size), np.nan)
    for row in rows:
        i = int(np.argmin(np.abs(gd - row["gd"])))
        j = int(np.argmin(np.abs(eta - row["eta"])))
        grid[i, j] = row["qfi_peak"]

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.0),
                             gridspec_kw={"width_ratios": [1.25, 1.0]})
    ax = axes[0]
    mesh = ax.pcolormesh(eta, gd, np.log10(grid), shading="auto",
                         cmap="viridis")
    cbar = fig.colorbar(mesh, ax=ax, pad=0.02)
    cbar.set_label(r"$\log_{10}$ peak $F_Q$ (dimensionless)", fontsize=7)
    ax.set_xlabel(r"coupling $\eta$ (dimensionless)")
    ax.set_ylabel(r"drive ratio $g_d/g_0$ (dimensionless)")
    ax.set_title("(a) fixed-detuning scan", fontsize=8)

    ax = axes[1]
    best = int(np.argmin(np.abs(gd - gd[np.unravel_index(
        np.nanargmax(grid), grid.shape)[0]])))
    for i, style in ((best, "-"), (0, ":")):
        ax.plot(eta, grid[i], style, lw=1.3,
                label=rf"$g_d/g_0={gd[i]:.3f}$")
    ax.set_yscale("log")
    ax.set_xlabel(r"coupling $\eta$ (dimensionless)")
    ax.set_ylabel(r"peak $F_Q$ (dimensionless)")
    ax.legend(fontsize=6.5, frameon=False)
    ax.set_title("(b) line cuts", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGS / "figB_dce_optimum_map.pdf", bbox_inches="tight")
    plt.close(fig)
    flat = np.unravel_index(np.nanargmax(grid), grid.shape)
    return {"grid": list(grid.shape), "peak_qfi": float(np.nanmax(grid)),
            "peak_eta": float(eta[flat[1]]), "peak_gd": float(gd[flat[0]])}


def fig_dicke_no_go() -> dict:
    """Thermal and cavity-loss retention curves of the Dicke calculation.

    Returns:
        dict: Retention at the last temperature and at the largest loss.
    """
    data = load("dicke_no_go_boundaries.json")
    temperature = np.array(data["T_mK"])
    single = np.array(data["qfi_single"]) / data["qfi_single_ideal"]
    collective = np.array(data["qfi_collective"]) / data["qfi_ideal"]
    kappa = np.array(data["kappa_ratio"])
    qfi_kappa = np.array(data["qfi_kappa"]) / data["qfi_ideal"]

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.8))
    ax = axes[0]
    ax.plot(temperature, collective, "o-", ms=3.2, lw=1.3,
            color="#b2182b", label="collective readout")
    ax.plot(temperature, single, "s--", ms=3.0, lw=1.2,
            color="#2166ac", label="single-qubit readout")
    ax.axhline(0.5, color="0.6", ls=":", lw=0.9)
    ax.set_xlabel("temperature (mK)", fontsize=10)
    ax.set_ylabel("QFI retention (dimensionless)", fontsize=10)
    ax.tick_params(labelsize=9.5)
    ax.legend(fontsize=9.0, frameon=False)
    ax.set_title("(a) thermal dephasing screen", fontsize=10.5)

    ax = axes[1]
    ax.plot(kappa, qfi_kappa, "o-", ms=3.2, lw=1.3, color="#1b7837")
    ax.axhline(0.5, color="0.6", ls=":", lw=0.9)
    ax.axvline(data["kappa_c_norm"], color="0.4", ls="--", lw=0.9)
    ax.annotate(rf"$\kappa_c/2\pi\approx{data['kappa_c_MHz']:.0f}$ MHz",
                (data["kappa_c_norm"], 0.55), fontsize=9.0,
                textcoords="offset points", xytext=(4, 0), color="0.3")
    ax.set_xlabel(r"cavity loss $\kappa$ ($\kappa$ units)", fontsize=10)
    ax.set_ylabel("QFI retention (dimensionless)", fontsize=10)
    ax.tick_params(labelsize=9.5)
    ax.set_title("(b) cavity-loss screen", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(FIGS / "figB_dicke_no_go.pdf", bbox_inches="tight")
    plt.close(fig)
    return {"retention_at_largest_T": {"collective": float(collective[-1]),
                                       "single": float(single[-1])},
            "retention_at_largest_kappa": float(qfi_kappa[-1]),
            "kappa_c_MHz": float(data["kappa_c_MHz"])}


def fig_no_go_boundaries() -> dict:
    """Declared stressor screen: late-window retention against cavity occupation.

    Returns:
        dict: Number of stressor rows, the subset that retains at least half,
        and the retention range.
    """
    rows = load("thermal_competition.json")["rows"]
    usable = [row for row in rows if not row["is_zero_temperature_reference"]]
    nth = np.array([row["thermal_occupation_cavity_nth"] for row in usable])
    late = np.array([row["retention_late_window_qfi"] for row in usable])
    peak = np.array([row["retention_peak_qfi"] for row in usable])
    eta = np.array([row["parameters"]["eta"] for row in usable])

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    ax = axes[0]
    scatter = ax.scatter(nth, late, c=eta, s=14, cmap="viridis")
    cbar = fig.colorbar(scatter, ax=ax, pad=0.02)
    cbar.set_label(r"coupling $\eta$ (dimensionless)", fontsize=7)
    ax.axhline(0.5, color="0.6", ls=":", lw=0.9)
    ax.set_xlabel(r"cavity thermal occupation $n_{\rm th}$ (photons)")
    ax.set_ylabel("late-window QFI retention (dimensionless)")
    ax.set_title("(a) late window", fontsize=8)

    ax = axes[1]
    ax.scatter(nth, peak, c=eta, s=14, cmap="viridis")
    ax.axhline(0.5, color="0.6", ls=":", lw=0.9)
    ax.set_xlabel(r"cavity thermal occupation $n_{\rm th}$ (photons)")
    ax.set_ylabel("peak QFI retention (dimensionless)")
    ax.set_title("(b) peak", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGS / "no_go_boundaries.pdf", bbox_inches="tight")
    plt.close(fig)
    return {"n_rows": len(usable),
            "n_late_above_half": int((late >= 0.5).sum()),
            "n_peak_above_half": int((peak >= 0.5).sum()),
            "late_range": [float(late.min()), float(late.max())]}


def fig_sensitivity() -> dict:
    """Coupling, size and detuning sweeps of the Dicke QFI.

    Returns:
        dict: Peak coupling, fitted size exponent and the detuning optimum.
    """
    data = load("dicke_sensitivity.json")
    eta = np.array(data["eta_sweep"]["eta"])
    qfi_eta = np.array(data["eta_sweep"]["qfi"])
    sizes = np.array(data["N_sweep"]["N"], dtype=float)
    qfi_size = np.array(data["N_sweep"]["qfi"])
    detuning = np.array(data["detuning_sweep"]["wq_wc"])
    qfi_detuning = np.array(data["detuning_sweep"]["qfi"])

    keep = sizes <= 18
    slope = np.polyfit(np.log(sizes[keep]), np.log(qfi_size[keep]), 1)[0]

    fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.7))
    ax = axes[0]
    ax.plot(eta, qfi_eta, "o-", ms=3.0, lw=1.3, color="#b2182b")
    ax.set_xlabel(r"coupling $\eta$ (dimensionless)")
    ax.set_ylabel(r"$F_Q$ (dimensionless)")
    ax.set_title("(a) coupling sweep", fontsize=8)

    ax = axes[1]
    ax.plot(sizes, qfi_size, "o-", ms=3.2, lw=1.3, color="#1b7837")
    ax.plot(sizes[keep], np.exp(np.polyval(
        np.polyfit(np.log(sizes[keep]), np.log(qfi_size[keep]), 1),
        np.log(sizes[keep]))), ":", color="k", lw=1.0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"qubit count $N$ (count)")
    ax.set_ylabel(r"$F_Q$ (dimensionless)")
    ax.set_title(rf"(b) size sweep, slope {slope:.2f}", fontsize=8)

    ax = axes[2]
    ax.plot(detuning, qfi_detuning, "o-", ms=3.0, lw=1.3, color="#2166ac")
    best = int(np.argmax(qfi_detuning))
    ax.plot(detuning[best], qfi_detuning[best], "s", ms=5, color="k")
    ax.annotate(rf"{detuning[best]:.3f}", (detuning[best], qfi_detuning[best]),
                textcoords="offset points", xytext=(-24, 4), fontsize=7)
    ax.set_xlabel(r"detuning $\omega_q/\omega_c$ (dimensionless)")
    ax.set_ylabel(r"$F_Q$ (dimensionless)")
    ax.set_title("(c) detuning sweep", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGS / "figB_sensitivity.pdf", bbox_inches="tight")
    plt.close(fig)
    return {"n_cells_sensitivity": int(data["N"]),
            "size_slope_N_le_18": float(slope),
            "detuning_optimum": float(detuning[best]),
            "qfi_max": float(qfi_detuning.max())}


def main() -> int:
    """Draw the six figures and print the numbers that support their captions.

    Returns:
        int: 0 when every figure was written.
    """
    summary = {
        "qfi_comparison": fig_qfi_comparison(),
        "dce_shaking_catalysis": fig_shaking_catalysis(),
        "figB_dce_optimum_map": fig_dce_optimum_map(),
        "figB_dicke_no_go": fig_dicke_no_go(),
        "no_go_boundaries": fig_no_go_boundaries(),
        "figB_sensitivity": fig_sensitivity(),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
