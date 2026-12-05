"""Produce the static-advantage landscape of the Rabi ground state (Track B, SI).

Recovered producer for ``figures/advantage_landscape.pdf``, which the
Supplementary Material includes in the energy-budget subsection. Five
detunings ``omega_q/omega_c`` are drawn over the archived coupling grid
``eta = 0.02 ... 1.30``, all of them recomputed here from
``fl_qom.analysis.rabi_metrology.RabiMetrology`` at the convergent settings
``n_max = 50`` and ``epsilon = 1e-6``.

The archived sweep ``data/trackB_rabi_sweep.json`` predates the active tree; the
resonant family is therefore also recomputed and compared with it as a regression
witness. The two agree to machine precision at these settings, so the published
peak of ``6.116`` is reproduced rather than inherited, and the script aborts if
the agreement is lost.

The fidelity finite difference is additionally checked against the exact
gap-weighted spectral sum (``spectral_check``), which is what the SI quotes as
the agreement of the two forms. The two baselines are identified here because
the coherent-state baseline of the coupling displacement is ``1/omega_c**2 = 1``
at ``omega_c = 1``, so the reported advantage equals the QFI itself.

Outputs
-------
data/advantage_landscape.json
figures/advantage_landscape.pdf
figures/advantage_landscape.png

Units
-----
``eta`` and ``omega_q/omega_c`` are dimensionless ratios of frequencies.
``n_virt`` is a dimensionless photon number. The advantage is the ground-state
QFI divided by the coherent-state baseline (coherent states carry unit QFI for
the coupling displacement), hence dimensionless.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from fl_qom.analysis.rabi_metrology import RabiMetrology
    from fl_qom.core.rabi_system import RabiModelSystem, RabiSystemParameters
except ImportError as exc:  # pragma: no cover - environment guard
    raise ImportError(
        "FL_QOM is required for the static-advantage landscape. Install it from "
        "the FL_QOM repository (pip install -e <path-to-FL_QOM>) before running "
        f"scripts/generate_advantage_landscape.py. Original error: {exc}"
    ) from exc

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
FIG_DIR = Path(__file__).resolve().parents[1] / "figures"

ARCHIVED_SWEEP = "trackB_rabi_sweep.json"
DETUNINGS = (0.5, 0.8, 1.0, 1.2, 1.5)
RESONANT = 1.0
N_MAX = 50
EPSILON = 1e-6
CROSS_CHECK_TOL = 1e-9
SPECTRAL_TOL = 5e-3

# Okabe-Ito palette, one hue per detuning (distinguishable in grayscale).
COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#8C564B")
MARKERS = ("o", "s", "D", "^", "v")
MARKER_ETAS = (0.02, 0.20, 0.40, 0.60, 0.80, 1.00, 1.14, 1.30)


def _digest(path: Path) -> str:
    """Return the first 16 hex characters of the SHA-256 of ``path``."""
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def archived_family() -> dict:
    """Load the archived resonant sweep and return it in the family layout.

    Returns:
        A dict with ``eta``, ``advantage`` and ``n_virt`` lists (all
        dimensionless).
    """
    with (DATA_DIR / ARCHIVED_SWEEP).open() as handle:
        rows = json.load(handle)
    return {
        "eta": [float(row["eta"]) for row in rows],
        "advantage": [float(row["adv"]) for row in rows],
        "n_virt": [float(row["n_virt"]) for row in rows],
    }


def compute_family(eta_grid: np.ndarray, detuning: float) -> dict:
    """Evaluate the static ground-state advantage for one detuning.

    Args:
        eta_grid: Coupling strengths to sample (dimensionless).
        detuning: Ratio ``omega_q/omega_c`` (dimensionless).

    Returns:
        A dict with ``eta``, ``advantage`` and ``n_virt`` lists.
    """
    metrology = RabiMetrology(
        omega_c=1.0, omega_q=detuning, n_max=N_MAX, epsilon=EPSILON
    )
    eta = []
    advantage = []
    n_virt = []
    for value in eta_grid:
        result = metrology.compute_at_eta(float(value))
        eta.append(float(result.eta))
        advantage.append(float(result.advantage_over_coherent))
        n_virt.append(float(result.n_virt))
    return {"eta": eta, "advantage": advantage, "n_virt": n_virt}


def cross_check(computed: dict, archived: dict) -> dict:
    """Compare the recomputed resonant family with the archived sweep.

    Args:
        computed: Family dict from :func:`compute_family`.
        archived: Family dict from :func:`archived_family`.

    Returns:
        A dict with the maximum relative deviation, the tolerance and the
        pass flag.
    """
    computed_advantage = np.array(computed["advantage"])
    archived_advantage = np.array(archived["advantage"])
    if computed_advantage.shape != archived_advantage.shape:
        raise SystemExit(
            "Grid mismatch between the recomputation and the archived sweep: "
            f"{computed_advantage.shape} vs {archived_advantage.shape}"
        )
    deviation = float(
        np.max(np.abs(computed_advantage - archived_advantage) / archived_advantage)
    )
    if deviation > CROSS_CHECK_TOL:
        raise SystemExit(
            "The recomputed resonant family fails the cross-check against the "
            f"archived sweep (max relative deviation {deviation:.2e} > "
            f"{CROSS_CHECK_TOL:.0e}); the archived artefact and the recovered "
            "producer disagree, so the figure is not written."
        )
    return {
        "max_relative_deviation": deviation,
        "tolerance": CROSS_CHECK_TOL,
        "passed": True,
    }


def exact_spectral_qfi(detuning: float, eta: float) -> float:
    """Return the exact gap-weighted QFI of the Rabi ground state.

    The generator is ``dH/deta = omega_c * sigma_x (a + a^dagger)``, so the sum
    ``4 sum_{k != 0} |<k|dH/deta|0>|^2 / (E_k - E_0)^2`` is evaluated directly in
    the eigenbasis of the truncated Hamiltonian.

    Args:
        detuning: Ratio ``omega_q/omega_c`` (dimensionless).
        eta: Coupling strength ``g/omega_c`` (dimensionless).

    Returns:
        The exact spectral QFI in units of ``1/omega_c**2`` (dimensionless).
    """
    omega_c = 1.0
    params = RabiSystemParameters(
        omega_c=omega_c, omega_q=detuning, g=eta * omega_c, n_max=N_MAX
    )
    system = RabiModelSystem(params)
    eigenvalues, eigenvectors = np.linalg.eigh(system.build_hamiltonian())

    dim = params.dim
    generator = np.zeros((dim, dim), dtype=complex)
    for n in range(N_MAX):
        element = omega_c * np.sqrt(float(n + 1))
        for column, row in ((2 * n, 2 * (n + 1) + 1), (2 * n + 1, 2 * (n + 1))):
            generator[row, column] = element
            generator[column, row] = element

    ground = eigenvectors[:, 0]
    couplings = np.abs(eigenvectors.conj().T @ generator @ ground) ** 2
    gaps = eigenvalues - eigenvalues[0]
    mask = np.arange(dim) != 0
    return float(4.0 * np.sum(couplings[mask] / gaps[mask] ** 2))


def spectral_check(families: dict) -> dict:
    """Compare the finite-difference advantage with the exact spectral QFI.

    Args:
        families: Mapping from detuning label to a family dict.

    Returns:
        A dict with the per-family and overall maximum relative deviation, the
        tolerance, and the pass flag.
    """
    per_family = {}
    worst = 0.0
    for detuning in DETUNINGS:
        family = families[f"{detuning:.1f}"]
        deviations = []
        for eta, advantage in zip(family["eta"], family["advantage"]):
            exact = exact_spectral_qfi(detuning, eta)
            deviations.append(abs(advantage - exact) / exact)
        maximum = float(np.max(deviations))
        per_family[f"{detuning:.1f}"] = maximum
        worst = max(worst, maximum)
    if worst > SPECTRAL_TOL:
        raise SystemExit(
            "The fidelity finite difference departs from the exact spectral QFI "
            f"by {worst:.2e} relative, above the {SPECTRAL_TOL:.0e} tolerance; "
            "the reported agreement needs revisiting before the figure is written."
        )
    return {
        "max_relative_deviation": worst,
        "per_family": per_family,
        "tolerance": SPECTRAL_TOL,
        "passed": True,
    }


def build_payload() -> dict:
    """Assemble the artifact backing the landscape figure."""
    archived = archived_family()
    eta_grid = np.array(archived["eta"], dtype=float)

    families = {}
    for detuning in DETUNINGS:
        families[f"{detuning:.1f}"] = {
            "source": f"computed RabiMetrology(n_max={N_MAX}, epsilon={EPSILON})",
            **compute_family(eta_grid, detuning),
        }
    check = cross_check(families[f"{RESONANT:.1f}"], archived)
    spectral = spectral_check(families)

    resonant = families[f"{RESONANT:.1f}"]
    peak_index = int(np.argmax(resonant["advantage"]))
    return {
        "schema": "trackB_advantage_landscape_v1",
        "inputs": {ARCHIVED_SWEEP: _digest(DATA_DIR / ARCHIVED_SWEEP)},
        "settings": {
            "omega_c": 1.0,
            "n_max": N_MAX,
            "epsilon": EPSILON,
            "detunings": list(DETUNINGS),
            "eta_grid": [float(value) for value in eta_grid],
            "note": (
                "All five families are recomputed; the archived sweep is the "
                "regression witness for the resonant one."
            ),
        },
        "families": families,
        "cross_check": check,
        "spectral_check": spectral,
        "archived_resonant_family": archived,
        "resonant_peak": {
            "eta": float(resonant["eta"][peak_index]),
            "advantage": float(resonant["advantage"][peak_index]),
            "n_virt": float(resonant["n_virt"][peak_index]),
        },
    }


def plot(payload: dict) -> None:
    """Render the two-panel landscape and write PDF and PNG.

    Panel (a) plots the advantage against the coupling, panel (b) against the
    virtual photon number; a dashed line marks unit advantage, the coherent
    baseline.
    """
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 10.0,
            "axes.labelsize": 10.0,
            "legend.fontsize": 8.0,
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
            "axes.linewidth": 0.7,
            "axes.grid": False,
            "lines.linestyle": "-",
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, (eta_axis, virt_axis) = plt.subplots(
        1, 2, figsize=(6.5, 2.9), constrained_layout=True
    )

    handles = []
    for detuning, color, marker in zip(DETUNINGS, COLORS, MARKERS):
        family = payload["families"][f"{detuning:.1f}"]
        eta = np.array(family["eta"])
        advantage = np.array(family["advantage"])
        n_virt = np.array(family["n_virt"])
        near = [int(np.argmin(np.abs(eta - target))) for target in MARKER_ETAS]
        for axis, abscissa in ((eta_axis, eta), (virt_axis, n_virt)):
            (line,) = axis.plot(
                abscissa, advantage, color=color, linewidth=1.2, linestyle="-"
            )
            axis.plot(
                abscissa[near],
                advantage[near],
                linestyle="none",
                marker=marker,
                markersize=4.2,
                color=color,
                markerfacecolor=color,
                markeredgewidth=0.6,
            )
        handles.append(line)

    for axis in (eta_axis, virt_axis):
        axis.axhline(1.0, color="#767676", linestyle="--", linewidth=0.8, zorder=0)
        axis.set_ylabel("metrological advantage (dimensionless)")
        axis.set_ylim(0.2, 7.6)
        axis.tick_params(direction="in", top=True, right=True)

    eta_axis.set_xlabel(r"coupling strength $\eta$ (dimensionless)")
    eta_axis.set_xlim(-0.05, 1.35)
    eta_axis.set_title("(a)")
    virt_axis.set_xlabel(r"virtual photon number $n_{\rm virt}$ (dimensionless)")
    virt_axis.set_xlim(-0.05, 1.75)
    virt_axis.set_title("(b)")

    labels = [rf"$\omega_q/\omega_c = {value:.1f}$" for value in DETUNINGS]
    fig.legend(
        handles,
        labels,
        loc="outside upper center",
        ncol=5,
        frameon=False,
        columnspacing=1.1,
        handlelength=1.5,
    )

    peak = payload["resonant_peak"]
    eta_axis.plot(
        [peak["eta"]],
        [peak["advantage"]],
        marker="o",
        markersize=6.5,
        markerfacecolor="none",
        markeredgecolor="#333333",
        markeredgewidth=0.9,
        zorder=5,
    )
    eta_axis.text(
        0.05,
        6.85,
        rf"peak at $\eta={peak['eta']:.2f}$: ${peak['advantage']:.3f}$",
        fontsize=8.0,
        va="top",
    )

    FIG_DIR.mkdir(exist_ok=True)
    for suffix in (".pdf", ".png"):
        fig.savefig(FIG_DIR / f"advantage_landscape{suffix}", format=suffix[1:])
    plt.close(fig)


def main() -> None:
    """Write the artifact, then render the figure from it."""
    payload = build_payload()
    out = DATA_DIR / "advantage_landscape.json"
    out.write_text(json.dumps(payload, indent=2) + "\n")
    plot(payload)
    print(f"Wrote {out}")
    print(
        "resonant peak: eta = {eta:.2f}, advantage = {advantage:.6f}, "
        "n_virt = {n_virt:.4f}".format(**payload["resonant_peak"])
    )
    print(
        "cross-check vs archived sweep: max relative deviation "
        f"{payload['cross_check']['max_relative_deviation']:.2e} "
        f"(tolerance {CROSS_CHECK_TOL:.0e})"
    )
    print(
        "finite difference vs exact spectral QFI: max relative deviation "
        f"{payload['spectral_check']['max_relative_deviation']:.2e} "
        f"(tolerance {SPECTRAL_TOL:.0e})"
    )
    for suffix in (".pdf", ".png"):
        print(f"Wrote {FIG_DIR / ('advantage_landscape' + suffix)}")


if __name__ == "__main__":
    main()
