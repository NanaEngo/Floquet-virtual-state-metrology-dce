"""Coherence budget of the flux qubit used in the cavity-loss study.

The manuscript's qubit sits in a coplanar-waveguide resonator of frequency
``omega_c / 2 pi = 6 GHz`` with ``omega_q / omega_c = 1.027``, and the
decoherence check reported in the Supplemental Material uses
``T1 = 30 us`` and ``T_phi = 5 us``.  Both numbers were asserted.  This producer
computes the dephasing time for an explicit circuit and an explicit noise budget
with scqubits, and derives the relaxation time from a stated dielectric quality
factor, so that every input is visible in one place.

Circuit model
-------------
A three-junction flux qubit (:class:`scqubits.FluxQubit`) with two identical
large junctions (``EJ1 = EJ2``) and a junction ratio ``alpha = EJ3 / EJ1`` tuned
so that the transition frequency matches the operating point.  Two flux biases
are evaluated:

* ``sweet_spot`` -- the flux degeneracy point, where the transition frequency is
  first-order insensitive to flux noise and ``T_phi`` is largest;
* ``detuned`` -- the same circuit displaced by ``0.01 Phi_0``, which restores a
  first-order flux-noise sensitivity and therefore gives the conservative bound
  adopted in the manuscript.

Why two different routes for ``T1`` and ``T_phi``
------------------------------------------------
scqubits implements, for the three-junction flux qubit, only the dephasing
channels (``supported_noise_channels`` returns the four charge-noise variants
and ``tphi_1_over_f_flux``); no ``T1`` channel is defined for this circuit
object, because the relaxation of a flux qubit is dominated by dielectric and
radiative loss that the model does not parameterize.  The dephasing time is
therefore *computed* from the many-body diagonalization, and the relaxation time
is *derived* from a stated quality factor through ``T1 = Q / omega01``, the
participation-free bound for a single-pole loss channel.  The two are reported
separately so that no reader mistakes one for the other.

Outputs
-------
``data/qubit_coherence_benchmarks.json`` with, per bias point, the transition
frequency (GHz), the anharmonicity (GHz), the three coherence times (microseconds)
and the ratio of the coherence time to the interrogation window of the sweep.

Usage
-----
Run from ``track_B_metrology/scripts``::

    mamba run -n qom python qubit_coherence_benchmarks.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

# Operating point of the study (dimensionless ratios, Hamiltonian units).
OMEGA_C_GHZ = 6.0  # cavity frequency, GHz
OMEGA_Q_OVER_OMEGA_C = 1.027  # qubit detuning at the DCE optimum
OMEGA_Q_GHZ = OMEGA_C_GHZ * OMEGA_Q_OVER_OMEGA_C  # 6.162 GHz

# Circuit assumptions (GHz).
EJ1_GHZ = 25.0  # large junction Josephson energy, GHz
EJ2_GHZ = 25.0
ECJ_GHZ = 1.0  # junction charging energy, GHz
ECG_GHZ = 1.0  # gate charging energy, GHz
NG = 0.1  # offset charge, dimensionless
NCUT = 15  # charge-basis cutoff, dimensionless (transition frequency converged to <1 MHz)

# Tuning bracket on the junction ratio, dimensionless.  alpha = 0.05 gives
# 6.424 GHz and alpha = 0.15 gives 5.721 GHz at this bias, so the target lies inside.
ALPHA_LO = 0.05
ALPHA_HI = 0.15

# Noise budget (assumptions, stated in the manuscript).
A_FLUX_PHI0 = 1.0e-6  # 1/f flux-noise amplitude, Phi_0
Q_DIELECTRIC = 1.0e6  # dielectric quality factor, dimensionless

# Interrogation window of the loss sweep, in cavity periods (see the SI).
INTERROGATION_PERIODS = 36.0


def _qubit(alpha: float, flux: float):
    """Return a flux qubit at the given junction ratio and flux bias.

    Args:
        alpha: junction asymmetry ``EJ3 / EJ1``, dimensionless.
        flux: loop flux in units of ``Phi_0``.

    Returns:
        A :class:`scqubits.FluxQubit` instance.
    """
    from scqubits import FluxQubit

    return FluxQubit(
        EJ1=EJ1_GHZ,
        EJ2=EJ2_GHZ,
        EJ3=alpha * EJ1_GHZ,
        ECJ1=ECJ_GHZ,
        ECJ2=ECJ_GHZ,
        ECJ3=ECJ_GHZ,
        ECg1=ECG_GHZ,
        ECg2=ECG_GHZ,
        ng1=NG,
        ng2=NG,
        flux=flux,
        ncut=NCUT,
        truncated_dim=6,
    )


def tune_alpha(flux: float, target_ghz: float = OMEGA_Q_GHZ) -> tuple[float, float]:
    """Bisect the junction asymmetry so that ``omega01 / 2 pi`` hits the target.

    The transition frequency decreases monotonically with ``alpha`` over the
    bracket, so bisection is well defined.

    Args:
        flux: loop flux in units of ``Phi_0``.
        target_ghz: target transition frequency in GHz.

    Returns:
        ``(alpha, omega01_ghz)`` at the tuned point.
    """
    lo, hi = ALPHA_LO, ALPHA_HI
    f_lo = _qubit(lo, flux).E01()
    f_hi = _qubit(hi, flux).E01()
    if not (f_lo >= target_ghz >= f_hi):
        raise RuntimeError(
            f"target {target_ghz} GHz outside bracket [{f_hi:.3f}, {f_lo:.3f}]"
        )
    for step in range(24):
        mid = 0.5 * (lo + hi)
        f_mid = _qubit(mid, flux).E01()
        if f_mid > target_ghz:
            lo = mid
        else:
            hi = mid
        if step % 6 == 0:
            print(f"  tune step {step}: alpha={mid:.6f} omega01={f_mid:.6f} GHz", flush=True)
    alpha = 0.5 * (lo + hi)
    return alpha, float(_qubit(alpha, flux).E01())


def coherence(flux: float, label: str) -> dict:
    """Compute the coherence budget at one flux bias.

    Args:
        flux: loop flux in units of ``Phi_0``.
        label: name of the bias point, stored verbatim.

    Returns:
        A dictionary of inputs and results, all times in microseconds.
    """
    alpha, omega01 = tune_alpha(flux)
    q = _qubit(alpha, flux)

    # Dephasing: computed by scqubits from the 1/f flux-noise spectral density.
    tphi = float(q.tphi_1_over_f_flux(A_noise=A_FLUX_PHI0))  # ns

    # Relaxation: participation-free dielectric bound, T1 = Q / omega01.
    t1 = Q_DIELECTRIC / (2.0 * np.pi * omega01 * 1e9) * 1e9  # ns

    t2 = 1.0 / (1.0 / (2.0 * t1) + 1.0 / tphi)  # ns
    tau_int_ns = INTERROGATION_PERIODS / (OMEGA_C_GHZ * 1e9) * 1e9  # ns

    return {
        "label": label,
        "flux_phi0": flux,
        "alpha": round(alpha, 6),
        "omega01_ghz": round(omega01, 6),
        "anharmonicity_ghz": round(float(q.anharmonicity()), 6),
        "t1_dielectric_us": round(t1 * 1e-3, 6),
        "tphi_flux_us": round(tphi * 1e-3, 6),
        "t2_us": round(t2 * 1e-3, 6),
        "tau_interrogation_ns": round(tau_int_ns, 6),
        "t2_over_tau_interrogation": round(t2 / tau_int_ns, 3),
    }


def main() -> None:
    """Compute both bias points and write the artifact."""
    print("sweet spot", flush=True)
    sweet = coherence(0.5, "sweet_spot")
    print("detuned", flush=True)
    detuned = coherence(0.51, "detuned")

    assert abs(sweet["omega01_ghz"] - OMEGA_Q_GHZ) < 0.01, sweet["omega01_ghz"]
    assert abs(detuned["omega01_ghz"] - OMEGA_Q_GHZ) < 0.01, detuned["omega01_ghz"]
    assert detuned["t2_us"] <= sweet["t2_us"], "detuning must not lengthen T2"

    payload = {
        "schema": "trackB_qubit_coherence_benchmarks_v1",
        "status": "QUBIT_COHERENCE_COMPUTED",
        "producer": "scripts/qubit_coherence_benchmarks.py",
        "software": {"scqubits": _version()},
        "operating_point": {
            "omega_c_ghz": OMEGA_C_GHZ,
            "omega_q_over_omega_c": OMEGA_Q_OVER_OMEGA_C,
            "omega_q_ghz": round(OMEGA_Q_GHZ, 6),
            "interrogation_periods": INTERROGATION_PERIODS,
        },
        "circuit": {
            "EJ1_ghz": EJ1_GHZ,
            "EJ2_ghz": EJ2_GHZ,
            "ECJ_ghz": ECJ_GHZ,
            "ECg_ghz": ECG_GHZ,
            "ng": NG,
            "ncut": NCUT,
        },
        "assumptions": {
            "flux_noise_amplitude_phi0": A_FLUX_PHI0,
            "dielectric_quality_factor": Q_DIELECTRIC,
            "t1_route": "T1 = Q / omega01, participation-free dielectric bound",
            "tphi_route": "scqubits tphi_1_over_f_flux with the stated 1/f amplitude",
            "note": "the flux-noise amplitude is the platform target already stated in the manuscript; the dielectric quality factor is a conservative value for junction loss",
        },
        "points": [sweet, detuned],
        "benchmark": {
            "adopted": "detuned",
            "t1_us": detuned["t1_dielectric_us"],
            "tphi_us": detuned["tphi_flux_us"],
            "t2_us": detuned["t2_us"],
            "comparison": {
                "asserted_t1_us": 30.0,
                "asserted_tphi_us": 5.0,
                "t1_ratio_computed_over_asserted": round(
                    detuned["t1_dielectric_us"] / 30.0, 3
                ),
                "tphi_ratio_computed_over_asserted": round(
                    detuned["tphi_flux_us"] / 5.0, 3
                ),
            },
        },
    }

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out = DATA_DIR / "qubit_coherence_benchmarks.json"
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload["points"], indent=2))
    print("ALL_DONE")


def _version() -> str:
    """Return the scqubits version string."""
    import scqubits

    return scqubits.__version__


if __name__ == "__main__":
    main()
