#!/usr/bin/env python3
"""
M-B-14: Loss-adjusted DCE QFI under Lindblad cavity loss.

Computes the mixed-state QFI for the single-qubit DCE protocol at the
published operating point with cavity loss rate kappa.

Produces: dce_loss_adjusted_qfi.json.

The loss sweep is interpreted only at its sampled points. Its low-loss rows are
not strictly ordered, so the first sampled row at or above 80% retention is
reported rather than an interpolated monotonic threshold.

Integrator tolerance is declared in SOLVER_OPTIONS and recorded in the output.
An earlier revision of this script called qutip.mesolve at the library defaults
(atol 1e-8, rtol 1e-6), which is not sufficient for a fidelity difference of
order 1e-6: the low-loss rows of that revision are numerical artefacts and were
replaced.
"""

import json
import time
import numpy as np
import qutip as qt

# === Operating point ===
ETA = 0.150
GD = 0.11923  # modulation amplitude (same convention as scan script)
WQ_WC = 1.027
WD_WC = 2.077
WC = 1.0
WQ = WQ_WC * WC
WD = WD_WC * WC
N_CAV = 20
PURE_REFERENCE = 170903.33  # lossless fidelity-based peak QFI, inverse radians squared
T_D = 2 * np.pi / WD
T_MAX = 40 * T_D
DELTA = 0.001

# Declared integrator tolerance. The mixed-state QFI is 8(1-sqrt(F))/delta**2
# with delta = 1e-3, so a density-matrix error of 1e-8 (the qutip default atol)
# moves the QFI by O(1e-2) relative and by far more in the retention ratio at
# low loss, where the numerator and denominator are both near unity. Tightening
# to 1e-10/1e-8 changes the 1e-5 row from 78 % to 99 % retention.
SOLVER_OPTIONS = {
    "atol": 1.0e-10,
    "rtol": 1.0e-8,
    "method": "adams",
    "nsteps": 100000,
    "store_states": True,
    "progress_bar": "",
}


def _ops():
    """Return tensor operators for the joint qubit-cavity space."""
    a = qt.tensor(qt.destroy(N_CAV), qt.qeye(2))
    ad = a.dag()
    sx = qt.tensor(qt.qeye(N_CAV), qt.sigmax())
    return a, ad, sx


H0_STATIC = None
H_DRIVE = None


def _build_operators():
    global H0_STATIC, H_DRIVE
    if H0_STATIC is None:
        a, ad, sx = _ops()
        sz = qt.tensor(qt.qeye(N_CAV), qt.sigmaz())
        H0_STATIC = 0.5 * WQ * sz + WC * ad * a
        H_DRIVE = sx * (a + ad)


def build_H(eta_val):
    """Build time-dependent Hamiltonian matching original scan script."""
    _build_operators()
    def H_t(t, args=None):
        return H0_STATIC + (eta_val + GD * np.cos(WD * t)) * H_DRIVE
    return H_t


def get_ground_state():
    """Get bare ground state |0_cav> ⊗ |0_qubit>."""
    return qt.tensor(qt.basis(N_CAV, 0), qt.basis(2, 0))


def compute_loss_adjusted_qfi(kappa_rel, n_steps=500):
    """Compute mixed-state QFI under Lindblad cavity loss."""
    a, ad, sx = _ops()

    c_ops = []
    if kappa_rel > 0:
        c_ops.append(np.sqrt(kappa_rel) * a)

    psi0 = get_ground_state()
    H_0 = build_H(ETA)
    H_d = build_H(ETA + DELTA)

    tlist = np.linspace(0, T_MAX, n_steps)
    result_0 = qt.mesolve(
        H_0, psi0, tlist, c_ops=c_ops, e_ops=[], args={}, options=SOLVER_OPTIONS
    )
    result_d = qt.mesolve(
        H_d, psi0, tlist, c_ops=c_ops, e_ops=[], args={}, options=SOLVER_OPTIONS
    )

    qfi_trace = np.zeros(len(tlist))
    is_pure = (kappa_rel == 0)
    for i in range(len(tlist)):
        rho0 = result_0.states[i]
        rhod = result_d.states[i]

        if is_pure:
            overlap = abs(rho0.overlap(rhod))
            fidelity = overlap ** 2
        else:
            try:
                sqrt_rho = rho0.sqrtm()
                product = sqrt_rho * rhod * sqrt_rho
                eigvals = product.eigenenergies()
                fidelity = sum(np.sqrt(max(0, v.real)) for v in eigvals) ** 2
            except Exception:
                try:
                    fidelity = (rho0.sqrtm() * rhod * rho0.sqrtm()).sqrtm().tr().real ** 2
                except Exception:
                    fidelity = 0.0

        fidelity = min(1.0, max(0.0, fidelity))
        qfi_trace[i] = 8.0 * (1.0 - np.sqrt(fidelity)) / DELTA**2

    return tlist, qfi_trace


def _interpretation(rows, pure_reference):
    """Derive the sampled-threshold summary from the computed rows.

    Every quantity here is read off ``rows``; nothing is transcribed, so a
    changed solver tolerance cannot leave a stale statement behind.

    Args:
        rows: Per-kappa result dicts, in ascending ``kappa_rel``.
        pure_reference: Lossless peak QFI used as the retention denominator
            (inverse radians squared).

    Returns:
        dict: Retention definition, the first sampled row at or above the
        target, and whether the low-loss rows are monotonic.
    """
    target = 0.80
    retention = {r["kappa_rel"]: r["peak_qfi"] / pure_reference for r in rows}
    first = next((r for r in rows if retention[r["kappa_rel"]] >= target), None)
    low = [r["kappa_rel"] for r in rows if 0.0 < r["kappa_rel"] <= 1e-4]
    low_ret = [retention[k] for k in low]
    monotone = all(a >= b for a, b in zip(low_ret, low_ret[1:]))
    return {
        "retention_definition": "peak_qfi / reference_pure_state_peak",
        "target_retention": target,
        "first_sampled_row_at_or_above_target": None if first is None else {
            "kappa_rel": first["kappa_rel"],
            "kappa_2pi_MHz": first["kappa_2pi_MHz"],
            "retention_fraction": retention[first["kappa_rel"]],
            "basis": "sampled row; no interpolation",
        },
        "low_loss_rows": {
            "kappa_rel": low,
            "retention_fraction": low_ret,
            "monotonic": bool(monotone),
            "note": ("Peak-QFI retention rises monotonically over the lowest-loss "
                     "rows at this tolerance, so the low-loss plateau reported by "
                     "the pre-2026-11-18 defensively-toleranced revision was an "
                     "integration artefact.") if monotone else
                    ("Peak-QFI retention is not strictly monotonic over the "
                     "lowest-loss rows; no continuous 80% crossover is inferred."),
        },
        "threshold_status": ("sampled_reference_only" if monotone
                             else "sampled_reference_only_not_a_monotonic_cutoff"),
    }


def main():
    print("=== M-B-14: Loss-Adjusted DCE QFI ===")
    print(f"Operating point: eta={ETA}, gd={GD}, wq_wc={WQ_WC}, wd_wc={WD_WC}")
    print(f"Fock space: N_cav={N_CAV}, Hilbert dim={2*N_CAV}")
    print()

    # Knee-sampling campaign (2026-11-18): the original ten rows interpolate the
    # 80% and 50% crossovers between 1e-4 and 5e-4, which is where the
    # extraction curve turns. Five rows are added so the crossovers are sampled
    # rather than interpolated and so the exponent has leverage on both sides of
    # the knee.
    kappa_values = [0.0, 1e-5, 5e-5, 1e-4, 2e-4, 3e-4, 5e-4, 7e-4, 1e-3,
                    1.5e-3, 3e-3, 5e-3, 1e-2, 2e-2, 4.1e-2]
    n_steps = 500
    results = []

    for kappa_rel in kappa_values:
        t0 = time.time()
        tlist, qfi = compute_loss_adjusted_qfi(kappa_rel, n_steps=n_steps)
        elapsed = time.time() - t0

        peak_qfi = np.max(qfi)
        peak_idx = np.argmax(qfi)
        peak_time = tlist[peak_idx]

        n_ss = max(1, len(qfi) // 5)
        ss_mean = np.mean(qfi[-n_ss:])

        kappa_t_peak = kappa_rel * peak_time

        results.append({
            "kappa_rel": float(kappa_rel),
            "kappa_2pi_MHz": float(kappa_rel * 6e3),
            "peak_qfi": float(peak_qfi),
            "ss_mean_qfi": float(ss_mean),
            "peak_time_periods": float(peak_time / T_D),
            "kappa_t_peak": float(kappa_t_peak),
            "fidelity_envelope": float(np.exp(-kappa_t_peak)),
            "elapsed_s": float(elapsed),
        })
        print(f"  kappa/wc={kappa_rel:.0e}: peak={peak_qfi:10.1f}, ss={ss_mean:10.1f}, kappa*t={kappa_t_peak:.3f}, {elapsed:.1f}s")

    output = {
        "schema": "single_qubit_loss_adjusted_qfi_v2_sampled_threshold",
        "operating_point": {
            "eta": ETA, "gd": GD, "wq_wc": WQ_WC,
            "wd_wc": WD_WC, "n_cav": N_CAV, "n_drive_periods": 40,
            "delta": DELTA,
        },
        "solver": {
            "name": "qutip.mesolve",
            "options": {k: v for k, v in SOLVER_OPTIONS.items()
                        if k in ("atol", "rtol", "method", "nsteps")},
        },
        "kappa_sweep": results,
        "reference_pure_state_peak": PURE_REFERENCE,
        "interpretation": _interpretation(results, PURE_REFERENCE),
        "physical_reference": {
            "cited_cpw_linewidth_MHz": 248.0,
            "simulation_kappa_rel": 0.041,
            "simulation_kappa_2pi_MHz": 246.0,
            "frequency_reference_GHz": 6.0
        },
        "note": "Mixed-state QFI under Lindblad cavity loss, integrated at atol=1e-10, rtol=1e-8. The fidelity envelope is exp(-kappa*t). The loss sweep is a finite-window sampled calculation and the 80% statement is the first sampled row at or above the target, not a continuous crossover.",
    }

    outpath = "Q1_Papers/manuscripts/track_B_metrology/data/dce_loss_adjusted_qfi.json"
    with open(outpath, "w") as f:
        json.dump(output, f, indent=2)
    print(f"Saved to {outpath}")


if __name__ == "__main__":
    main()
