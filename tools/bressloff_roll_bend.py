"""Bounded real signed-X/Y roll-bend diagnostic for Figure 38.

The solver corrects on 5N and checks the same retained field independently on 7N.
"""
import argparse
import json
import os
import sys
from pathlib import Path

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

# Make --repo-tools usable without requiring a caller-side PYTHONPATH.
if "--repo-tools" in sys.argv:
    _arg = sys.argv.index("--repo-tools") + 1
    if _arg < len(sys.argv):
        sys.path.insert(0, sys.argv[_arg])

import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres

from bressloff_exchange import Roll, crossing, response
from bressloff_hexagon import Hexagon
from bressloff_oversample import Padded, independent_rhs
from bressloff_rectangle import even


BIAS = 0.01
RESIDUAL_TOL = 1e-12
GAUGE_TOL = 1e-10
OVERLAP_TOL = 0.90
NONTRIVIAL_TOL = 1e-5


def constraint_rhs(current, target, weight, size):
    """Scaled scalar RHS for an update ``u <- u + delta``."""
    return float(weight * size * target - weight * size * current)


def pause_check(markers):
    for marker in markers:
        if marker and Path(marker).exists():
            raise RuntimeError(f"pause marker present: {marker}")


def seed_from_roll(h, roll, x, y, e):
    u = (2 * np.array([x, y, y]) @ h.waves.real).reshape(h.mode.shape)
    roll_field = np.broadcast_to(roll[:, None, :], h.mode.shape)
    roll_seed = (2 * np.array([x, 0., 0.]) @ h.waves.real).reshape(h.mode.shape)
    return even(u + roll_field - roll_seed)


def amplitudes(h, u):
    # Keep complex coefficients; inversion-even accepted states should have
    # negligible imaginary parts but the invariant is evaluated complexly.
    coeff = h.waves.conj() @ u.ravel() / u.size
    return coeff.astype(complex)


def gauge_defect(h, u):
    mirrored = np.roll(u[::-1, ::-1], (1, 1), axis=(0, 1))
    return float(np.max(np.abs(u - mirrored)))


def correct(h, u, e, component, target, pause_markers, maxiter=14):
    """Solve full stationary equation plus signed X or Y projection."""
    if component not in (0, 1):
        raise ValueError("component must be X=0 or Y=1")
    waves = h.waves.real
    weights = np.array([1., 0., 0.]) if component == 0 else np.array([0., .5, .5])
    row0 = weights @ waves
    row_norm = np.linalg.norm(row0)
    weight = .01 / row_norm
    row = row0 * weight
    mu_c = h.c["critical_mu"]
    history = []
    for iteration in range(maxiter):
        pause_check(pause_markers)
        a = Padded(h, 5 * h.n, e)
        f, slope = response(a.lift(u), h.bias)
        native_f = a.native(f)
        rhs_field = (1. + e) * mu_c * native_f - u
        # The field residual is F(u,e); the scalar residual is target-current.
        # This sign is essential because the bordered field block uses J_delta
        # and the update is u <- u + delta.
        current = float(row @ u.ravel() / u.size / weight)
        rhs = np.r_[rhs_field.ravel(), constraint_rhs(current, target, weight, u.size)]
        err = float(np.max(np.abs(rhs_field)))
        history.append(err)
        if err < 8e-15 and abs(rhs[-1]) < 8e-15:
            return u, float(e), history, "converged"
        col = mu_c * native_f
        scale = .01 / max(np.linalg.norm(col), 1.)

        def action(v):
            du = even(v[:-1].reshape(u.shape))
            jac_u = v[:-1] - (1. + e) * mu_c * a.native(slope * a.lift(du)).ravel()
            jac_e = scale * col.ravel() * v[-1]
            constraint = row @ du.ravel()
            return np.r_[jac_u - jac_e, constraint]

        op = LinearOperator((u.size + 1, u.size + 1), matvec=action, dtype=float)
        delta, status = gmres(op, rhs, rtol=2e-8, atol=2e-15, restart=110, maxiter=4)
        if status:
            return u, float(e), history, f"gmres_{status}"
        u = even(u + delta[:-1].reshape(u.shape))
        e += scale * float(delta[-1])
        if not np.isfinite(e) or e <= 0.:
            return u, float(e), history, "invalid_gain"
    return u, float(e), history, "iteration_limit"


def wave_measurements(amp, waves):
    """Report each coefficient magnitude and the RMS of its real wave."""
    absolute = np.abs(amp).tolist()
    rms = [float(np.sqrt(np.mean((2. * (a * wave).real)**2)))
           for a, wave in zip(amp, waves, strict=True)]
    return absolute, rms


def metrics(h, u, e, component, target, markers):
    pause_check(markers)
    p5 = Padded(h, 5 * h.n, e)
    p7 = Padded(h, 7 * h.n, e)
    r3 = float(np.max(np.abs(Padded(h, 3 * h.n, e).rhs(u))))
    r5 = float(np.max(np.abs(p5.rhs(u))))
    r7 = float(np.max(np.abs(p7.rhs(u))))
    i5 = float(np.max(np.abs(independent_rhs(p5, u))))
    i7 = float(np.max(np.abs(independent_rhs(p7, u))))
    amp = amplitudes(h, u)
    product = complex(np.prod(amp))
    projection = float(np.real(amp[0] if component == 0 else (amp[1] + amp[2]) / 2.))
    # Critical-wave norms are reported separately from the full field.
    absolute, wave_norms = wave_measurements(amp, h.waves)
    nontrivial = bool(min(abs(amp[1]), abs(amp[2])) > NONTRIVIAL_TOL)
    gauge = gauge_defect(h, u)
    return {
        "component": "X" if component == 0 else "Y",
        "target": float(target), "excess": float(e),
        "amplitudes_complex": [[float(z.real), float(z.imag)] for z in amp],
        "amplitudes_abs": absolute,
        "projection": projection,
        "X": float(amp[0].real), "Y": float((amp[1].real + amp[2].real) / 2.),
        "Z": float(amp[2].real),
        "triad_product": [float(product.real), float(product.imag)],
        "triad_product_abs": abs(product),
        "triad_phase": float(np.angle(product)),
        "full_field_rms": float(np.sqrt(np.mean(u * u))),
        "critical_wave_rms": wave_norms,
        "residuals": {"3N": r3, "5N": r5, "7N": r7,
                       "independent_5N": i5, "independent_7N": i7},
        "gauge_defect": gauge,
        "nontrivial_three_wave": nontrivial,
        "target_error": abs(projection - target),
        "accepted_residuals": max(r5, r7, i5, i7) <= RESIDUAL_TOL,
        "accepted_gauge": gauge <= GAUGE_TOL,
        "trivial_roll_rejected": not nontrivial,
    }


def solve_grid(n, pause_markers, do_x=True):
    pause_check(pause_markers)
    h = Hexagon("even", n, 48, kernel="finite", bias=BIAS)
    roll = Roll("even", n, 48)
    root = crossing(roll, BIAS)
    e0 = float(root["excess"])
    x0 = -float(root["amplitude"])
    roll.mode *= -1
    zroll, _, roll_err = roll.solve(roll.c["critical_mu"] * (1. + e0), BIAS, abs(x0))
    base = seed_from_roll(h, zroll, x0, 0., e0)
    rows = []
    y_targets = [0.0002, 0.0001, 0.00005, 0.000025, 0.0000125]
    # Independent Y controls all restart from the stationary roll anchor.
    for y in y_targets:
        u0 = seed_from_roll(h, zroll, x0, y, e0)
        u, e, hist, status = correct(h, u0, e0, 1, y, pause_markers)
        row = metrics(h, u, e, 1, y, pause_markers)
        row.update({"status": status, "iterations": len(hist),
                    "residual_history": hist, "seed": "stationary_roll",
                    "overlap_previous": None})
        row["overlap_to_anchor"] = float(abs(np.vdot(base.ravel(), u.ravel())) /
                                          (np.linalg.norm(base) * np.linalg.norm(u)))
        row["accepted_sign"] = bool(row["X"] < 0. and 2*row["Y"] > row["Z"] > 0.)
        row["accepted_target"] = bool(row["target_error"] <= 8e-15)
        row["accepted_overlap"] = bool(row["overlap_to_anchor"] >= OVERLAP_TOL)
        row["accepted"] = bool(row["status"] == "converged" and row["accepted_residuals"] and
                                row["accepted_gauge"] and row["accepted_sign"] and
                                row["accepted_target"] and row["accepted_overlap"] and
                                row["nontrivial_three_wave"])
        rows.append(row)
    # Approach the roll from below X(0) and probe two small positive offsets.
    x_targets = [x0 - 2e-6, x0 - 1e-6, x0 - 5e-7, x0 - 2.5e-7,
                 x0 - 1.25e-7, x0 + 5e-7, x0 + 1e-6]
    y_seed = seed_from_roll(h, zroll, x0, y_targets[0], e0)
    y_state, y_e, _, y_status = correct(h, y_seed, e0, 1, y_targets[0], pause_markers)
    previous = y_state if y_status == "converged" else base
    for x in x_targets if do_x else []:
        # Sequential continuation is used for the signed-X probes. A rejected
        # trivial state does not become the next predictor.
        u0 = previous.copy()
        u, e, hist, status = correct(h, u0, y_e, 0, x, pause_markers, maxiter=9)
        row = metrics(h, u, e, 0, x, pause_markers)
        overlap = float(abs(np.vdot(previous.ravel(), u.ravel())) /
                        (np.linalg.norm(previous) * np.linalg.norm(u)))
        row.update({"status": status, "iterations": len(hist),
                    "residual_history": hist, "seed": "last accepted field with the first Y-control gain",
                    "overlap_previous": overlap})
        row["accepted_sign"] = bool(row["X"] < 0. and 2*row["Y"] > row["Z"] > 0.)
        row["accepted_target"] = bool(row["target_error"] <= 8e-15)
        row["accepted_overlap"] = bool(overlap >= OVERLAP_TOL)
        row["accepted"] = bool(row["status"] == "converged" and row["accepted_residuals"] and
                                row["accepted_gauge"] and row["accepted_sign"] and
                                row["accepted_target"] and row["accepted_overlap"] and
                                row["nontrivial_three_wave"])
        rows.append(row)
        if row["accepted"]:
            previous = u
    ys = [r for r in rows if r["component"] == "Y" and r["accepted"]]
    fit = None
    if len(ys) >= 3:
        q = np.array([r["target"]**2 for r in ys])
        dx = np.array([r["X"] - x0 for r in ys])
        coeff = np.polyfit(q, dx, 1)
        fit = {"slope_dX_dY2": float(coeff[0]),
               "intercept": float(coeff[1]),
               "max_abs_fit_error": float(np.max(np.abs(np.polyval(coeff, q)-dx))),
               "x0": x0, "e0": e0}
    return {"n": n, "m": 48, "roll_anchor": {"excess": e0, "x": x0,
            "stationary_residual": float(roll_err), "paired_rate": root["paired_rate"]},
            "y_controls": [r for r in rows if r["component"] == "Y"],
            "x_controls": [r for r in rows if r["component"] == "X"],
            "quadratic_fit": fit}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repo-tools", type=Path, required=True)
    parser.add_argument("--grids", type=int, nargs="+", default=[19, 25])
    parser.add_argument("--pause", type=Path, action="append", default=[])
    parser.add_argument("--skip-x", action="store_true", help="Y-halving controls only")
    args = parser.parse_args()
    # Import path is explicit and read-only; outputs remain under --out.
    os.environ["PYTHONPATH"] = str(args.repo_tools) + os.pathsep + os.environ.get("PYTHONPATH", "")
    pause_markers = [str(p) for p in args.pause]
    pause_check(pause_markers)
    result = {"format": "bressloff-roll-bend-signed-x-v1",
              "model_family": "bressloff_orientation_hypercolumn",
              "source_key": "bressloff-2001",
              "implementation_status": "bounded real negative-roll X/Y obstruction diagnostic",
              "public_claim_level": "finite-grid local diagnostic; no global branch claim",
              "rights_status": "generated data and code only",
              "stability_claim_allowed": False,
              "calibration_claim_allowed": False,
              "bias": BIAS, "kernel": "finite", "orientation_grid": 48,
              "response_grids": {"corrector": "5N", "independent": "7N", "diagnostic": "3N"},
              "coordinates": "signed real X and Y=(A2+A3)/2 under centered inversion",
              "thresholds": {"residual_5N_7N": RESIDUAL_TOL, "gauge": GAUGE_TOL,
                             "overlap": OVERLAP_TOL, "nontrivial_amplitude": NONTRIVIAL_TOL},
              "grids": []}
    for n in args.grids:
        pause_check(pause_markers)
        result["grids"].append(solve_grid(n, pause_markers, not args.skip_x))
    result["limits"] = [
        "Y-controlled X(Y)-X(0) fits are local finite-grid curvature checks only",
        "Controls sample both sides of the negative roll amplitude X(0), far from X=0",
        "trivial roll convergence is rejected and reported separately",
        "A failed solve does not determine the rank or rule out a connection",
        "the switched branch is a distinct nonzero-complex-product family and is not used as this bridge",
    ]
    result["reproducible_cli"] = "python tools/bressloff_roll_bend.py --repo-tools tools --out reports/bressloff-roll-bend.json --grids 19 25 --pause Figure38-123/PAUSE --pause Figure38-124/PAUSE --pause Figure38-125/PAUSE"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
