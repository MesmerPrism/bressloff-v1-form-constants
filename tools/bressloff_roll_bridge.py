"""Continue the negative-product Figure 38 roll family beyond Y=0.0032.

The continuation controls the signed mean of the two weak waves.  It retains
the inversion-even stationary solver used by the prior connection study, but
adds signed-product identity, direct residuals on two response grids, and the
translation-free inversion-odd spectrum.  Newton failure is an unresolved
numerical boundary, never an absence claim.
"""
import argparse
import json
import os
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
from scipy.fft import ifft2, ifftshift

import bressloff_connection as cn
import bressloff_triad as triad
from bressloff_oversample import Padded, b
import bressloff_sectors as sectors


DEFAULT_Y = (.004, .005, .0064, .008, .01, .0128, .016, .02,
             .0256, .032, .04, .05, .064, .08, .1)


def invariants(amplitudes):
    a = np.asarray(amplitudes, dtype=float)
    if a.shape != (3,) or not np.isfinite(a).all():
        raise ValueError("three finite amplitudes required")
    overlap = float((a[1]+a[2])/2)
    if abs(overlap) < 1.e-15:
        raise ValueError("weak-wave amplitude is undefined")
    product = float(np.prod(a))
    return {
        "x": float(a[0]), "y": float(a[1]), "z": float(a[2]),
        "overlap_amplitude": overlap, "product": product,
        "product_class": "negative" if product < 0 else "positive" if product > 0 else "zero",
        "ratio": float(a[0]/overlap),
        "yz_split": float(a[1]-a[2]),
    }


def extension_schedule(start, stop, count):
    if not (0 < start < stop) or count < 1:
        raise ValueError("invalid positive extension schedule")
    return np.linspace(start + (stop-start)/count, stop, count).tolist()


def classify_attempt(converged):
    return "stationary_candidate" if converged else "unresolved_numerical_boundary"


def classify_crossing(left_rate, right_rate):
    return "odd_stability_crossing" if left_rate*right_rate < 0 else "no_sign_change"


def mesh_status(native_residual, refined_residual, tolerance=1.e-8):
    return "mesh_agreement" if max(native_residual, refined_residual) < tolerance else "mesh_unresolved"


def physical_perturbation(vector):
    """Convert a real retained Fourier perturbation to its physical field."""
    v = np.asarray(vector, dtype=float)
    return ifft2(ifftshift(1j*v, axes=(0, 1)), axes=(0, 1), norm="forward").real


def _amplitudes(h, u):
    return h.waves.real @ u.ravel() / u.size


def _odd_diagnostics(h, u, e):
    a = Padded(h, 3*h.n, e)
    block = triad.Odd(sectors.Field(a, u), (0., 0.))
    (rate, err, vector), (second, err2, vector2) = block.pair()
    delta, observed, defect = triad.probe(a, u, rate, vector)
    delta2, observed2, defect2 = triad.probe(a, u, second, vector2)
    amps = _amplitudes(h, u)
    return {
        "odd_rate": float(rate), "odd_second_rate": float(second),
        "odd_eigen_residual": float(err), "odd_second_eigen_residual": float(err2),
        "odd_observed_rate": float(observed), "odd_second_observed_rate": float(observed2),
        "odd_fd_residual": float(defect), "odd_second_fd_residual": float(defect2),
        "phase_share": float(triad.phase_share(h, amps, delta)),
        "second_phase_share": float(triad.phase_share(h, amps, delta2)),
    }


def _field_row(h, u, e, y_target, include_odd=True):
    amps = _amplitudes(h, u)
    inv = invariants(amps)
    native = Padded(h, 3*h.n, e)
    refined = Padded(h, 5*h.n, e)
    native_residual = float(abs(native.rhs(u)).max())
    refined_residual = float(abs(refined.rhs(u)).max())
    row = {"target_y": float(y_target), "excess": float(e), **inv,
           "target_error": float(inv["overlap_amplitude"]-y_target),
           "stationary_residual": native_residual,
           "mesh_residual_p57": native_residual,
           "mesh_residual_p95": refined_residual,
           "mesh_status": mesh_status(native_residual, refined_residual),
           "inversion_even_distance": b.relative(u, b.even(u))}
    if include_odd:
        row.update(_odd_diagnostics(h, u, e))
    return row


def _anchor(h):
    starts, root = cn.arc.from_roll(h)
    first = cn.constrained(h, starts[0], [0., 1.], .0001)
    second = cn.constrained(h, first, [0., 1.], .0002)
    third = cn.through(h, first, second, np.array([0., 1.]), .0032)
    return [first, second, third], root


def _advance(h, prior, target):
    """Secant predictor followed by the existing augmented Newton corrector."""
    return cn.through(h, prior[-2], prior[-1], np.array([0., 1.]), target)


def _refine_crossing(h, left, right, iterations=6):
    """Bisection in signed Y, correcting every midpoint with augmented Newton."""
    left_row = _field_row(h, left.u, left.e, left.y, True)
    right_row = _field_row(h, right.u, right.e, right.y, True)
    if classify_crossing(left_row["odd_rate"], right_row["odd_rate"]) != "odd_stability_crossing":
        return [], None
    records = []
    for _ in range(iterations):
        target = .5*(left.y+right.y)
        midpoint = cn.through(h, left, right, np.array([0., 1.]), target)
        row = _field_row(h, midpoint.u, midpoint.e, target, True)
        row["status"] = "odd_crossing_refinement"
        records.append(row)
        if left_row["odd_rate"]*row["odd_rate"] <= 0:
            right, right_row = midpoint, row
        else:
            left, left_row = midpoint, row
    return records, records[-1]


def _bisect_boundary(h, prior, target, attempts):
    left = prior[-1]
    right = target
    last_error = None
    for level in range(5):
        mid = .5*(left.y+right)
        try:
            q = _advance(h, prior, mid)
        except (ArithmeticError, FloatingPointError, ValueError) as exc:
            last_error = repr(exc)
            right = mid
            continue
        attempts.append({"target_y": mid, "status": "stationary_candidate",
                         "boundary_bisection_level": level})
        left = q
        return q, None
    return None, last_error


def run(work, y_targets=DEFAULT_Y, include_odd=True):
    h = b.Hexagon("even", 19, 48)
    path, root = _anchor(h)
    rows = []
    attempts = []
    crossings = []
    for target in y_targets:
        if target <= .0032:
            raise ValueError("new continuation targets must exceed 0.0032")
        try:
            previous = path[-1]
            q = _advance(h, path, target)
            path.append(q)
            row = _field_row(h, q.u, q.e, target, include_odd)
            row["status"] = classify_attempt(True)
            rows.append(row)
            if (include_odd and len(rows) > 1 and
                    classify_crossing(rows[-2]["odd_rate"], row["odd_rate"]) == "odd_stability_crossing"):
                refined, _ = _refine_crossing(h, previous, q)
                crossings.append({"bracket": [rows[-2]["overlap_amplitude"], row["overlap_amplitude"]],
                                  "classification": "odd_stability_crossing", "rows": refined})
            attempts.append({"target_y": target, "status": row["status"]})
            print(target, row["product_class"], row["x"], row["excess"], flush=True)
        except (ArithmeticError, FloatingPointError, ValueError) as exc:
            attempts.append({"target_y": target, "status": classify_attempt(False),
                             "error": repr(exc)})
            q, error = _bisect_boundary(h, path, target, attempts)
            if q is None:
                attempts[-1]["bisection_error"] = error
                break
            path.append(q)
            row = _field_row(h, q.u, q.e, q.y, include_odd)
            row["status"] = "stationary_candidate_at_refined_step"
            rows.append(row)
            print(q.y, row["product_class"], row["x"], row["excess"], flush=True)
        if work:
            work.mkdir(parents=True, exist_ok=True)
            (work/f"y-{rows[-1]['overlap_amplitude']:.8f}.json").write_text(
                json.dumps(rows[-1], indent=2)+"\n")
    return root, rows, attempts, crossings


def assemble(root, rows, attempts, crossings):
    if not rows:
        raise ValueError("no new stationary roll states")
    for row in rows:
        if row["product_class"] != "negative" or row["overlap_amplitude"] <= .0032:
            raise ValueError("lost negative-product continuation")
        for key in ("stationary_residual", "mesh_residual_p95", "odd_fd_residual"):
            if not np.isfinite(row[key]):
                raise ValueError("non-finite diagnostic")
    for crossing in crossings:
        series = [(rows[0]["overlap_amplitude"], rows[0]["odd_rate"])]
        series.extend((r["overlap_amplitude"], r["odd_rate"]) for r in crossing["rows"])
        series.append((rows[-1]["overlap_amplitude"], rows[-1]["odd_rate"]))
        series.sort()
        pairs = [(a, b) for a, b in zip(series, series[1:]) if a[1]*b[1] <= 0]
        if pairs:
            (ya, ra), (yb, rb) = pairs[0]
            crossing["refined_bracket"] = [ya, yb]
            crossing["linear_zero_estimate"] = ya - ra*(yb-ya)/(rb-ra)
    return {
        "format": "bressloff-roll-bridge-v1",
        "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001",
        "source_url": "https://doi.org/10.1098/rstb.2000.0769",
        "implementation_status": "signed negative-product roll continuation beyond prior Y=0.0032 samples",
        "public_claim_level": "sampled N=19 stationary branch diagnostic with p=57/p=95 mesh checks",
        "rights_status": "generated summary metrics only",
        "calibration_claim_allowed": False,
        "kernel": "finite", "bias": .01, "kind": "even", "m": 48,
        "native_n": 19, "response_grids": [57, 95], "aperture_nodes": 96,
        "control": "signed mean Y=(A2+A3)/2, secant predictor and augmented Newton",
        "prior_evidence": "bressloff-connection-v1 roll rows at Y=0.0001..0.0032",
        "root_reference": root,
        "attempts": attempts,
        "crossings": crossings,
        "rows": rows,
        "summary": {
            "new_states": len(rows),
            "first_new_y": rows[0]["overlap_amplitude"],
            "last_new_y": rows[-1]["overlap_amplitude"],
            "last_product": rows[-1]["product"],
            "max_stationary_residual": max(r["stationary_residual"] for r in rows),
            "max_refined_mesh_residual": max(r["mesh_residual_p95"] for r in rows),
            "min_odd_rate": min(r["odd_rate"] for r in rows),
            "max_odd_rate": max(r["odd_rate"] for r in rows),
            "max_odd_fd_residual": max(r["odd_fd_residual"] for r in rows),
            "min_phase_share": min(r["phase_share"] for r in rows),
            "all_negative_product": all(r["product_class"] == "negative" for r in rows),
            "odd_stability_crossings": len(crossings),
            "boundary_interpretation": "Newton failure is unresolved numerical boundary, not nonexistence",
        },
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--no-odd", action="store_true")
    cli.add_argument("--stop", type=float, default=.1)
    args = cli.parse_args()
    targets = tuple(y for y in DEFAULT_Y if y <= args.stop)
    result = assemble(*run(args.work, targets, not args.no_odd))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
