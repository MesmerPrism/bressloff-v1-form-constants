"""Bounded N31 tangent/envelope diagnostic near the positive-match distance minimum."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np

import bressloff_connection as connection
import bressloff_odd_compare as odd_compare
import bressloff_orbit_distance as orbit
from bressloff_oversample import Padded, independent_rhs
from bressloff_positive_match import phase_agnostic_metrics, positive_metrics


ROOT = Path(__file__).resolve().parents[1]
N, M = 31, 48
TIE_TOL = 1.0e-10
TIE_DERIV_TOL = 1.0e-8
ACCEPTED = ("converged", "converged_relaxed")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def finite_field(path, shape):
    field = np.load(path, allow_pickle=False)
    if field.shape != shape or field.dtype != np.float64 or not np.isfinite(field).all():
        raise ValueError(f"invalid finite field input: {path}")
    return field


def interpolate(u, n):
    from scipy.signal import resample
    result = u
    for axis in (0, 1):
        result = resample(result, n, axis=axis)
    return result


def phase_delta(a, b):
    return float(np.angle(np.exp(1j * (a - b))))


def correct_pair(h, positive_seed, switched_seed, gain):
    positive = connection.Corrector(h).correct(positive_seed, gain)
    switched = odd_compare.fixed_gain_correct(h, switched_seed, gain)
    if switched["status"] not in ACCEPTED:
        raise ArithmeticError(f"fixed_gain_correct failed at {gain}: {switched}")
    p = positive_metrics(h, positive, gain)
    s = phase_agnostic_metrics(h, switched["field"], gain)
    checks = {
        "positive_phase_guard": p["product_magnitude"] > 0 and abs(p["product_phase"]) <= 1.e-8,
        "positive_unequal_guard": p["ratio"] > 1.2,
        "switched_unequal_guard": s["ratio_magnitude"] > 1.2,
        "positive_3n_5n": max(p["residual_3n"], p["residual_5n"],
                                 p["independent_residual_3n"], p["independent_residual_5n"]) < 5.e-12,
        "switched_3n_5n": max(s["residual_3n"], s["residual_5n"],
                                s["independent_residual_3n"], s["independent_residual_5n"]) < 5.e-10,
        "finite_fields": bool(np.isfinite(positive).all() and np.isfinite(switched["field"]).all()),
    }
    if not all(checks.values()):
        raise ArithmeticError(f"branch guard failed at {gain}: {checks}")
    return {"gain": float(gain), "positive": positive, "switched": switched["field"],
            "positive_metrics": p, "switched_metrics": s,
            "switched_status": switched["status"],
            "switched_translation_gauge_residual": switched["translation_gauge_residual"],
            "checks": checks}


def sample_from_fields(h, positive, switched, gain):
    """Validate an already-corrected generated field without resolving it."""
    p = positive_metrics(h, positive, gain)
    s = phase_agnostic_metrics(h, switched, gain)
    checks = {
        "positive_phase_guard": p["product_magnitude"] > 0 and abs(p["product_phase"]) <= 1.e-8,
        "positive_unequal_guard": p["ratio"] > 1.2,
        "switched_unequal_guard": s["ratio_magnitude"] > 1.2,
        "positive_3n_5n": max(p["residual_3n"], p["residual_5n"], p["independent_residual_3n"], p["independent_residual_5n"]) < 5.e-10,
        "switched_3n_5n": max(s["residual_3n"], s["residual_5n"], s["independent_residual_3n"], s["independent_residual_5n"]) < 5.e-9,
        "finite_fields": bool(np.isfinite(positive).all() and np.isfinite(switched).all()),
    }
    if not all(checks.values()):
        raise ArithmeticError(f"stored refinement guard failed at {gain}: {checks}")
    return {"gain": float(gain), "positive": positive, "switched": switched,
            "positive_metrics": p, "switched_metrics": s,
            "switched_status": "verified_stored_field", "checks": checks}


def distance_sample(sample):
    distance, actions = optimized_upper(sample["positive"], sample["switched"])
    sample["distance"] = {"global_lower": distance["global_lower"],
                          "global_upper": distance["global_upper"],
                          "best": actions["best"], "ties": actions["ties"],
                          "candidate_rms": distance["candidate_rms"],
                          "reference_rms": distance["reference_rms"]}
    return sample


def apply_action(field, row, theta):
    coeff = orbit.fftshift(orbit.fft2(field, axes=(0, 1), norm="forward"), axes=(0, 1))
    transformed = orbit.rotated_coefficients(coeff, np.asarray(row["matrix"], dtype=int),
                                              np.asarray(row["axes"], dtype=int))
    n = field.shape[0]
    k = np.arange(-(n // 2), n // 2 + 1)
    transformed *= np.exp(1j * (k[:, None] * theta[0] + k[None, :] * theta[1]))[:, :, None]
    return orbit.ifft2(orbit.ifftshift(transformed, axes=(0, 1)), axes=(0, 1), norm="forward").real


def optimized_upper(reference, candidate):
    result = orbit.orbit_distance(reference, candidate, grid=1024)
    rows = result["symmetries"]
    best = result["best"]
    upper = float(result["global_upper"])
    ties = [r for r in rows if r["relative_distance_upper"] <= upper + TIE_TOL]
    def action(row):
        return {"handed": row["handed"], "turn": row["turn"],
                "matrix": row["matrix"], "axes": next(
                a["axes"].tolist() for a in orbit.symmetries(reference.shape[2])
                    if a["handed"] == row["handed"] and a["turn"] == row["turn"]),
                "theta_rad": row["correlation"]["theta_rad"],
                "upper": float(row["relative_distance_upper"]),
                "tie_count": len(ties),
                "ties": [[int(r["handed"]), int(r["turn"])] for r in ties]}
    return result, {"best": action(best), "ties": [action(row) for row in ties]}


def derivative_at(center, minus, plus, h):
    dp = (plus["switched"] - minus["switched"]) / (2.0 * h)
    du = (plus["positive"] - minus["positive"]) / (2.0 * h)
    fit, actions = optimized_upper(center["positive"], center["switched"])
    p = center["positive"]
    s = center["switched"]
    norm_p = float(np.mean(p * p))
    norm_p_prime = float(2.0 * np.mean(p * du))
    norm_s_prime = float(2.0 * np.mean(s * dp))
    rms = float(np.sqrt(norm_p))
    rows = []
    for action in actions["ties"]:
        aligned = apply_action(s, action, action["theta_rad"])
        aligned_dp = apply_action(dp, action, action["theta_rad"])
        correlation = float(np.mean(p * aligned))
        correlation_prime = float(np.mean(du * aligned) + np.mean(p * aligned_dp))
        numerator = float(norm_p + np.mean(s * s) - 2.0 * correlation)
        numerator_prime = float(norm_p_prime + norm_s_prime - 2.0 * correlation_prime)
        exact_distance = float(np.sqrt(max(0.0, numerator) / norm_p))
        envelope = float(0.5 * exact_distance *
                         (numerator_prime / numerator - norm_p_prime / norm_p))
        rows.append({"handed": action["handed"], "turn": action["turn"],
                     "theta_rad": action["theta_rad"],
                     "envelope_derivative": envelope,
                     "exact_optimized_distance": exact_distance,
                     "optimized_upper": action["upper"],
                     "distance_discrepancy": float(action["upper"] - exact_distance),
                     "norm_p_prime": norm_p_prime, "norm_s_prime": norm_s_prime,
                     "correlation_prime": correlation_prime,
                     "numerator_prime": numerator_prime})
    derivatives = [row["envelope_derivative"] for row in rows]
    return {"step": float(h), "envelope_derivative": rows[0]["envelope_derivative"],
            "tied_envelope_derivatives": rows,
            "tie_derivative_range": float(max(derivatives) - min(derivatives)),
            "ties_agree": bool(max(derivatives) - min(derivatives) <= TIE_DERIV_TOL),
            "positive_rms": rms,
            "positive_rms_derivative": float(norm_p_prime / (2.0 * rms)),
            "aligned_action": actions["best"],
            "optimized_center_upper": float(fit["global_upper"]),
            "grid_lower_excluded": float(fit["global_lower"]),
            "tangent_norms": {"positive": float(np.sqrt(np.mean(du * du))),
                              "switched": float(np.sqrt(np.mean(dp * dp)))}}


def run(args):
    started = time.perf_counter()
    marker = Path(args.pause_marker)
    if marker.exists():
        raise SystemExit("pause marker present; refusing to launch")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    status = args.out_dir / "status.txt"
    status.write_text(f"phase=starting\nsolver_pid={os.getpid()}\noutputs={args.out_dir.as_posix()}\n",
                      encoding="utf-8")
    report = json.loads(args.positive_report.read_text(encoding="utf-8"))
    row8 = next(row for row in report["rows"] if row["alpha"] == 8.0)
    requested_centers = (0.01030, 0.01032, 0.01034)
    requested_steps = (1.e-5, 5.e-6)
    gains = sorted({round(gain + offset * step, 12)
                    for gain in requested_centers for step in requested_steps
                    for offset in (-1, 0, 1)})
    seed_dir = args.positive_dir
    pdesc = row8["n31"]["positive"]["field"]
    sdesc = row8["n31"]["switched"]["field"]
    pseed = finite_field(seed_dir / pdesc["path"], (N, N, M))
    sseed = finite_field(seed_dir / sdesc["path"], (N, N, M))
    if sha256(seed_dir / pdesc["path"]) != pdesc["sha256"] or sha256(seed_dir / sdesc["path"]) != sdesc["sha256"]:
        raise ValueError("verified alpha-8 seed hash mismatch")
    h = connection.b.Hexagon("even", N, M)
    samples = []
    for index, gain in enumerate(gains):
        if marker.exists():
            status.write_text(f"phase=paused\nsolver_pid={os.getpid()}\nstep={index}\nelapsed_s={time.perf_counter()-started:.3f}\noutputs={args.out_dir.as_posix()}\n", encoding="utf-8")
            raise SystemExit("pause marker appeared during run")
        sample = correct_pair(h, pseed, sseed, gain)
        distance, actions = optimized_upper(sample["positive"], sample["switched"])
        sample["distance"] = {"global_lower": distance["global_lower"],
                              "global_upper": distance["global_upper"],
                              "best": actions["best"], "ties": actions["ties"], "candidate_rms": distance["candidate_rms"],
                              "reference_rms": distance["reference_rms"]}
        samples.append(sample)
        status.write_text(f"phase=sampled\nsolver_pid={os.getpid()}\nsample={index+1}/{len(gains)}\ngain={gain:.17g}\nelapsed_s={time.perf_counter()-started:.3f}\noutputs={args.out_dir.as_posix()}\n", encoding="utf-8")
    by_gain = {round(sample["gain"], 12): sample for sample in samples}
    derivs = []
    for gain in requested_centers:
        for step in requested_steps:
            center = by_gain[round(gain, 12)]
            minus = by_gain[round(gain - step, 12)]
            plus = by_gain[round(gain + step, 12)]
            d = derivative_at(center, minus, plus, step)
            d["gain"] = float(gain)
            d["scalar_central_fd_upper"] = float((plus["distance"]["global_upper"] - minus["distance"]["global_upper"]) / (2 * step))
            d["derivative_difference"] = d["envelope_derivative"] - d["scalar_central_fd_upper"]
            derivs.append(d)
    by_center = {gain: [row for row in derivs if row["gain"] == gain] for gain in requested_centers}
    ties_agree = all(row["ties_agree"] for row in derivs)
    d_left = by_center[requested_centers[0]][0]["envelope_derivative"]
    d_right = by_center[requested_centers[-1]][0]["envelope_derivative"]
    root = None
    if ties_agree and d_left * d_right <= 0.0 and d_left != d_right:
        root = float(requested_centers[0] - d_left * (requested_centers[-1] - requested_centers[0]) / (d_right - d_left))
    reference_phase = by_gain[round(requested_centers[0], 12)]["switched_metrics"]["product_phase"]
    output = {
        "format": "bressloff-orbit-tangent-v1", "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001", "implementation_status": "bounded centered tangent with full norm/correlation derivatives and optimized orbit-distance envelope diagnostic",
        "public_claim_level": "finite-grid local diagnostic; no uniqueness or global branch claim",
        "rights_status": "generated summary metrics only", "calibration_claim_allowed": False,
        "grid": "N31 M48", "branch_pair": "positive product and odd/switched fixed-gain branch",
        "seed_provenance": {"positive_dir": "Figure38-117/positive_match", "alpha": 8.0,
                            "positive_sha256": pdesc["sha256"], "switched_sha256": sdesc["sha256"]},
        "sampled_gains": gains, "samples": [{"gain": s["gain"], "positive_metrics": s["positive_metrics"],
            "switched_metrics": s["switched_metrics"], "switched_status": s["switched_status"],
            "phase_difference": phase_delta(s["switched_metrics"]["product_phase"], reference_phase),
            "distance": s["distance"], "checks": s["checks"]} for s in samples],
        "tangent_checks": derivs,
        "derivative_sign_bracket": {"left_gain": requested_centers[0], "right_gain": requested_centers[-1],
            "left_derivative": d_left, "right_derivative": d_right,
            "left_sign": float(np.sign(d_left)), "right_sign": float(np.sign(d_right)),
            "secant_interpolant_root": root, "tie_derivatives_agree": ties_agree,
            "interpretation": "A sign bracket and secant root are reported only when all tied D6 envelope derivatives agree."},
        "symmetry_degeneracy": {"tie_tolerance": TIE_TOL, "tie_derivative_tolerance": TIE_DERIV_TOL,
                                "per_sample": [s["distance"]["ties"] for s in samples]},
        "limits": ["The optimized upper distance is reported; grid lower values are not used for derivative comparisons.",
                   "Candidate norm derivatives use the full untransformed candidate; only correlation applies the retained-square transform.",
                   "Centered branch tangents are finite differences on corrected N31 fields and include the positive RMS denominator derivative.",
                   "A branch switch or symmetry tie can invalidate a smooth envelope derivative; no uniqueness or global connection follows.",
                   "Only the listed stationary fields and finite-difference steps are tested."],
        "next_discriminating_step": "Repeat the centered tangent and symmetry-tie check at independent N37/N45 resolutions if the derivative bracket persists.",
        "reproducible_cli": "$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; python tools/bressloff_orbit_tangent.py --positive-dir Figure38-117/positive_match --positive-report reports/bressloff-positive-match.json --out-dir Figure38-118/orbit_tangent --out Figure38-118/orbit_tangent/result.json --pause-marker Figure38-118/pause"
    }
    args.out.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    status.write_text(f"phase=complete\nsolver_pid={os.getpid()}\nsamples={len(gains)}\nelapsed_s={time.perf_counter()-started:.3f}\noutputs={args.out_dir.as_posix()}\n", encoding="utf-8")
    return output


def run_refinements(args):
    started = time.perf_counter()
    marker = Path(args.pause_marker)
    if marker.exists():
        raise SystemExit("pause marker present; refusing to launch")
    if not args.out.exists():
        raise ValueError("refinement-only requires the existing N31 report")
    output = json.loads(args.out.read_text(encoding="utf-8"))
    prior = json.loads(args.positive_report.read_text(encoding="utf-8"))
    row8 = next(row for row in prior["rows"] if row["alpha"] == 8.0)
    seed_dir = args.positive_dir
    pdesc, sdesc = row8["n31"]["positive"]["field"], row8["n31"]["switched"]["field"]
    pseed31 = finite_field(seed_dir / pdesc["path"], (N, N, M))
    sseed31 = finite_field(seed_dir / sdesc["path"], (N, N, M))
    if sha256(seed_dir / pdesc["path"]) != pdesc["sha256"] or sha256(seed_dir / sdesc["path"]) != sdesc["sha256"]:
        raise ValueError("verified alpha-8 N31 seed hash mismatch")
    branch = json.loads(args.refinement_report.read_text(encoding="utf-8"))
    bounds = json.loads(args.bounds_report.read_text(encoding="utf-8"))
    rows_by_n = {37: {}, 45: {}}
    for row in branch["refinement"]["rows"]:
        if round(float(row["gain"]), 12) in (0.01030, 0.01032, 0.01034):
            for n in (37, 45):
                rows_by_n[n][round(float(row["gain"]), 12)] = row["n" + str(n)]
    bounds_by_n = {int(row["n"]): {round(float(s["gain"]), 12): s for s in row["samples"]}
                   for row in bounds["rows"]}
    status = args.out_dir / "status.txt"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    status.write_text(f"phase=refinements_starting\nsolver_pid={os.getpid()}\noutputs={args.out_dir.as_posix()}\n", encoding="utf-8")
    requested = (0.01030, 0.01032, 0.01034)
    step = 5.e-6
    refinement_outputs = []
    for n in (37, 45):
        h = connection.b.Hexagon("even", n, M)
        pseed, sseed = interpolate(pseed31, n), interpolate(sseed31, n)
        samples = {}
        for gain in sorted({round(g + off * step, 12) for g in requested for off in (-1, 0, 1)}):
            if marker.exists():
                status.write_text(f"phase=refinements_paused\nsolver_pid={os.getpid()}\ngrid=N{n}\ngain={gain}\nelapsed_s={time.perf_counter()-started:.3f}\noutputs={args.out_dir.as_posix()}\n", encoding="utf-8")
                raise SystemExit("pause marker appeared during refinement")
            sample = correct_pair(h, pseed, sseed, gain)
            distance_sample(sample)
            samples[gain] = sample
            status.write_text(f"phase=refinements_sampled\nsolver_pid={os.getpid()}\ngrid=N{n}\ngain={gain}\nelapsed_s={time.perf_counter()-started:.3f}\noutputs={args.out_dir.as_posix()}\n", encoding="utf-8")
        checks = []
        for gain in requested:
            center = samples[round(gain, 12)]
            center_ref = rows_by_n[n][round(gain, 12)]
            center_paths = center_ref["fields"]
            verified = {}
            for label, descriptor in (("positive", center_paths["positive"]), ("switched", center_paths["switched"])):
                path = args.refinement_dir / descriptor["path"]
                field = finite_field(path, (n, n, M))
                if sha256(path) != descriptor["sha256"]:
                    raise ValueError(f"stored N{n} {label} hash mismatch at {gain}")
                verified[label] = field
            stored = sample_from_fields(h, verified["positive"], verified["switched"], gain)
            distance_sample(stored)
            if abs(stored["distance"]["global_upper"] - center["distance"]["global_upper"]) > 2.e-8:
                raise ValueError(f"restart/stored N{n} center mismatch at {gain}")
            d = derivative_at(center, samples[round(gain-step, 12)], samples[round(gain+step, 12)], step)
            d["gain"] = gain
            d["scalar_central_fd_upper"] = float((samples[round(gain+step, 12)]["distance"]["global_upper"] - samples[round(gain-step, 12)]["distance"]["global_upper"]) / (2 * step))
            d["derivative_difference"] = d["envelope_derivative"] - d["scalar_central_fd_upper"]
            b = bounds_by_n[n].get(round(gain, 12))
            d["orbit_bounds_comparison"] = None if b is None else {
                "reference_lower": b["lower"], "reference_upper": b["upper"],
                "restart_upper": center["distance"]["global_upper"],
                "restart_minus_reference_upper": center["distance"]["global_upper"] - b["upper"]}
            d["stored_center_verification"] = {"hashes_verified": True,
                                                 "distance_upper": stored["distance"]["global_upper"],
                                                 "phase": stored["switched_metrics"]["product_phase"],
                                                 "checks": stored["checks"]}
            checks.append(d)
        refinement_outputs.append({"grid": f"N{n} M48", "step": step,
            "sampled_gains": sorted(samples), "tangent_checks": checks,
            "tie_derivatives_agree": all(d["ties_agree"] for d in checks),
            "all_sample_guards_passed": all(all(s["checks"].values()) for s in samples.values())})
    output["refinements"] = refinement_outputs
    output["next_discriminating_step"] = "Refine angular sampling and the difference step before estimating a continuous minimum."
    output["reproducible_cli"] = output["reproducible_cli"] + " ; python tools/bressloff_orbit_tangent.py --refinement-only --positive-dir Figure38-117/positive_match --positive-report reports/bressloff-positive-match.json --refinement-dir Figure38-118/branch_minimum --refinement-report reports/bressloff-branch-minimum.json --bounds-report reports/bressloff-orbit-bounds.json --out-dir Figure38-118/orbit_tangent --out Figure38-118/orbit_tangent/result.json --pause-marker Figure38-118/pause ; python tools/bressloff_orbit_tangent.py --root-only --positive-dir Figure38-117/positive_match --positive-report reports/bressloff-positive-match.json --out-dir Figure38-118/orbit_tangent --out Figure38-118/orbit_tangent/result.json --pause-marker Figure38-118/pause"
    output["limits"].append("N37/N45 refinement side fields were restarted from interpolated verified N31 alpha-8 seeds; stored center fields were independently hash and residual checked.")
    args.out.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    status.write_text(f"phase=refinements_complete\nsolver_pid={os.getpid()}\nelapsed_s={time.perf_counter()-started:.3f}\noutputs={args.out_dir.as_posix()}\n", encoding="utf-8")
    return output


def run_root_refinement(args):
    started = time.perf_counter()
    marker = Path(args.pause_marker)
    if marker.exists():
        raise SystemExit("pause marker present; refusing to launch")
    output = json.loads(args.out.read_text(encoding="utf-8"))
    prior = json.loads(args.positive_report.read_text(encoding="utf-8"))
    row8 = next(row for row in prior["rows"] if row["alpha"] == 8.0)
    seed_dir = args.positive_dir
    pdesc, sdesc = row8["n31"]["positive"]["field"], row8["n31"]["switched"]["field"]
    pseed31 = finite_field(seed_dir / pdesc["path"], (N, N, M))
    sseed31 = finite_field(seed_dir / sdesc["path"], (N, N, M))
    if sha256(seed_dir / pdesc["path"]) != pdesc["sha256"] or sha256(seed_dir / sdesc["path"]) != sdesc["sha256"]:
        raise ValueError("verified alpha-8 N31 seed hash mismatch")
    root = float(output["derivative_sign_bracket"]["secant_interpolant_root"])
    step = 5.e-6
    h = connection.b.Hexagon("even", 45, M)
    pseed, sseed = interpolate(pseed31, 45), interpolate(sseed31, 45)
    status = args.out_dir / "status.txt"
    status.write_text(f"phase=root_refinement_starting\nsolver_pid={os.getpid()}\noutputs={args.out_dir.as_posix()}\n", encoding="utf-8")
    samples = {}
    for gain in (round(root-step, 12), round(root, 12), round(root+step, 12)):
        if marker.exists():
            raise SystemExit("pause marker appeared during root refinement")
        sample = correct_pair(h, pseed, sseed, gain)
        distance_sample(sample)
        samples[gain] = sample
        status.write_text(f"phase=root_refinement_sampled\nsolver_pid={os.getpid()}\ngain={gain}\nelapsed_s={time.perf_counter()-started:.3f}\noutputs={args.out_dir.as_posix()}\n", encoding="utf-8")
    center = samples[round(root, 12)]
    derivative = derivative_at(center, samples[round(root-step, 12)], samples[round(root+step, 12)], step)
    derivative.update({"gain": root, "requested_step": step,
                       "scalar_central_fd_upper": float((samples[round(root+step, 12)]["distance"]["global_upper"] - samples[round(root-step, 12)]["distance"]["global_upper"]) / (2 * step))})
    derivative["derivative_difference"] = derivative["envelope_derivative"] - derivative["scalar_central_fd_upper"]
    derivative["root_interpretation"] = "Measured N45 tangent at the N31 secant-interpolant proposal; not an independently located N45 root."
    output["refinements"][1]["proposed_root_test"] = {"grid": "N45 M48", "gain": root,
        "step": step, "derivative": derivative,
        "samples": [{"gain": s["gain"], "distance": s["distance"],
                      "phase": s["switched_metrics"]["product_phase"], "checks": s["checks"]}
                     for s in samples.values()]}
    args.out.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    status.write_text(f"phase=root_refinement_complete\nsolver_pid={os.getpid()}\nelapsed_s={time.perf_counter()-started:.3f}\noutputs={args.out_dir.as_posix()}\n", encoding="utf-8")
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--positive-dir", type=Path, required=True)
    parser.add_argument("--positive-report", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pause-marker", type=Path, required=True)
    parser.add_argument("--refinement-only", action="store_true")
    parser.add_argument("--refinement-dir", type=Path, default=Path("Figure38-118/branch_minimum"))
    parser.add_argument("--refinement-report", type=Path, default=Path("reports/bressloff-branch-minimum.json"))
    parser.add_argument("--bounds-report", type=Path, default=Path("reports/bressloff-orbit-bounds.json"))
    parser.add_argument("--root-only", action="store_true")
    args = parser.parse_args()
    run_root_refinement(args) if args.root_only else (run_refinements(args) if args.refinement_only else run(args))


if __name__ == "__main__":
    main()
