"""Bounded Figure 38 positive-product branch-gap zero diagnostic."""
import argparse
import hashlib
import json
import os
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np

import bressloff_branch_angular as angular
import bressloff_connection as connection
import bressloff_odd_compare as odd_compare
import bressloff_orbit_bounds as orbit_bounds
from bressloff_oversample import Padded, independent_rhs

N, M = 45, 72
GAINS = (0.01030, 0.01031, 0.01032, 0.01033, 0.01034)
SOURCE_GAINS = (0.01030, 0.01032, 0.01034)
SEED_NAMES = {
    (0.01030, "positive"): "positive-gain_0_01030-n45-m72.npy",
    (0.01030, "switched"): "switched-gain_0_01030-n45-m72.npy",
    (0.01032, "positive"): "positive-gain_0_01032-n45-m72.npy",
    (0.01032, "switched"): "switched-gain_0_01032-n45-m72.npy",
    (0.01034, "positive"): "positive-gain_0_01034-n45-m72.npy",
    (0.01034, "switched"): "switched-gain_0_01034-n45-m72.npy",
}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_pause(marker):
    if marker is not None and Path(marker).exists():
        raise RuntimeError(f"pause marker present: {marker}")


def load_seed(path, shape=(N, N, M)):
    field = np.load(path, allow_pickle=False)
    if field.shape != tuple(shape) or field.dtype != np.float64 or not np.isfinite(field).all():
        raise ValueError(f"invalid generated seed: {path}")
    return field


def wrapped_phase_gap(left, right):
    return float(np.angle(np.exp(1j * (float(left) - float(right)))))


def zero_candidate(gains, values):
    x, y = np.asarray(gains, dtype=float), np.asarray(values, dtype=float)
    if x.size != 3 or y.size != 3 or not np.all(np.diff(x) > 0):
        raise ValueError("three strictly increasing samples required")
    left_slope = float((y[1] - y[0]) / (x[1] - x[0]))
    right_slope = float((y[2] - y[1]) / (x[2] - x[1]))
    curvature = float((y[2] - 2 * y[1] + y[0]) / ((x[1] - x[0]) ** 2))
    result = {"gain": float(x[1]), "left_slope": left_slope, "right_slope": right_slope,
              "curvature": curvature, "value": float(y[1]),
              "bracket": [float(x[0]), float(x[2])],
              "bracketed": bool(left_slope < 0.0 and right_slope > 0.0)}
    if not result["bracketed"]:
        result.update(status="no_bracket", reason="slopes_are_not_opposite")
        return result
    coefficients = np.polyfit(x, y, 2)
    vertex = float(-coefficients[1] / (2.0 * coefficients[0]))
    result.update(status="bracketed_minimum", quadratic_coefficients=coefficients.tolist(),
                  quadratic_vertex=vertex, quadratic_value=float(np.polyval(coefficients, vertex)))
    return result


def brackets_consistent(new, archived, tolerance=1e-12):
    return bool(float(new["lower"]) <= float(archived["upper"]) + tolerance and
                float(archived["lower"]) <= float(new["upper"]) + tolerance)


def amplitudes(h, field):
    return h.waves.conj() @ field.ravel() / field.size


def checks(h, field, gain):
    amp = amplitudes(h, field)
    product = np.prod(amp)
    result = {"amplitude_magnitudes": [float(abs(value)) for value in amp],
              "invariant_phase": float(np.angle(product)),
              "rms": float(np.sqrt(np.mean(field * field)))}
    for factor in (3, 5, 7):
        padded = Padded(h, factor * h.n, gain)
        result[f"residual_{factor}n"] = float(np.max(np.abs(padded.rhs(field))))
        result[f"independent_residual_{factor}n"] = float(np.max(np.abs(independent_rhs(padded, field))))
    result["minimum_amplitude"] = min(result["amplitude_magnitudes"])
    return result


def descriptor(path):
    field = load_seed(path)
    return {"path": path.name, "sha256": digest(path), "shape": list(field.shape)}


def verified_seed_entries(validated_report, input_dir):
    report = json.loads(Path(validated_report).read_text(encoding="utf-8"))
    rows = {(float(row.get("gain")), int(row.get("n", -1)), int(row.get("m", -1))): row
            for row in report.get("rows", [])}
    entries = {}
    for gain in SOURCE_GAINS:
        row = rows.get((gain, N, M))
        if row is None:
            raise ValueError(f"missing N45/M72 row for gain {gain}")
        for side in ("positive", "switched"):
            info = row.get("fields", {}).get(side)
            if not info or not info.get("path") or not info.get("sha256"):
                raise ValueError(f"missing N45/M72 {side} field descriptor for gain {gain}")
            path = Path(input_dir) / info["path"]
            if not path.exists() or digest(path) != info["sha256"]:
                raise ValueError(f"seed hash mismatch for N45/M72 {gain} {side}")
            field = load_seed(path)
            if info.get("shape") != [N, N, M]:
                raise ValueError(f"invalid N45/M72 descriptor shape for gain {gain} {side}")
            entries[(gain, side)] = {"field": field, "descriptor": descriptor(path), "row": row}
    return entries


def branch_switch_record(status, iterations, checks, translation_gauge_residual):
    return {"gain": 0.01032, "status": status, "iterations": int(iterations),
            "field_retained": False, "checks": checks,
            "translation_gauge_residual": float(translation_gauge_residual),
            "interpretation": "midpoint seed trial only; no Jacobian-zero or branch-connection claim"}


def narrow_bound_comparison(center, quadratic):
    separation = max(float(center["lower"]) - float(quadratic["upper"]),
                     float(quadratic["lower"]) - float(center["upper"]), 0.0)
    return {"comparison_scope": "new narrow optimized upper estimates",
            "center_interval": [float(center["lower"]), float(center["upper"])],
            "quadratic_interval": [float(quadratic["lower"]), float(quadratic["upper"])],
            "narrow_bounds_disjoint": bool(separation > 0.0),
            "separation": separation,
            "interpretation": "disjoint narrow intervals are separate from archived coarse-interval agreement"}


def solve_pair(h, positive_seed, switched_seed, gain):
    positive = connection.Corrector(h).correct(positive_seed, gain)
    switched_result = odd_compare.fixed_gain_correct(h, switched_seed, gain)
    if switched_result["status"] not in ("converged", "converged_relaxed"):
        raise ArithmeticError(f"switched corrector failed at gain {gain}")
    switched = switched_result["field"]
    positive_checks = checks(h, positive, gain)
    switched_checks = checks(h, switched, gain)
    worst = max(value for row in (positive_checks, switched_checks)
                for key, value in row.items() if key.endswith("residual_5n") or key.endswith("residual_7n"))
    if worst > 2e-8:
        raise ArithmeticError(f"independent residual guard failed at gain {gain}: {worst}")
    gap = orbit_bounds.distances(positive, switched, grid=128, depth=13)
    return positive, switched, {"positive": positive_checks, "switched": switched_checks,
                                "phase_gap": wrapped_phase_gap(switched_checks["invariant_phase"],
                                                                positive_checks["invariant_phase"]),
                                "orbit_gap": gap}


def save_field(path, field):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.asarray(field, dtype=np.float64), allow_pickle=False)
    return descriptor(path)


def archived_comparison(args, rows):
    archived = json.loads(args.validated_report.read_text(encoding="utf-8"))
    selected = {(float(row["gain"]), int(row["n"]), int(row["m"])): row
                for row in archived["rows"]}
    comparisons = []
    for row in rows:
        if row["gain"] not in SOURCE_GAINS:
            continue
        old = selected[(row["gain"], N, M)]["distance"]
        new = row["orbit_gap"]
        lower_error = abs(float(new["lower"]) - float(old["lower"]))
        upper_error = abs(float(new["upper"]) - float(old["upper"]))
        overlap_margin = min(float(new["upper"]) - float(old["lower"]),
                             float(old["upper"]) - float(new["lower"]))
        comparisons.append({"gain": row["gain"], "new_lower": new["lower"], "new_upper": new["upper"],
                            "archived_lower": old["lower"], "archived_upper": old["upper"],
                            "lower_abs_difference": lower_error, "upper_abs_difference": upper_error,
                            "overlap_margin": overlap_margin,
                            "brackets_consistent": brackets_consistent(new, old)})
    if len(comparisons) != 3 or not all(item["brackets_consistent"] for item in comparisons):
        raise ArithmeticError("M72 reuse comparison disagrees with archived branch-angular brackets")
    return {"source": "reports/bressloff-branch-angular.json",
            "comparison_rule": "new and archived D6/translation quotient intervals must overlap; endpoint equality is not required",
            "tolerance": 1e-12, "matching_rows": comparisons, "all_brackets_consistent": True}


def run(args):
    check_pause(args.pause_marker)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.status.parent.mkdir(parents=True, exist_ok=True)
    status = lambda phase, iterations, results: args.status.write_text(
        f"pid={os.getpid()} phase={phase} iterations={iterations} results={results}\n", encoding="utf-8")
    h = angular.angular_hexagon(N, M)
    verified = verified_seed_entries(args.validated_report, args.input_dir)
    source = {(gain, side): item["field"] for (gain, side), item in verified.items()}
    rows = []
    status("starting", 0, "running")
    for index, gain in enumerate(GAINS, 1):
        check_pause(args.pause_marker)
        nearest = min(SOURCE_GAINS, key=lambda value: abs(value - gain))
        positive, switched, detail = solve_pair(h, source[(nearest, "positive")],
                                                source[(nearest, "switched")], gain)
        rows.append({"gain": gain, "seed_gain": nearest, "positive": detail["positive"],
                     "switched": detail["switched"], "phase_gap": detail["phase_gap"],
                     "orbit_gap": detail["orbit_gap"],
                     "fields": {"positive": save_field(args.work_dir / f"positive-{gain:.5f}.npy", positive),
                                "switched": save_field(args.work_dir / f"switched-{gain:.5f}.npy", switched)}})
        status("continuation", index, f"gain={gain}")

    reuse = archived_comparison(args, rows)
    gaps = [row["orbit_gap"]["upper"] for row in rows]
    candidate = zero_candidate([row["gain"] for row in rows[1:4]], gaps[1:4])
    status("validated", len(GAINS), "archived_brackets=consistent")
    quadratic_refinement = None
    narrow_comparison = None
    center = next(row for row in rows if row["gain"] == 0.01032)
    positive_center = load_seed(args.work_dir / center["fields"]["positive"]["path"])
    switched_center = load_seed(args.work_dir / center["fields"]["switched"]["path"])
    if candidate["bracketed"]:
        vertex = candidate["quadratic_vertex"]
        nearest = min(SOURCE_GAINS, key=lambda value: abs(value - vertex))
        check_pause(args.pause_marker)
        status("quadratic_refinement", len(GAINS) + 1, f"gain={vertex:.8f}")
        positive_min, switched_min, detail = solve_pair(
            h, source[(nearest, "positive")], source[(nearest, "switched")], vertex)
        gap_tolerance = max(float(row["orbit_gap"]["upper"] - row["orbit_gap"]["lower"]) for row in rows)
        quadratic_refinement = {"gain": vertex, "seed_gain": nearest, "positive": detail["positive"],
                                "switched": detail["switched"], "orbit_gap": detail["orbit_gap"],
                                "gap_tolerance_max": gap_tolerance,
                                "center_upper_minus_quadratic_upper": float(center["orbit_gap"]["upper"] - detail["orbit_gap"]["upper"]),
                                "fields": {"positive": save_field(args.work_dir / "positive-quadratic-min.npy", positive_min),
                                           "switched": save_field(args.work_dir / "switched-quadratic-min.npy", switched_min)}}
        narrow_comparison = narrow_bound_comparison(center["orbit_gap"], detail["orbit_gap"])
    check_pause(args.pause_marker)
    status("midpoint_seed_trial", len(GAINS) + 2, "gain=0.01032")
    midpoint = 0.5 * (positive_center + switched_center)
    switch_result = odd_compare.fixed_gain_correct(h, midpoint, 0.01032)
    branch_switch = branch_switch_record(
        switch_result["status"], switch_result["iterations"],
        checks(h, switch_result["field"], 0.01032),
        switch_result["translation_gauge_residual"])
    report = {
        "format": "bressloff-branch-zero-v1", "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001", "rights_status": "generated summary metrics only",
        "calibration_claim_allowed": False, "stability_claim_allowed": False,
        "implementation_status": "bounded matched-parameter continuation with tracked-report seed hashes, D6/translation quotient, quadratic narrow-minimum refinement, and midpoint seed trial",
        "public_claim_level": "finite-grid candidate zero diagnostic; no intervening connection claim",
        "grid": {"spatial": N, "orientations": M, "gains": list(GAINS)},
        "input_family": "generated Figure38-119 branch_angular N45 M72 positive and switched fields",
        "validated_seed_report": "reports/bressloff-branch-angular.json",
        "input_seed_hashes_verified": True,
        "input_seed_descriptors": {f"{gain:.5f}-{side}": verified[(gain, side)]["descriptor"]
                                   for gain in SOURCE_GAINS for side in ("positive", "switched")},
        "continuation_rows": rows, "archived_comparison": reuse,
        "candidate_zero": candidate, "quadratic_refinement": quadratic_refinement,
        "narrow_bound_comparison": narrow_comparison,
        "branch_switch": branch_switch,
        "translation_policy": "the same 12-symmetry D6 actions and translation quotient as branch-angular/orbit-bounds are used; no translation null is called a crossing",
        "crossing_assessment": {"genuine_crossing": False, "rank_label_only": False,
                                "nontranslation_eigenvalue_zero_verified": False,
                                "reason": "the only zero test is opposite one-sided slopes of the optimized upper estimate; this is not a Jacobian eigenvalue test"},
        "limits": ["Interleaved gains are restarted from the nearest verified M72 seed, not a full pseudo-arclength continuation.",
                   "The new central and quadratic narrow bounds are disjoint, while agreement with older coarser estimates is reported separately by interval overlap.",
                   "The quadratic vertex is a local estimate with the reported bracket tolerance; the midpoint switch is a seed trial only.",
                   "Unsampled gains may do better; these samples do not establish a continuous or global minimum.",
                   "No completeness, stability, or global connection claim follows.",
                   "No rank-5/6 high-gain spectrum was computed."],
        "reproducible_cli": "python tools/bressloff_branch_zero.py --input-dir Figure38-119/branch_angular --validated-report reports/bressloff-branch-angular.json --out reports/bressloff-branch-zero.json --work-dir Figure38-120/branch_zero/fresh --status Figure38-120/branch_zero/status.txt --pause-marker Figure38-120/PAUSE",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    status("complete", len(GAINS) + 2, f"candidate={candidate['status']};quadratic_gain={candidate.get('quadratic_vertex')};switch={switch_result['status']}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--validated-report", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--status", type=Path, required=True)
    parser.add_argument("--pause-marker", type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
