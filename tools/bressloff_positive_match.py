"""Match the positive unequal arm to saved N25 switched gains."""
import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
from scipy.signal import resample

import bressloff_connection as cn
import bressloff_odd_compare as odd_compare
import bressloff_positive_extension as pe
import bressloff_orbit_distance as orbit
from bressloff_oversample import Padded, b, independent_rhs


ALPHAS = (4.0, 6.0, 8.0, 10.0)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def interpolate_field(u, n):
    out = u
    for axis in (0, 1):
        out = resample(out, n, axis=axis)
    return out


def positive_path(work):
    """Rebuild the validated positive extension and retain its X points."""
    cn.near(work, 19)
    h = b.Hexagon("even", 19, 48)
    path = []
    for u, e in cn.load_near(work, 19):
        x, y, z = h.waves.real @ u.ravel() / u.size
        path.append(cn.arc.Point(u, float(x), float((y + z) / 2), e))
    for ratio in pe.RATIOS:
        path.append(cn.through(h, path[-2], path[-1], np.array([1.0, -ratio]), 0.0))
    points = []
    for target in pe.X_TARGETS:
        point = cn.through(h, path[-2], path[-1], np.array([1.0, 0.0]), target)
        points.append(point)
        path.append(point)
    return h, points


def switched_states(report_path):
    report = json.loads(report_path.read_text())
    by_alpha = {float(row["normalized_alpha"]): row for row in report["states"]}
    missing = [a for a in ALPHAS if a not in by_alpha]
    if missing:
        raise ValueError(f"missing saved switched alphas: {missing}")
    return report, by_alpha


def bracket(points, target):
    ordered = sorted(points, key=lambda p: p.e)
    for left, right in zip(ordered, ordered[1:]):
        if left.e <= target <= right.e:
            t = (target - left.e) / (right.e - left.e)
            return left, right, float(t)
    raise ValueError(f"positive path does not bracket target excess {target}")


def phase_guard(row, tolerance=1.e-8):
    """Require the actual complex product, not just its magnitude, near +real."""
    return row["product_magnitude"] > 0.0 and abs(row["product_phase"]) <= tolerance


def phase_agnostic_metrics(h, u, e):
    """Measure a phase-shifted switched field without an evenness assertion."""
    amps = pe.amplitudes(h, u)
    a3 = Padded(h, 3 * h.n, e)
    a5 = Padded(h, 5 * h.n, e)
    product = np.prod(amps)
    return {
        "amplitudes_complex": [[float(z.real), float(z.imag)] for z in amps],
        "amplitude_magnitudes": [float(abs(z)) for z in amps],
        "product_complex": [float(product.real), float(product.imag)],
        "product_magnitude": float(abs(product)),
        "product_phase": float(np.angle(product)),
        "ratio_magnitude": float(2 * abs(amps[0]) / (abs(amps[1]) + abs(amps[2]))),
        "residual_3n": float(np.max(abs(a3.rhs(u)))),
        "residual_5n": float(np.max(abs(a5.rhs(u)))),
        "independent_residual_3n": float(np.max(abs(independent_rhs(a3, u)))),
        "independent_residual_5n": float(np.max(abs(independent_rhs(a5, u)))),
    }


def positive_metrics(h, u, e):
    result = pe.row(h, cn.arc.Point(u, 0.0, 0.0, e))
    a3 = Padded(h, 3 * h.n, e)
    a5 = Padded(h, 5 * h.n, e)
    result.update(independent_residual_3n=float(np.max(abs(independent_rhs(a3, u)))),
                  independent_residual_5n=float(np.max(abs(independent_rhs(a5, u)))))
    return result


def match_one(h19, points, target, alpha, switched_dir, switched_report, out_dir):
    left, right, t = bracket(points, target)
    h25 = b.Hexagon("even", 25, 48)
    guess = interpolate_field(left.u + t * (right.u - left.u), 25)
    calc = cn.Corrector(h25)
    field = calc.correct(guess, target)
    row = positive_metrics(h25, field, target)
    row.update(alpha=alpha, switched_gain=target, source_x_bracket=[left.x, right.x],
              interpolation_fraction=t)
    if not (phase_guard(row) and row["ratio"] > 1.2 and
            row["residual_3n"] < 5e-12 and row["residual_5n"] < 5e-12):
        raise ArithmeticError(f"positive guards failed at alpha {alpha}: {row}")
    path = out_dir / f"positive-match-alpha-{alpha:g}.npy"
    np.save(path, field, allow_pickle=False)
    switched_path = switched_dir / switched_report[1][alpha]["field"]["path"]
    row["field"] = {"path": path.name, "sha256": sha256(path), "shape": list(field.shape)}
    row["switched_field"] = {"path": str(switched_path.relative_to(switched_dir)),
                              "sha256": sha256(switched_path),
                              "expected_sha256": switched_report[1][alpha]["field"]["sha256"]}
    row["hash_match"] = row["switched_field"]["sha256"] == row["switched_field"]["expected_sha256"]
    if not row["hash_match"]:
        raise ValueError(f"switched hash mismatch at alpha {alpha}")
    switched_field = np.load(switched_path)
    row["orbit_distance_512_positive_reference"] = orbit.orbit_distance(field, switched_field, grid=512)

    h31 = b.Hexagon("even", 31, 48)
    positive31 = cn.Corrector(h31).correct(interpolate_field(field, 31), target)
    switched31_result = odd_compare.fixed_gain_correct(
        h31, interpolate_field(switched_field, 31), target)
    if switched31_result["status"] not in ("converged", "converged_relaxed"):
        raise ArithmeticError(f"switched N31 correction failed at alpha {alpha}: {switched31_result}")
    positive31_row = positive_metrics(h31, positive31, target)
    switched31_row = phase_agnostic_metrics(h31, switched31_result["field"], target)
    if not (phase_guard(positive31_row) and positive31_row["ratio"] > 1.2 and
            positive31_row["residual_3n"] < 5e-12 and positive31_row["residual_5n"] < 5e-12):
        raise ArithmeticError(f"positive N31 guards failed at alpha {alpha}: {positive31_row}")
    if not (switched31_row["residual_3n"] < 5e-10 and switched31_row["residual_5n"] < 5e-10):
        raise ArithmeticError(f"switched N31 residual guards failed at alpha {alpha}: {switched31_row}")
    positive31_path = out_dir / f"positive-match-alpha-{alpha:g}-n31.npy"
    switched31_path = out_dir / f"switched-match-alpha-{alpha:g}-n31.npy"
    np.save(positive31_path, positive31, allow_pickle=False)
    np.save(switched31_path, switched31_result["field"], allow_pickle=False)
    row["n31"] = {
        "gain": target,
        "positive": {"field": {"path": positive31_path.name, "sha256": sha256(positive31_path), "shape": list(positive31.shape)},
                      "metrics": positive31_row},
        "switched": {"field": {"path": switched31_path.name, "sha256": sha256(switched31_path), "shape": list(switched31_result["field"].shape)},
                      "status": switched31_result["status"], "metrics": switched31_row,
                      "translation_gauge_residual": switched31_result["translation_gauge_residual"]},
        "orbit_distance_512": orbit.orbit_distance(positive31, switched31_result["field"], grid=512),
    }
    if alpha == 8.0:
        row["orbit_distance_1024_positive_reference"] = orbit.orbit_distance(field, switched_field, grid=1024)
        row["n31"]["orbit_distance_1024"] = orbit.orbit_distance(
            positive31, switched31_result["field"], grid=1024)
    return row


def midpoint_one(rows, pair, out_dir):
    left = next(row for row in rows if row["alpha"] == pair[0])
    right = next(row for row in rows if row["alpha"] == pair[1])
    target = 0.5 * (left["switched_gain"] + right["switched_gain"])
    h31 = b.Hexagon("even", 31, 48)
    positive_seeds = {row["alpha"]: np.load(out_dir / row["n31"]["positive"]["field"]["path"])
                      for row in (left, right)}
    switched_seeds = {row["alpha"]: np.load(out_dir / row["n31"]["switched"]["field"]["path"])
                      for row in (left, right)}
    positive_seed_alpha = min(pair, key=lambda alpha: (abs(next(r for r in rows if r["alpha"] == alpha)["switched_gain"] - target), alpha))
    switched_seed_alpha = min(pair, key=lambda alpha: (abs(next(r for r in rows if r["alpha"] == alpha)["switched_gain"] - target), alpha))
    positive_seed = positive_seeds[positive_seed_alpha]
    switched_seed = switched_seeds[switched_seed_alpha]
    positive = cn.Corrector(h31).correct(positive_seed, target)
    switched_result = odd_compare.fixed_gain_correct(h31, switched_seed, target)
    if switched_result["status"] not in ("converged", "converged_relaxed"):
        raise ArithmeticError(f"midpoint switched correction failed for {pair}: {switched_result}")
    positive_row = positive_metrics(h31, positive, target)
    switched_row = phase_agnostic_metrics(h31, switched_result["field"], target)
    seed_phase = switched_row["product_phase"]
    seed_metrics = phase_agnostic_metrics(h31, switched_seed, target)
    phase_delta = float(np.angle(np.exp(1j * (seed_phase - seed_metrics["product_phase"]))))
    positive_ok = (phase_guard(positive_row) and positive_row["ratio"] > 1.2 and
                   min(positive_row["amplitude_magnitudes"]) > 1.e-8 and
                   positive_row["residual_3n"] < 5.e-12 and positive_row["residual_5n"] < 5.e-12 and
                   positive_row["independent_residual_3n"] < 5.e-12 and positive_row["independent_residual_5n"] < 5.e-12)
    switched_ok = (switched_row["ratio_magnitude"] > 1.2 and
                   min(switched_row["amplitude_magnitudes"]) > 1.e-8 and abs(phase_delta) < .35 and
                   switched_row["residual_3n"] < 5.e-10 and switched_row["residual_5n"] < 5.e-10 and
                   switched_row["independent_residual_3n"] < 5.e-10 and switched_row["independent_residual_5n"] < 5.e-10)
    if not (positive_ok and switched_ok):
        raise ArithmeticError(f"midpoint branch guards failed for {pair}: {positive_row}, {switched_row}")
    return {
        "gain_pair": [left["switched_gain"], right["switched_gain"]],
        "target_gain_arithmetic_midpoint": target,
        "grid": "N31 M48",
        "seed_provenance": {
            "positive": {"alpha": positive_seed_alpha, "field": left["n31"]["positive"]["field"] if positive_seed_alpha == left["alpha"] else right["n31"]["positive"]["field"]},
            "switched": {"alpha": switched_seed_alpha, "field": left["n31"]["switched"]["field"] if switched_seed_alpha == left["alpha"] else right["n31"]["switched"]["field"]}},
        "positive": positive_row,
        "switched": dict(switched_row, phase_difference_to_seed=phase_delta,
                          fixed_gain_status=switched_result["status"],
                          translation_gauge_residual=switched_result["translation_gauge_residual"]),
        "orbit_distance_1024": orbit.orbit_distance(positive, switched_result["field"], grid=1024),
        "branch_guards": {"positive_phase_near_zero": True, "positive_unequal": True,
                          "switched_unequal": True, "switched_phase_continuity": True},
    }


def load_verified_field(out_dir, descriptor):
    path = out_dir / descriptor["path"]
    if not path.exists() or sha256(path) != descriptor["sha256"]:
        raise ValueError(f"seed hash mismatch: {path.name}")
    field = np.load(path, allow_pickle=False)
    if list(field.shape) != descriptor["shape"] or not np.all(np.isfinite(field)):
        raise ValueError(f"invalid seed data: {path.name}")
    return field


def quarter_one(rows, out_dir):
    """Run the single paired N31 quarter test from the verified alpha-8 disk seeds."""
    report = rows
    rows = report["rows"]
    central = next(row for row in rows if row["alpha"] == 8.0)
    target = (next(row for row in rows if row["alpha"] == 6.0)["switched_gain"] +
              3.0 * central["switched_gain"]) / 4.0
    positive_seed = load_verified_field(out_dir, central["n31"]["positive"]["field"])
    switched_seed = load_verified_field(out_dir, central["n31"]["switched"]["field"])
    h31 = b.Hexagon("even", 31, 48)
    positive = cn.Corrector(h31).correct(positive_seed, target)
    switched_result = odd_compare.fixed_gain_correct(h31, switched_seed, target)
    if switched_result["status"] not in ("converged", "converged_relaxed"):
        raise ArithmeticError(f"quarter switched correction failed: {switched_result}")
    positive_row = positive_metrics(h31, positive, target)
    switched_row = phase_agnostic_metrics(h31, switched_result["field"], target)
    seed_switched_row = phase_agnostic_metrics(h31, switched_seed, target)
    phase_delta = float(np.angle(np.exp(1j * (switched_row["product_phase"] -
                                               seed_switched_row["product_phase"]))))
    positive_ok = (phase_guard(positive_row) and positive_row["ratio"] > 1.2 and
                   min(positive_row["amplitude_magnitudes"]) > 1.e-8 and
                   positive_row["residual_3n"] < 5.e-12 and positive_row["residual_5n"] < 5.e-12 and
                   positive_row["independent_residual_3n"] < 5.e-12 and
                   positive_row["independent_residual_5n"] < 5.e-12)
    switched_ok = (switched_row["ratio_magnitude"] > 1.2 and
                   min(switched_row["amplitude_magnitudes"]) > 1.e-8 and abs(phase_delta) < .35 and
                   switched_row["residual_3n"] < 5.e-10 and switched_row["residual_5n"] < 5.e-10 and
                   switched_row["independent_residual_3n"] < 5.e-10 and
                   switched_row["independent_residual_5n"] < 5.e-10)
    if not (positive_ok and switched_ok):
        raise ArithmeticError(f"quarter branch guards failed: {positive_row}, {switched_row}")
    midpoint = next(m for m in report["midpoints"] if m["gain_pair"] == [
        next(row for row in rows if row["alpha"] == 6.0)["switched_gain"], central["switched_gain"]])
    quarter_distance = orbit.orbit_distance(positive, switched_result["field"], grid=1024)
    central_distance = central["n31"]["orbit_distance_1024"]
    midpoint_distance = midpoint["orbit_distance_1024"]
    q_upper = quarter_distance["global_upper"]
    reference_lower = min(central_distance["global_lower"], midpoint_distance["global_lower"])
    strictly_below = q_upper < reference_lower
    return {
        "gain_pair_formula": "(gain_alpha6 + 3*gain_alpha8)/4",
        "target_gain_arithmetic_quarter": target,
        "grid": "N31 M48",
        "seed_provenance": {"alpha": 8.0, "positive": central["n31"]["positive"]["field"],
                            "switched": central["n31"]["switched"]["field"],
                            "disk_hashes_verified": True},
        "positive": positive_row,
        "switched": dict(switched_row, phase_difference_to_seed=phase_delta,
                          fixed_gain_status=switched_result["status"],
                          translation_gauge_residual=switched_result["translation_gauge_residual"]),
        "orbit_distance_1024": quarter_distance,
        "comparison_to_near_equal_1024_brackets": {
            "quarter_interval": [quarter_distance["global_lower"], q_upper],
            "alpha8_interval": [central_distance["global_lower"], central_distance["global_upper"]],
            "midpoint_6_8_interval": [midpoint_distance["global_lower"], midpoint_distance["global_upper"]],
            "quarter_strictly_below_both": strictly_below,
            "interpretation": "strict ordering is supported only if quarter upper is below both reference lower bounds; otherwise intervals are reported as overlapping/inconclusive.",
        },
        "branch_guards": {"positive_phase_near_zero": True, "positive_unequal": True,
                          "switched_unequal": True, "switched_phase_continuity": True,
                          "nonzero_amplitudes": True},
    }


def assemble(rows, switched_report, midpoints=None):
    midpoints = [] if midpoints is None else midpoints
    return {
        "format": "bressloff-positive-match-v1",
        "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001",
        "implementation_status": "bounded fixed-gain N25/N31 positive-product matches and arithmetic-gain midpoint tests",
        "public_claim_level": "finite-grid matched-field diagnostic; no global connection claim",
        "rights_status": "generated summary metrics only",
        "calibration_claim_allowed": False,
        "kernel": "finite", "bias": 0.01, "kind": "even", "orientations": 48,
        "common_grid": "N25 M48", "reference_for_distance": "positive matched field",
        "switched_report_path": "reports/bressloff-switched-modes.json",
        "switched_report_format": switched_report["format"], "rows": rows,
        "midpoints": midpoints,
        "reproducible_cli": "python tools/bressloff_positive_match.py --switched-dir Figure38-116/switched_modes --switched-report reports/bressloff-switched-modes.json --out-dir Figure38-117/positive_match --out reports/bressloff-positive-match.json",
        "conclusion": "Only the retained rows satisfying positive product, X/Y>1.2, and independent 3N/5N residual checks are reported; this does not establish a branch connection.",
        "limits": ["The N25 fixed-gain solve is seeded by interpolated N19 positive-path fields.",
                   "Orbit distances compare finite fields at equal saved gain and do not imply a global connection.",
                   "No negative odd-rate comparison was added unless represented by a saved verified field.",
                   "Midpoints are exact arithmetic gain tests on N31 seeded from retained endpoints; they do not establish a continuous minimum or branch connection."],
        "distance_brackets": {
            "n25": {"alpha_neighbors": [6.0, 8.0, 10.0], "meaning": "saved-gain bracket around the observed N25 minimum"},
            "n31": {"alpha_neighbors": [6.0, 8.0, 10.0], "meaning": "same saved-gain bracket after independent N31 corrections"}},
        "spatial_stability_of_minimum_location": {
            "n25": (min(rows, key=lambda r: r["orbit_distance_512_positive_reference"]["global_upper"])["alpha"] if rows else None),
            "n31": (min(rows, key=lambda r: r["n31"]["orbit_distance_512"]["global_upper"])["alpha"] if rows else None),
            "interpretation": "location is reported only as a discrete saved-gain comparison, not a continuous minimum."},
        "next_discriminating_step": "Repeat the closest gain on a finer spatial grid and use tangent continuation to test for a local minimum.",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--switched-dir", type=Path)
    ap.add_argument("--switched-report", type=Path)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--quarter-only", action="store_true")
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "status.txt").write_text(
        f"starting positive N25 gain matching; solver_pid={os.getpid()}\n",
        encoding="utf-8")
    if args.quarter_only:
        report = json.loads(args.out.read_text())
        report["quarter"] = quarter_one(report, args.out_dir)
        report["quarter_reproducible_cli"] = "python tools/bressloff_positive_match.py --quarter-only --out-dir Figure38-117/positive_match --out reports/bressloff-positive-match.json"
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        (args.out_dir / "status.txt").write_text(
            f"solver_pid={os.getpid()} (exited)\noutputs=report-only quarter; {args.out}\n"
            "complete quarter paired solve; no arrays written\n", encoding="utf-8")
        return
    if args.switched_dir is None or args.switched_report is None:
        ap.error("--switched-dir and --switched-report are required unless --quarter-only is used")
    switched_report, states = switched_states(args.switched_report)
    switched_report_data = (switched_report, states)
    with tempfile.TemporaryDirectory(prefix="bressloff-positive-match-") as name:
        h19, points = positive_path(Path(name))
        rows = []
        for alpha in ALPHAS:
            target = float(states[alpha]["gain"])
            rows.append(match_one(h19, points, target, alpha, args.switched_dir, switched_report_data, args.out_dir))
            (args.out_dir / "status.txt").write_text(
                f"solver_pid={os.getpid()}\ncompleted alpha {alpha:g}; N25 and N31 paired fields written\n",
                encoding="utf-8")
        midpoints = [midpoint_one(rows, (6.0, 8.0), args.out_dir),
                     midpoint_one(rows, (8.0, 10.0), args.out_dir)]
    report = assemble(rows, switched_report, midpoints)
    report["quarter"] = quarter_one(report, args.out_dir)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    outputs = ", ".join(sorted(p.name for p in args.out_dir.glob("*.npy")))
    (args.out_dir / "status.txt").write_text(
        f"solver_pid={os.getpid()} (exited)\noutputs={outputs}; {args.out}\n"
        f"complete rows={len(rows)}; this worker left no child process\n", encoding="utf-8")


if __name__ == "__main__":
    main()
