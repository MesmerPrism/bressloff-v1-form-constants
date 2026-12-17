"""Prepare/replay the Figure 38 unaligned midpoint Newton extension diagnostic."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np

GAIN = 0.01032
N, M = 45, 72
MAX_NEWTON = 24
OLD_ITERATIONS = 12
HISTORICAL_TOLERANCE = 1.0e-12


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def pause(paths):
    found = [str(Path(p)) for p in paths if p is not None and Path(p).exists()]
    if found:
        raise RuntimeError("pause marker present: " + ", ".join(found))


def safe_relative_path(root, relative, label):
    candidate = Path(relative)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise ValueError(f"{label} must be a relative path below its root")
    resolved_root = Path(root).resolve()
    resolved = (resolved_root / candidate).resolve()
    if resolved != resolved_root and resolved_root not in resolved.parents:
        raise ValueError(f"{label} escapes its root")
    return resolved


def historical_terminal(report, gain, n, m):
    grid = report.get("grid", {})
    if int(grid.get("spatial", -1)) != n or int(grid.get("orientations", -1)) != m:
        raise ValueError("historical report grid does not match midpoint grid")
    branch = report.get("branch_switch", {})
    if abs(float(branch.get("gain")) - gain) > 1.0e-15:
        raise ValueError("historical report gain does not match midpoint gain")
    checks = branch.get("checks", {})
    names = ("residual_3n", "residual_5n", "residual_7n", "independent_residual_3n",
             "independent_residual_5n", "independent_residual_7n")
    values = [float(checks[name]) for name in names]
    gauge = float(branch["translation_gauge_residual"])
    residuals = dict(zip(names, values))
    return {"iterations": int(branch["iterations"]), "residuals": residuals, "gauge": gauge,
            "terminal_max": max(residuals["residual_3n"], gauge),
            "all_checks_max": max(values + [gauge])}


def tight_acceptance(result):
    required = ("residual_3n", "residual_5n", "residual_7n",
                "independent_residual_3n", "independent_residual_5n",
                "independent_residual_7n", "translation_gauge_residual")
    return bool(all(float(result[name]) < 1.0e-13 for name in required))


def historical_assertion(after_12, historical_max, tolerance):
    if after_12 is None:
        return {"applicable": False, "passed": False, "mismatch": None}
    difference = abs(float(after_12) - float(historical_max))
    if difference > tolerance:
        return {"applicable": True, "passed": False,
                "mismatch": {"new_after_12": float(after_12),
                             "historical_terminal_max": float(historical_max),
                             "absolute_difference": difference}}
    return {"applicable": True, "passed": True, "mismatch": None}


def field_descriptor(path):
    return {"basename": Path(path).name, "sha256": sha256(path)}


def checked_field(path, descriptor):
    if tuple(descriptor.get("shape", ())) != (N, N, M):
        raise ValueError(f"descriptor shape must be {(N, N, M)}: {path}")
    actual = sha256(path)
    if actual != descriptor["sha256"]:
        raise ValueError(f"seed hash mismatch: {path}")
    field = np.load(path, allow_pickle=False)
    expected_shape = (N, N, M)
    if field.shape != expected_shape or field.dtype != np.float64 or not np.isfinite(field).all():
        raise ValueError(f"invalid generated seed: {path}")
    return field


def residual_metrics(h, field, gain, padded):
    result = {}
    for factor in (3, 5, 7):
        operator = padded(h, factor * h.n, gain)
        result[f"residual_{factor}n"] = float(np.max(np.abs(operator.rhs(field))))
        result[f"independent_residual_{factor}n"] = float(
            np.max(np.abs(odd_compare_independent_rhs(operator, field))))
    result["rms"] = float(np.sqrt(np.mean(field * field)))
    return result


def odd_compare_independent_rhs(operator, field):
    # Bound at call time so the helper remains easy to test without importing
    # the scientific solver stack.
    from bressloff_oversample import independent_rhs
    return independent_rhs(operator, field)


def triad_metrics(h, field, odd_compare):
    amps = odd_compare.amplitudes(h, field)
    return {
        "amplitudes_complex": [[float(v.real), float(v.imag)] for v in amps],
        "amplitude_magnitudes": [float(abs(v)) for v in amps],
        "invariant_phase": float(np.angle(np.prod(amps))),
    }


def run(args):
    pause(args.pause)
    repo = Path(args.repo_root).resolve()
    sys.path.insert(0, str(repo / "tools"))
    import bressloff_branch_angular as angular
    import bressloff_odd_compare as odd_compare
    import bressloff_orbit_bounds as orbit_bounds
    from bressloff_oversample import Padded

    report_path = Path(args.validated_report).resolve()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    historical_path = Path(args.historical_report).resolve()
    historical = historical_terminal(json.loads(historical_path.read_text(encoding="utf-8")), GAIN, N, M)
    if historical["iterations"] != OLD_ITERATIONS:
        raise ValueError(f"historical iteration count must be {OLD_ITERATIONS}")
    row = next(item for item in report["rows"] if float(item["gain"]) == GAIN and
               int(item["n"]) == N and int(item["m"]) == M)
    fields = {}
    descriptors = {}
    for side in ("positive", "switched"):
        descriptor = row["fields"][side]
        path = safe_relative_path(args.input_dir, descriptor["path"], f"{side} seed")
        fields[side] = checked_field(path, descriptor)
        descriptors[side] = {"path": descriptor["path"], "sha256": sha256(path),
                             "shape": list(fields[side].shape)}
    pause(args.pause)

    # This is deliberately the raw, unaligned midpoint.  No D6 action or
    # translation is applied before the one fixed_gain_correct call.
    initial = (fields["positive"] + fields["switched"]) * 0.5
    h = angular.angular_hexagon(N, M)
    initial_checks = {"triad": triad_metrics(h, initial, odd_compare),
                      **residual_metrics(h, initial, GAIN, Padded),
                      "translation_gauge_residual": 0.0}
    solver_error = None
    try:
        result = odd_compare.fixed_gain_correct(h, initial, GAIN, max_newton=MAX_NEWTON)
    except Exception as exc:  # retain a diagnostic report if the solver itself aborts
        solver_error = f"{type(exc).__name__}: {exc}"
        result = {"status": "solver_exception", "iterations": 0,
                  "residual_history": [], "gmres_codes": [],
                  "failure_reason": solver_error, "field": None,
                  "translation_gauge_residual": None}
    pause(args.pause)
    final = {key: value for key, value in result.items() if key != "field"}
    if result["field"] is not None:
        final["triad"] = triad_metrics(h, result["field"], odd_compare)
        final.update(residual_metrics(h, result["field"], GAIN, Padded))
        final["translation_gauge_residual"] = float(result["translation_gauge_residual"])
    final["acceptance"] = bool(result["status"] in ("converged", "converged_relaxed"))
    final["tight_acceptance"] = bool(final["acceptance"] and result["field"] is not None and
                                     tight_acceptance(final))
    final["failure"] = None if final["acceptance"] else (result.get("failure_reason") or result["status"])

    record = {
        "format": "bressloff-midpoint-extension-v1",
        "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001",
        "implementation_status": "fresh unaligned midpoint extension diagnostic",
        "public_claim_level": "finite-grid solver diagnostic; no branch-connection inference",
        "rights_status": "generated summary metrics only",
        "calibration_claim_allowed": False,
        "stability_claim_allowed": False,
        "gain": GAIN, "grid": {"spatial": N, "orientations": M},
        "max_newton": MAX_NEWTON,
        "seed_construction": "raw arithmetic midpoint of verified positive and switched fields; no D6 or translation alignment",
        "translation_gauges": "odd_compare.fixed_gain_correct two-column QR gauge, unchanged",
        "validated_seed_report": "reports/bressloff-branch-angular.json",
        "input_seed_descriptors": descriptors,
        "initial": initial_checks,
        "result": final,
        "first_12_step_comparison": {
            "starting_merits_first_12": final["residual_history"][:OLD_ITERATIONS],
            "merit_after_12_updates": (final["residual_history"][OLD_ITERATIONS]
                                        if len(final["residual_history"]) > OLD_ITERATIONS else None),
            "gmres_codes_first_12": final["gmres_codes"][:OLD_ITERATIONS],
            "new_history_metric": "max(3N residual infinity norm, translation-gauge infinity norm)",
            "historical_iterations": OLD_ITERATIONS,
            "historical_terminal": historical,
            "historical_history_available": False,
            "comparison_note": "The old report retains a terminal summary only; the new first twelve starting merits and GMRES codes are retained.",
        },
        "converged_comparison": None,
        "limits": ["No raw arrays are written to JSON unless an explicit field output is requested.", "A converged Newton solve does not establish a continuous branch or branch membership.", "Field persistence is opt-in through --field-out and never overwrites an existing file."],
        "reproducible_cli": "python tools/bressloff_midpoint_extension.py --repo-root <repo> --input-dir <branch_angular> --validated-report reports/bressloff-branch-angular.json --historical-report reports/bressloff-branch-zero.json --out reports/bressloff-midpoint-extension.json --pause <pause-123> <pause-124> <pause-125>",
    }
    after_12 = record["first_12_step_comparison"]["merit_after_12_updates"]
    comparison = record["first_12_step_comparison"]
    comparison["historical_terminal_max"] = historical["terminal_max"]
    comparison["assertion_tolerance"] = HISTORICAL_TOLERANCE
    comparison.update(historical_assertion(after_12, historical["terminal_max"], HISTORICAL_TOLERANCE))
    comparison["twelve_successful_gmres_codes"] = bool(
        len(comparison["gmres_codes_first_12"]) == OLD_ITERATIONS and
        all(int(code) == 0 for code in comparison["gmres_codes_first_12"]))
    comparison["comparison_passed"] = bool(comparison["passed"] and
                                           comparison["twelve_successful_gmres_codes"])
    if final["acceptance"]:
        record["converged_comparison"] = {
            "positive": orbit_bounds.distances(fields["positive"], result["field"], grid=128, depth=13),
            "switched": orbit_bounds.distances(fields["switched"], result["field"], grid=128, depth=13),
            "triad_and_phase": final["triad"],
            "orbit_scope": "full D6 plus translation intervals from orbit_bounds.distances",
        }
    if args.field_out is not None and not final["acceptance"]:
        record["field_output"] = {"written": False, "reason": "solver_not_accepted"}
    elif args.field_out is not None:
        output = Path(args.field_out)
        if output.suffix.lower() != ".npy":
            raise ValueError("--field-out must name an explicit .npy file")
        if output.exists():
            raise FileExistsError(f"refusing to overwrite field output: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("xb") as stream:
            np.save(stream, result["field"], allow_pickle=False)
        record["field_output"] = {"written": True, **field_descriptor(output)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--validated-report", type=Path, required=True)
    parser.add_argument("--historical-report", type=Path, default=Path("reports/bressloff-branch-zero.json"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--field-out", type=Path)
    parser.add_argument("--pause", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
