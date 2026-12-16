"""Refine the fixed N=279 Bressloff field from M96 to M120.

This is a bounded stationary-map correction only.  It imports the validated
geometry and response helpers, keeps the full map streamed over orientations,
and writes checkpoints only below the caller-selected work directory.
"""
import argparse
import gc
import json
import os
import time
from pathlib import Path

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np
from scipy.signal import resample
from bressloff_angular_correct import scaled_type2_candidate

from bressloff_angular_defect import axial_interpolate
from bressloff_angular_120 import (
    check_pause, diagnostics as angular_diagnostics, inversion_error, local_delta,
    metrics, rhs, save_checkpoint, sha256,
)
from bressloff_angular_rate import Q, MU, BIAS
from bressloff_continuum import schedule

N, M, SPATIAL_FACTOR, HISTORY_MEMORY, MAX_ITERATIONS = 279, 120, 3, 6, 65
MAX_SECONDS = 75 * 60
EXPECTED_INPUT_SHA256 = "67497e91750395a8a914a72879aed2fd7eb057da5d6413bdcdbbbf14636a00dd"
EXPECTED_COMPARISON_SHA256 = "f06a1b794f5d4e476cc8e4a9b6c0927eff4bc40054a9ca1d5f6c7ebb6f2066e7"


def spatially_interpolate(field, n):
    return resample(resample(field, n, axis=0), n, axis=1).real.astype(np.float64, copy=False)


def diagnostics(original, initial, field, five, comparison):
    result = angular_diagnostics(original, initial, field, five)
    reference = spatially_interpolate(comparison, N)
    comparison_drift = metrics(field - reference)
    comparison_drift["relative_l2_finer_denominator"] = comparison_drift["rms"] / float(np.sqrt(np.mean(field**2)))
    comparison_drift["denominator"] = "N279 M120 field RMS"
    result["spatially_interpolated_m120_n243"] = comparison_drift
    return result


def solve(input_path, work, output, report, comparison_path, tolerance=1e-12,
          max_iterations=MAX_ITERATIONS, max_seconds=MAX_SECONDS,
          spatial_factor=SPATIAL_FACTOR, pause_marker=None):
    check_pause(pause_marker)
    input_path, work, output, report, comparison_path = map(Path, (input_path, work, output, report, comparison_path))
    if sha256(input_path) != EXPECTED_INPUT_SHA256:
        raise ValueError("input SHA-256 does not match the angular-polish field")
    if sha256(comparison_path) != EXPECTED_COMPARISON_SHA256:
        raise ValueError("comparison SHA-256 does not match the verified N243 M120 field")
    original = np.load(input_path, allow_pickle=False)
    comparison = np.load(comparison_path, allow_pickle=False)
    if original.shape != (N, N, 96) or original.dtype != np.float64 or not np.isfinite(original).all():
        raise ValueError("expected finite float64 N279 M96 input")
    if comparison.shape != (243, 243, M) or comparison.dtype != np.float64 or not np.isfinite(comparison).all():
        raise ValueError("expected finite float64 N243 M120 comparison")
    n, q, mu, bias, order = N, Q, MU, BIAS, schedule(Q, N)["nodes"]
    initial = axial_interpolate(original, 120)
    if not np.isfinite(initial).all() or initial.shape != (n, n, 120):
        raise ValueError("invalid M120 interpolation")
    work.mkdir(parents=True, exist_ok=True)
    status_path = work / "status.txt"
    started = time.monotonic()
    rows, accepted = [], 0
    field = initial.copy()
    residual, slope = rhs(field, n, q, mu, bias, order, 120, spatial_factor)
    current = metrics(residual)
    initial_drift = metrics(residual)
    status_path.write_text("started; solver PID={}; initial residual max={:.17g}\n".format(os.getpid(), current["max"]), encoding="utf-8")
    history_field, history_delta = [], []
    status = "iteration_limit"
    for iteration in range(1, max_iterations + 1):
        check_pause(pause_marker)
        if time.monotonic() - started > max_seconds:
            status = "time_limit"
            break
        delta = 0.5 * local_delta(residual, slope, mu)
        history_field.append(field)
        history_delta.append(delta)
        del history_field[:-7], history_delta[:-7]
        proposal, _, _ = scaled_type2_candidate(field, delta, history_field, history_delta, memory=6)
        accepted_here = False
        chosen = None
        for damping in (1.0, 0.5, 0.25, 0.125):
            candidate = proposal if damping == 1.0 else field + damping * delta
            candidate = .5*(candidate+np.roll(candidate[::-1,::-1],(1,1),axis=(0,1)))
            if not np.isfinite(candidate).all():
                continue
            candidate_residual, candidate_slope = rhs(candidate, n, q, mu, bias, order, 120, spatial_factor)
            candidate_metrics = metrics(candidate_residual)
            if candidate_metrics["finite"] and candidate_metrics["rms"] < current["rms"]:
                chosen = (candidate, candidate_residual, candidate_slope, candidate_metrics, damping)
                accepted_here = True
                break
        if not accepted_here:
            status = "safeguard_stalled"
            break
        field, residual, slope, current, damping = chosen
        accepted += 1
        rows.append({"iteration": iteration, "accepted": True, "damping": damping, **current,
                     "drift_from_initial_max": float(np.max(np.abs(field - initial)))})
        save_checkpoint(work, field, residual, rows, accepted)
        status_path.write_text("running; solver PID={}; accepted={}; residual max={:.17g}; elapsed_seconds={:.3f}\n".format(os.getpid(), accepted, current["max"], time.monotonic() - started), encoding="utf-8")
        if current["max"] <= tolerance:
            status = "converged_to_tolerance"
            break
        del delta
        gc.collect()
    fresh, _ = rhs(field, n, q, mu, bias, order, 120, spatial_factor)
    fresh_metrics = metrics(fresh)
    if fresh_metrics["finite"] and fresh_metrics["max"] <= tolerance:
        status = "converged_to_tolerance"
    elif status == "converged_to_tolerance":
        status = "failed_recheck"
    result = {"format": "bressloff-angular-279-v1", "model_family": "bressloff_orientation_hypercolumn",
              "source_key": "bressloff-2001", "implementation_status": "fixed N279 angular refinement",
              "public_claim_level": "conditional numerical diagnostic", "rights_status": "generated summary metrics only",
              "calibration_claim_allowed": False, "stability_claim_allowed": False, "status": status,
              "n": n, "m": M, "source_m": 96, "p": spatial_factor * n, "q": q, "mu": mu, "bias": bias,
              "aperture_nodes": order, "input": {"file": input_path.name, "sha256": sha256(input_path), "shape": list(original.shape)},
              "initial_drift": initial_drift, "accepted_steps": accepted,
              "rows": rows, "fresh_map_validation": fresh_metrics,
              "output_sha256": None, "output_written": False, "history_memory": HISTORY_MEMORY, "iteration_budget": max_iterations,
              "unresolved_limits": ["This finite fixed-Q stationary diagnostic leaves continuum stability open."],
              "next_discriminating_step": "Compare the paired M120 rates at N243 and N279.",
              "comparison": {"file": comparison_path.name, "sha256": sha256(comparison_path), "shape": list(comparison.shape)},
              "reproducible_cli": "python tools/bressloff_angular_279.py --input Figure38-115/m96-279.npy --comparison Figure38-118/angular_120/m120-243.npy --work Figure38-119/angular_279 --out Figure38-119/angular_279/m120-279.npy --report Figure38-119/angular_279/result.json"}
    if status == "converged_to_tolerance":
        history_field.clear()
        history_delta.clear()
        fine, _ = rhs(field, n, q, mu, bias, order, 120, 5)
        result.update(diagnostics(original, initial, field, metrics(fine), comparison))
        output.parent.mkdir(parents=True, exist_ok=True)
        np.save(output, field, allow_pickle=False)
        result["output_sha256"] = sha256(output)
        result["output_written"] = True
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    status_path.write_text("finished; solver PID={}; status={}; accepted={}; residual max={:.17g}; elapsed_seconds={:.3f}; output={}\n".format(os.getpid(), status, accepted, fresh_metrics["max"], time.monotonic() - started, result["output_written"]), encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--pause-marker", type=Path, default=None)
    parser.add_argument("--max-seconds", type=float, default=MAX_SECONDS)
    args = parser.parse_args()
    print(json.dumps(solve(args.input, args.work, args.out, args.report, args.comparison, max_seconds=args.max_seconds,
                           pause_marker=args.pause_marker), indent=2))


if __name__ == "__main__":
    main()
