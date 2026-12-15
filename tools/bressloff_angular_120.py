"""Refine the fixed N=243 Bressloff field from M96 to M120.

This is a bounded stationary-map correction only.  It imports the validated
geometry and response helpers, keeps the full map streamed over orientations,
and writes checkpoints only below the caller-selected work directory.
"""
import argparse
import gc
from functools import lru_cache
import hashlib
import json
import os
import time
from pathlib import Path

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np
from scipy.fft import ifft2
from bressloff_angular_correct import scaled_type2_candidate

from bressloff_angular_defect import axial_interpolate, physical_local, retained_fft, signed_symbol, spatial_lift, wider_symbol
from bressloff_exchange import response

EXPECTED_INPUT_SHA256 = "db3c70b01e8d393399619cb401d32633c3b8e1c051c51702ea368990a3476ab0"


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def metrics(residual):
    return {"rms": float(np.sqrt(np.mean(residual * residual))),
            "max": float(np.max(np.abs(residual))),
            "finite": bool(np.isfinite(residual).all())}


def check_pause(marker=None):
    if marker is not None and Path(marker).exists():
        raise RuntimeError("pause marker present")


def _validate_m(m):
    if m != 120 or m % 3 or m % 2 or m < 48:
        raise ValueError("M must be the even, three-divisible target M120")


@lru_cache(maxsize=1)
def zero_symbol(n, m, q, order):
    return signed_symbol(wider_symbol(n, m, q, order), n)


def rhs(field, n, q, mu, bias, order, m=120, spatial_factor=3):
    _validate_m(m)
    if field.shape != (n, n, m) or field.dtype != np.float64 or not np.isfinite(field).all():
        raise ValueError("field must be finite float64 with shape (N,N,M)")
    diagonal = zero_symbol(n, m, q, order)
    local = physical_local(m)
    p = spatial_factor * n
    band = np.empty((n, n, m), dtype=complex)
    slope = np.empty((n, n, m), dtype=float)
    for k in range(m):
        lifted = spatial_lift(field[..., k], p)
        value, derivative = response(lifted, bias)
        band[..., k] = retained_fft(value, n)
        slope[..., k] = ifft2(retained_fft(derivative, n), axes=(0, 1), norm="forward").real
        del lifted, value, derivative
    filtered = band * diagonal + band @ local
    residual = mu * ifft2(filtered, axes=(0, 1), norm="forward").real - field
    del band, filtered, diagonal, local
    return residual, slope


def local_delta(residual, slope, mu, chunk=128):
    n, _, m = residual.shape
    flat_r, flat_s = residual.reshape(-1, m), slope.reshape(-1, m)
    result = np.empty_like(flat_r)
    identity = np.eye(m)
    local = physical_local(m)
    for start in range(0, flat_r.shape[0], chunk):
        stop = min(start + chunk, flat_r.shape[0])
        matrices = identity[None] - mu * local[None] * flat_s[start:stop, None, :]
        result[start:stop] = np.linalg.solve(matrices, flat_r[start:stop, :, None])[..., 0]
    return result.reshape(n, n, m)


def inversion_error(field):
    return float(np.max(np.abs(field - np.roll(field[::-1, ::-1], (1, 1), axis=(0, 1)))) / 2)


def axial_checks(original, refined):
    source_coeff = np.fft.fft(original, axis=-1) / original.shape[-1]
    target_coeff = np.fft.fft(refined, axis=-1) / refined.shape[-1]
    retained = np.zeros_like(source_coeff)
    half = original.shape[-1] // 2
    retained[..., :half] = target_coeff[..., :half]
    retained[..., -half + 1:] = target_coeff[..., -half + 1:]
    retained[..., half] = target_coeff[..., half] + target_coeff[..., refined.shape[-1] - half]
    coefficient_error = float(np.max(np.abs(retained - source_coeff)))
    split = max(float(np.max(np.abs(target_coeff[..., sign*half] - .5*source_coeff[..., half])))
                for sign in (-1, 1))
    return {"retained_fourier_coefficient_max": coefficient_error,
            "nyquist_half_max_error": split, "inversion_even_proxy_max": inversion_error(refined),
            "finite": bool(np.isfinite(refined).all())}


def diagnostics(original, initial, field, five):
    drift = metrics(initial - field)
    drift["relative_l2_to_m120"] = drift["rms"] / float(np.sqrt(np.mean(field**2)))
    drift["denominator"] = "M120 field RMS"
    if not five["finite"] or not drift["finite"] or inversion_error(field) > 1e-12:
        raise ArithmeticError("invalid refined field")
    return dict(angular_checks=axial_checks(original, initial),
                solution_inversion_even_proxy_max=inversion_error(field),
                drift_against_m96_finer_denominator=drift,
                five_n_check=dict(spatial_factor=5, fresh_map_validation=five))


def save_checkpoint(work, field, residual, rows, accepted):
    work.mkdir(parents=True, exist_ok=True)
    checkpoint = work / "checkpoint.npz"
    temporary = work / ".checkpoint.tmp.npz"
    np.savez(temporary, field=field, residual=residual, accepted=np.array(accepted), rows=np.array(json.dumps(rows)))
    os.replace(temporary, checkpoint)


def solve(input_path, work, output, report, tolerance=1e-12, max_iterations=100,
          max_seconds=4800, spatial_factor=3, pause_marker=None):
    check_pause(pause_marker)
    input_path, work, output, report = map(Path, (input_path, work, output, report))
    if sha256(input_path) != EXPECTED_INPUT_SHA256:
        raise ValueError("input SHA-256 does not match the angular-polish field")
    original = np.load(input_path, allow_pickle=False)
    if original.shape != (243, 243, 96) or original.dtype != np.float64 or not np.isfinite(original).all():
        raise ValueError("expected finite float64 N243 M96 input")
    n, q, mu, bias, order = 243, 1.0036017573926368, 0.9953930048807454, 0.01, 2273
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
    result = {"format": "bressloff-angular-120-v1", "model_family": "bressloff_orientation_hypercolumn",
              "source_key": "bressloff-2001", "implementation_status": "fixed N243 angular refinement",
              "public_claim_level": "conditional numerical diagnostic", "rights_status": "generated summary metrics only",
              "calibration_claim_allowed": False, "stability_claim_allowed": False, "status": status,
              "n": n, "m": 120, "source_m": 96, "p": spatial_factor * n, "q": q, "mu": mu, "bias": bias,
              "aperture_nodes": order, "input": {"file": input_path.name, "sha256": sha256(input_path), "shape": list(original.shape)},
              "initial_drift": initial_drift, "accepted_steps": accepted,
              "rows": rows, "fresh_map_validation": fresh_metrics,
              "output_sha256": None, "output_written": False, "history_memory": 6, "iteration_budget": max_iterations,
              "unresolved_limits": ["This finite fixed-Q stationary diagnostic leaves continuum stability open."],
              "next_discriminating_step": "Compare this M120 field with an independently reproduced M96-to-M120 correction at N279.",
              "reproducible_cli": "python tools/bressloff_angular_120.py --input Figure38-115/m96-243.npy --work Figure38-118/angular_120 --out Figure38-118/angular_120/m120-243.npy --report Figure38-118/angular_120/result.json"}
    if status == "converged_to_tolerance":
        history_field.clear()
        history_delta.clear()
        fine, _ = rhs(field, n, q, mu, bias, order, 120, 5)
        result.update(diagnostics(original, initial, field, metrics(fine)))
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
    parser.add_argument("--pause-marker", type=Path, default=None)
    parser.add_argument("--max-seconds", type=float, default=4800)
    args = parser.parse_args()
    print(json.dumps(solve(args.input, args.work, args.out, args.report, max_seconds=args.max_seconds,
                           pause_marker=args.pause_marker), indent=2))


if __name__ == "__main__":
    main()
