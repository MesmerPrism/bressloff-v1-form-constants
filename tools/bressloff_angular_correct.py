"""Bounded fixed-point correction of the archived N=279, 48-angle field at m=96."""
import argparse
import gc
import json
import os
import tempfile
from pathlib import Path

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np
from scipy.fft import fft2, ifft2

from bressloff_angular_defect import (
    ARCHIVE_SHA256,
    SOURCE_SHA256,
    axial_interpolate,
    load_fields,
    physical_local,
    retained_fft,
    signed_symbol,
    spatial_lift,
    wider_symbol,
)
from bressloff_exchange import response


def angular_rms(rhs):
    """Parseval RMS split into the inherited 48-mode band and its tail."""
    m = rhs.shape[-1]
    coeff = np.fft.fft(rhs, axis=-1) / m
    freq = np.abs(np.rint(np.fft.fftfreq(m) * m))
    low = freq <= 24
    high = ~low
    low_rms = float(np.sqrt(np.mean(np.sum(np.abs(coeff[..., low]) ** 2, axis=-1))))
    high_rms = float(np.sqrt(np.mean(np.sum(np.abs(coeff[..., high]) ** 2, axis=-1))))
    return dict(rms=float(np.sqrt(np.mean(rhs * rhs))),
                max=float(np.max(np.abs(rhs))), low_rms=low_rms, high_rms=high_rms,
                parseval_error=float(abs(np.mean(rhs * rhs) - low_rms**2 - high_rms**2)))


def correction_operator(n, q, mu, bias, order):
    m = 96
    diagonal = signed_symbol(wider_symbol(n, m, q, order), n)
    local = physical_local(m)
    return diagonal, local


def rhs(v, n, p, q, mu, bias, diagonal, local, return_slope=False):
    """One streamed full fixed-point map evaluation."""
    response_band = np.empty((n, n, 96), dtype=complex)
    slope_native = np.empty((n, n, 96), dtype=float) if return_slope else None
    for k in range(96):
        lifted = spatial_lift(v[..., k], p)
        value, slope = response(lifted, bias)
        response_band[..., k] = retained_fft(value, n)
        if return_slope:
            slope_native[..., k] = ifft2(
                retained_fft(slope, n), axes=(0, 1), norm="forward").real
        del lifted
    filtered = response_band * diagonal + response_band @ local
    result = mu * ifft2(filtered, axes=(0, 1), norm="forward").real - v
    del response_band, filtered
    if return_slope:
        return result, slope_native
    return result


def relative_l2(a, b):
    numerator = float(np.sqrt(np.mean((a - b) ** 2)))
    denominator = float(np.sqrt(np.mean(b ** 2)))
    return 0.0 if denominator == 0.0 and numerator == 0.0 else numerator / denominator


def mismatch(a, b):
    delta = a - b
    rms = float(np.sqrt(np.mean(delta ** 2)))
    return dict(rms=rms, max=float(np.max(np.abs(delta))), relative_l2=relative_l2(a, b))


def independent_projection_check(v, original):
    """Check the exact axial projection and realness without another operator pass."""
    projected = v[..., ::2]
    return dict(coarse_max=float(np.max(np.abs(projected - original))),
                coarse_relative_l2=relative_l2(projected, original),
                real_imag_max=float(np.max(np.abs(v.imag))) if np.iscomplexobj(v) else 0.0,
                finite=bool(np.isfinite(v).all()))


def anderson_candidate(v, residual, states, residuals, memory=4):
    """Type-II Anderson candidate using small Gram matrices, not a stack."""
    count = min(memory, len(residuals) - 1)
    if count == 0:
        return v + residual, 0
    delta_f = [residuals[-j] - residuals[-j - 1] for j in range(1, count + 1)]
    delta_v = [states[-j] - states[-j - 1] for j in range(1, count + 1)]
    gram = np.empty((count, count), dtype=float)
    rhs_small = np.empty(count, dtype=float)
    for i in range(count):
        rhs_small[i] = np.vdot(delta_f[i], residual).real
        for j in range(count):
            gram[i, j] = np.vdot(delta_f[i], delta_f[j]).real
    scale = max(float(np.max(np.diag(gram))), 1.0)
    gamma = np.linalg.solve(gram + np.eye(count) * (1e-13 * scale), rhs_small)
    candidate = v + residual
    for coefficient, difference in zip(gamma, delta_v):
        candidate -= coefficient * difference
    return candidate, count


def preconditioned_delta(residual, slope_native, local, mu, chunk=128):
    """Apply (I - mu local diag(slope_native))^-1 pointwise in small batches."""
    n, _, m = residual.shape
    flat_residual = residual.reshape(-1, m)
    flat_slope = slope_native.reshape(-1, m)
    delta = np.empty_like(flat_residual)
    identity = np.eye(m)
    for start in range(0, flat_residual.shape[0], chunk):
        stop = min(start + chunk, flat_residual.shape[0])
        matrices = identity[None, :, :] - mu * local[None, :, :] * flat_slope[start:stop, None, :]
        delta[start:stop] = np.linalg.solve(
            matrices, flat_residual[start:stop, :, None])[..., 0]
    return delta.reshape(n, n, m)


def scaled_type2_candidate(x, d, history_x, history_d, memory=6):
    """Standard Type-II candidate for G(x)=x+d, with relative regularization."""
    count = min(memory, len(history_d) - 1)
    if count == 0:
        return x + d, 0, 0.0
    delta_d = [history_d[-j] - history_d[-j - 1] for j in range(1, count + 1)]
    delta_g = [((history_x[-j] + history_d[-j]) -
                (history_x[-j - 1] + history_d[-j - 1]))
               for j in range(1, count + 1)]
    gram = np.empty((count, count), dtype=float)
    rhs_small = np.empty(count, dtype=float)
    for i in range(count):
        rhs_small[i] = np.vdot(delta_d[i], d).real
        for j in range(count):
            gram[i, j] = np.vdot(delta_d[i], delta_d[j]).real
    diagonal_scale = float(np.max(np.abs(np.diag(gram))))
    regularizer = 1e-12 * diagonal_scale
    if regularizer:
        gamma = np.linalg.solve(gram + regularizer * np.eye(count), rhs_small)
    else:
        gamma = np.linalg.lstsq(gram, rhs_small, rcond=None)[0]
    candidate = x + d
    for coefficient, difference in zip(gamma, delta_g):
        candidate -= coefficient * difference
    return candidate, count, regularizer


def _save_field_atomic(field, save_path):
    """Write a validated real float64 field with an atomic final rename."""
    if not np.isrealobj(field) or not np.isfinite(field).all():
        raise ValueError("refusing to replace a saved field with invalid data")
    target = Path(save_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{target.stem}.", suffix=".tmp",
                                     dir=target.parent)
    os.close(fd)
    try:
        with open(temporary, "wb") as stream:
            np.save(stream, np.asarray(field, dtype=np.float64), allow_pickle=False)
            stream.flush()
            os.fsync(stream.fileno())
        loaded = np.load(temporary, allow_pickle=False)
        if loaded.dtype != np.dtype(np.float64) or not np.array_equal(loaded, field):
            raise ValueError("serialized field failed dtype or equality check")
        os.replace(temporary, target)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def run_alternative(source, n=279, steps=4, tolerance=1e-12, max_calls=60,
                    save_path=None):
    """Fast alternative: four raw steps, then Type-II Anderson on 0.5 P F."""
    with tempfile.TemporaryDirectory(prefix="bressloff-angular-alt-") as temp:
        fields = load_fields(source, Path(temp))
        original, meta = fields[n]
        q, mu, bias, order = meta["q"], meta["mu"], .01, meta["schedule"]["nodes"]
        initial = axial_interpolate(original, 96)
        diagonal, local = correction_operator(n, q, mu, bias, order)
        x = initial.copy()
        raw_rows = []
        for iteration in range(steps + 1):
            residual = rhs(x, n, 3 * n, q, mu, bias, diagonal, local)
            metrics = angular_rms(residual)
            raw_rows.append(dict(iteration=iteration, phase="raw", **metrics,
                                 relative_to_interpolated=relative_l2(x, initial)))
            print("alternative raw", raw_rows[-1], flush=True)
            if iteration < steps:
                x = x + residual

        setup_residual, slope_native = rhs(
            x, n, 3 * n, q, mu, bias, diagonal, local, return_slope=True)
        current_metrics = angular_rms(setup_residual)
        history_x = []
        history_d = []
        rows = list(raw_rows)
        attempts = []
        nonlinear_calls = steps + 2
        status = "alternative_call_limit"
        for iteration in range(max_calls):
            if current_metrics["max"] < tolerance:
                status = "converged_to_tolerance"
                break
            d = .5 * preconditioned_delta(setup_residual, slope_native, local, mu)
            history_x.append(x.copy())
            history_d.append(d.copy())
            if len(history_x) > 6:
                del history_x[0], history_d[0]
            candidate, history_count, regularizer = scaled_type2_candidate(
                x, d, history_x, history_d, memory=6)
            candidate_residual = rhs(candidate, n, 3 * n, q, mu, bias, diagonal, local)
            nonlinear_calls += 1
            candidate_metrics = angular_rms(candidate_residual)
            method = "type2"
            accepted = candidate_metrics["rms"] < current_metrics["rms"]
            if not accepted and nonlinear_calls < steps + 2 + max_calls:
                del candidate, candidate_residual
                candidate = x + .5 * d
                candidate_residual = rhs(candidate, n, 3 * n, q, mu, bias, diagonal, local)
                nonlinear_calls += 1
                candidate_metrics = angular_rms(candidate_residual)
                method = "raw_half_backstop"
                accepted = candidate_metrics["rms"] < current_metrics["rms"]
            attempt_row = dict(iteration=iteration + 1, method=method,
                               history=history_count, regularizer=regularizer,
                               rms=candidate_metrics["rms"], max=candidate_metrics["max"],
                               accepted=bool(accepted))
            attempts.append(attempt_row)
            print("alternative", attempt_row, flush=True)
            if not accepted:
                status = "alternative_stalled"
                break
            x = candidate
            setup_residual = candidate_residual
            current_metrics = candidate_metrics
            rows.append(dict(iteration=steps + len(attempts), phase="alternative",
                             **candidate_metrics,
                             relative_to_interpolated=relative_l2(x, initial)))
            if len(attempts) % 10 == 0:
                np.savez(Path(temp) / "alternative-checkpoint.npz", x=x,
                         residual=setup_residual, attempt=len(attempts))
            del d, candidate_residual
            gc.collect()
        fresh_residual = rhs(x, n, 3 * n, q, mu, bias, diagonal, local)
        fresh_metrics = angular_rms(fresh_residual)
        if fresh_metrics["max"] < tolerance:
            status = "converged_to_tolerance"
        saved_field = None
        if save_path is not None and fresh_metrics["max"] <= tolerance:
            _save_field_atomic(x, save_path)
            saved_field = dict(name=Path(save_path).name, shape=list(x.shape), dtype="float64")
        return dict(format="bressloff-angular-correct-v1",
                    model_family="bressloff_orientation_hypercolumn",
                    source_key="bressloff-2001",
                    implementation_status="optional alternative Type-II Anderson preconditioned replay",
                    public_claim_level="conditional numerical diagnostic",
                    rights_status="generated summary metrics only",
                    calibration_claim_allowed=False, stationary_solve_performed=True,
                    stability_claim_allowed=False, n=n, m=96, p=3 * n,
                    q=q, mu=mu, bias=bias, aperture_nodes=order,
                    archive_sha256=ARCHIVE_SHA256, source_field_sha256=SOURCE_SHA256,
                    upstream_source_sha256=SOURCE_SHA256, actual_field_sha256=meta["sha256"],
                    source_sha256=meta["sha256"], archived_residual=meta["field"]["residual"],
                    baseline_48=dict(archived_stationary_residual_max=meta["field"]["residual"],
                                     source_field_sha256=SOURCE_SHA256,
                                     check="hash-checked archived WIDER M=48 field; no new solve"),
                    solver="alternative", raw_steps=steps,
                    accelerator="standard Type-II Anderson on d=0.5 local_inverse(F)",
                    preconditioner="pointwise native-grid (I - mu local diag(slope_native))^-1, chunk=128",
                    history_memory=6, max_alternative_calls=max_calls,
                    alternative_calls=len(attempts), nonlinear_calls=nonlinear_calls,
                    tolerance=tolerance, status=status, raw_rows=raw_rows, rows=rows,
                    alternative_attempts=attempts, fresh_map_validation=fresh_metrics,
                    **({"saved_field": saved_field} if saved_field else {}),
                    independent_projection=independent_projection_check(x, original),
                    mismatch_relative_to_interpolated=mismatch(x, initial),
                    unresolved_limit="The stationary residual applies only to this finite grid. Stability and continuum convergence remain open.",
                    next_discriminating_step="Check the spatial change between corrected fields, then recompute the weak growth rate at 96 orientations.")


def run(source, n=279, steps=4, tolerance=1e-12, accel_calls=30, precond_calls=40,
        solver="primary", *, save_path=None):
    if solver == "alternative":
        return run_alternative(source, n, steps, tolerance, precond_calls, save_path)
    with tempfile.TemporaryDirectory(prefix="bressloff-angular-correct-") as temp:
        fields = load_fields(source, Path(temp))
        original, meta = fields[n]
        q, mu, bias, order = meta["q"], meta["mu"], .01, meta["schedule"]["nodes"]
        initial = axial_interpolate(original, 96)
        v = initial.copy()
        diagonal, local = correction_operator(n, q, mu, bias, order)
        rows = []
        raw_rows = []
        states = [v.copy()]
        residuals = []
        for iteration in range(steps + 1):
            residual = rhs(v, n, 3 * n, q, mu, bias, diagonal, local)
            metrics = angular_rms(residual)
            row = dict(iteration=iteration, **metrics,
                       phase="raw", relative_to_interpolated=relative_l2(v, initial))
            rows.append(row)
            raw_rows.append(row.copy())
            residuals.append(residual.copy())
            print("iteration", iteration, row, flush=True)
            if iteration == steps:
                break
            v = v + residual
            states.append(v.copy())

        attempts = []
        # Raw rows are retained in the report; only two differences are needed
        # for the accelerated solve, keeping field history below the memory cap.
        states = states[-3:]
        residuals = residuals[-3:]
        gc.collect()
        status = "raw_four_step_limit"
        accepted_acceleration = 0
        current_metrics = angular_rms(residuals[-1])
        for attempt in range(accel_calls):
            if current_metrics["max"] < tolerance:
                status = "converged_to_tolerance"
                break
            candidate, history_count = anderson_candidate(
                v, residuals[-1], states, residuals, memory=2)
            candidate_residual = rhs(candidate, n, 3 * n, q, mu, bias, diagonal, local)
            candidate_metrics = angular_rms(candidate_residual)
            attempt_row = dict(attempt=attempt + 1, method="anderson", history=history_count,
                               rms=candidate_metrics["rms"], max=candidate_metrics["max"],
                               accepted=False)
            accepted = candidate_metrics["rms"] < current_metrics["rms"]
            if not accepted:
                del candidate_residual
                candidate = v + residuals[-1]
                candidate_residual = rhs(candidate, n, 3 * n, q, mu, bias, diagonal, local)
                candidate_metrics = angular_rms(candidate_residual)
                attempt_row.update(fallback="raw", fallback_rms=candidate_metrics["rms"],
                                   fallback_max=candidate_metrics["max"])
                accepted = candidate_metrics["rms"] < current_metrics["rms"]
            attempt_row["accepted"] = bool(accepted)
            attempts.append(attempt_row)
            print("acceleration", attempt_row, flush=True)
            if not accepted:
                del candidate, candidate_residual
                status = "acceleration_stalled"
                break
            v = candidate
            residuals.append(candidate_residual.copy())
            states.append(v.copy())
            del candidate_residual
            current_metrics = candidate_metrics
            accepted_acceleration += 1
            rows.append(dict(iteration=steps + accepted_acceleration,
                             phase="anderson", **candidate_metrics,
                             relative_to_interpolated=relative_l2(v, initial)))
            if current_metrics["max"] < tolerance:
                status = "converged_to_tolerance"
                break
            if len(states) > 3:
                del states[0], residuals[0]
            gc.collect()
        else:
            status = "acceleration_call_limit"

        precondition_attempts = []
        precondition_setup_residual, slope_native = rhs(
            v, n, 3 * n, q, mu, bias, diagonal, local, return_slope=True)
        current_metrics = angular_rms(precondition_setup_residual)
        precondition_accepted = 0
        if current_metrics["max"] < tolerance:
            status = "converged_to_tolerance"
        for attempt in range(precond_calls):
            if current_metrics["max"] < tolerance:
                break
            delta = preconditioned_delta(precondition_setup_residual, slope_native, local, mu)
            accepted = False
            for damping in (1.0, 0.5, 0.25):
                candidate = v + damping * delta
                candidate_residual = rhs(candidate, n, 3 * n, q, mu, bias, diagonal, local)
                candidate_metrics = angular_rms(candidate_residual)
                if candidate_metrics["rms"] < current_metrics["rms"]:
                    accepted = True
                    break
                del candidate, candidate_residual
            attempt_row = dict(attempt=attempt + 1, method="local_inverse",
                               damping=damping, rms=candidate_metrics["rms"],
                               max=candidate_metrics["max"], accepted=accepted)
            precondition_attempts.append(attempt_row)
            print("precondition", attempt_row, flush=True)
            if not accepted:
                status = "preconditioner_stalled"
                break
            v = candidate
            precondition_setup_residual = candidate_residual
            current_metrics = candidate_metrics
            precondition_accepted += 1
            rows.append(dict(iteration=steps + accepted_acceleration + precondition_accepted,
                             phase="preconditioned", **candidate_metrics,
                             relative_to_interpolated=relative_l2(v, initial)))
            del delta, candidate_residual
            gc.collect()
        else:
            status = "precondition_call_limit"

        fresh_residual = rhs(v, n, 3 * n, q, mu, bias, diagonal, local)
        fresh_metrics = angular_rms(fresh_residual)
        if fresh_metrics["max"] < tolerance:
            status = "converged_to_tolerance"
        return dict(format="bressloff-angular-correct-v1",
                    model_family="bressloff_orientation_hypercolumn",
                    source_key="bressloff-2001",
                    implementation_status="bounded fixed-point plus safeguarded Anderson correction of a frozen field",
                    public_claim_level="conditional numerical diagnostic",
                    rights_status="generated summary metrics only",
                    calibration_claim_allowed=False, stationary_solve_performed=True,
                    stability_claim_allowed=False, n=n, m=96, p=3 * n,
                    q=q, mu=mu, bias=bias, aperture_nodes=order,
                    archive_sha256=ARCHIVE_SHA256, source_field_sha256=SOURCE_SHA256,
                    source_sha256=meta["sha256"], archived_residual=meta["field"]["residual"],
                    baseline_48=dict(archived_stationary_residual_max=meta["field"]["residual"],
                                     source_field_sha256=SOURCE_SHA256,
                                     check="hash-checked archived WIDER M=48 field; no new solve"),
                    solver="primary", update="raw v_new=v+F(v) updates followed by safeguarded extrapolation",
                    raw_steps=steps, accelerator="two-difference mixing, monotone RMS safeguard",
                    history_memory=2, max_acceleration_calls=accel_calls,
                    acceleration_calls=len(attempts), accepted_acceleration_steps=accepted_acceleration,
                    preconditioner="pointwise native-grid (I - mu local diag(slope_native))^-1, chunk=128",
                    max_precondition_calls=precond_calls, precondition_calls=len(precondition_attempts),
                    accepted_precondition_steps=precondition_accepted,
                    tolerance=tolerance, status=status, raw_rows=raw_rows, rows=rows,
                    acceleration_attempts=attempts, precondition_attempts=precondition_attempts,
                    precondition_setup=angular_rms(precondition_setup_residual),
                    fresh_map_validation=fresh_metrics,
                    independent_projection=independent_projection_check(v, original),
                    mismatch_relative_to_interpolated=mismatch(v, initial),
                    unresolved_limit="The stationary residual applies only to this finite grid. Stability and continuum convergence remain open.",
                    next_discriminating_step="A further discriminating step would be a separately bounded low-band linear solve with fresh full-map checks; do not infer a continuum limit.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--fields", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--n", type=int, default=279, choices=(243, 279))
    cli.add_argument("--steps", type=int, default=4, choices=range(1, 5))
    cli.add_argument("--accel-calls", type=int, default=30, choices=range(1, 31))
    cli.add_argument("--precond-calls", type=int, default=40, choices=range(1, 41))
    cli.add_argument("--alternative-calls", type=int, default=60, choices=range(1, 61))
    cli.add_argument("--solver", choices=("primary", "alternative"), default="primary")
    cli.add_argument("--save-field", type=Path, default=None)
    args = cli.parse_args()
    precond_calls = args.alternative_calls if args.solver == "alternative" else args.precond_calls
    result = run(args.fields, args.n, args.steps, accel_calls=args.accel_calls,
                 precond_calls=precond_calls, solver=args.solver,
                 save_path=args.save_field)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes((json.dumps(result, indent=2, allow_nan=False) + "\n").encode())
