"""Refine the N459 stationary field from 96 to 120 orientations."""
import argparse
import gc
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np

from bressloff_angular_120 import local_delta, metrics, rhs
from bressloff_angular_defect import axial_interpolate
from bressloff_continuum import schedule


N, SOURCE_M, M = 459, 96, 120
P, FINE_P = 3 * N, 5 * N
Q, MU, BIAS = 1.0036017573926368, 0.9953930048807454, 0.01
EXPECTED_APERTURE_NODES = 4349
EXPECTED_INPUT_SHA256 = "6dfe90ff6f97613deb3012dccc2f3e7c71f9770a9bc7082f0a1efa4d0de58e2a"
MAX_STEPS, MAX_SECONDS, HISTORY_MEMORY = 75, 7200.0, 6
TOLERANCE = 1e-12
DEFAULT_PAUSE_MARKERS = (Path("Figure38-122/PAUSE"), Path("Figure38-123/PAUSE"))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check_pause(marker):
    if marker is not None and Path(marker).exists():
        raise RuntimeError(f"PAUSE sentinel present: {marker}")


def validate_bounds(max_steps, max_seconds, tolerance):
    if not 1 <= max_steps <= MAX_STEPS or not 1.0 <= max_seconds <= MAX_SECONDS:
        raise ValueError("requested bounds exceed the N459 preparation contract")
    if not np.isfinite(tolerance) or not 0.0 < tolerance <= TOLERANCE:
        raise ValueError("tolerance must be finite and no greater than 1e-12")


def checked_metrics(residual):
    result = metrics(residual)
    values = (result["rms"], result["max"])
    if not result["finite"] or not np.isfinite(values).all():
        raise FloatingPointError("non-finite stationary residual metrics")
    return result


def drift_metrics(initial, field):
    delta = field - initial
    result = checked_metrics(delta)
    denominator = float(np.sqrt(np.mean(field * field)))
    result["relative_l2"] = result["rms"] / denominator if denominator else (0.0 if result["rms"] == 0.0 else float("inf"))
    if not np.isfinite(result["relative_l2"]):
        raise FloatingPointError("non-finite input drift metric")
    return result


def scaled_type2_candidate_streamed(x, d, history_x, history_d, memory=HISTORY_MEMORY):
    """Type-II candidate without stacking full field-sized difference lists."""
    count = min(memory, len(history_d) - 1)
    if count == 0:
        return x + d, 0, 0.0
    gram = np.empty((count, count), dtype=np.float64)
    rhs_small = np.empty(count, dtype=np.float64)
    for i in range(count):
        di = history_d[-i - 1] - history_d[-i - 2]
        rhs_small[i] = np.vdot(di, d).real
        for j in range(count):
            dj = history_d[-j - 1] - history_d[-j - 2]
            gram[i, j] = np.vdot(di, dj).real
    diagonal_scale = float(np.max(np.abs(np.diag(gram))))
    regularizer = 1e-12 * diagonal_scale
    gamma = np.linalg.solve(gram + regularizer * np.eye(count), rhs_small) if regularizer else np.linalg.lstsq(gram, rhs_small, rcond=None)[0]
    candidate = x + d
    for coefficient, j in zip(gamma, range(count)):
        dg = ((history_x[-j - 1] + history_d[-j - 1]) -
              (history_x[-j - 2] + history_d[-j - 2]))
        candidate -= coefficient * dg
    return candidate, count, regularizer


def choose_decreasing_candidate(field, delta, proposal, current_rms, evaluate):
    """Choose Anderson first, then decreasing half-step dampings."""
    for method, damping in (("anderson", 1.0), ("half_step", 0.5), ("damped_quarter_step", 0.25), ("damped_eighth_step", 0.125)):
        candidate = proposal if damping == 1.0 else field + damping * delta
        candidate = 0.5 * (candidate + np.roll(candidate[::-1, ::-1], (1, 1), axis=(0, 1)))
        if not np.isfinite(candidate).all():
            continue
        candidate_residual, candidate_slope, candidate_metrics = evaluate(candidate)
        if candidate_metrics["rms"] < current_rms:
            return candidate, candidate_residual, candidate_metrics, method, candidate_slope
    raise RuntimeError("stationary correction stalled: no decreasing candidate")


def write_status(path, **values):
    Path(path).write_text("".join(f"{key}={value}\n" for key, value in values.items()), encoding="utf-8")


def axial_projection_error(source, refined):
    """Measure the exact retained Fourier coefficients after real Nyquist split."""
    source_coeff = np.fft.fft(source, axis=-1) / source.shape[-1]
    refined_coeff = np.fft.fft(refined, axis=-1) / refined.shape[-1]
    half = source.shape[-1] // 2
    retained = np.zeros_like(source_coeff)
    retained[..., :half] = refined_coeff[..., :half]
    retained[..., -half + 1:] = refined_coeff[..., -half + 1:]
    retained[..., half] = refined_coeff[..., half] + refined_coeff[..., -half]
    return {"max": float(np.max(np.abs(retained - source_coeff))),
            "nyquist_half_max_error": max(float(np.max(np.abs(
                refined_coeff[..., sign * half] - .5 * source_coeff[..., half])))
                for sign in (-1, 1))}


def checked_interpolation(source, refined):
    errors = axial_projection_error(source, refined)
    if not all(np.isfinite(v) and v <= 1e-12 for v in errors.values()):
        raise ValueError("angular Nyquist resampling validation failed")
    return errors


def write_checkpoint(work, field, residual, step, rows, input_sha256):
    """Atomically write a checkpoint carrying its input provenance."""
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    target = work / "checkpoint.npz"
    fd, temporary = tempfile.mkstemp(prefix=".checkpoint-", suffix=".npz", dir=work)
    os.close(fd)
    try:
        with open(temporary, "wb") as stream:
            np.savez(stream, field=field, residual=residual, step=np.array(step),
                     rows=np.array(json.dumps(rows)), input_sha256=np.array(input_sha256),
                     n=np.array(field.shape[0]), m=np.array(field.shape[-1]),
                     aperture_nodes=np.array(EXPECTED_APERTURE_NODES))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return target


def load_checkpoint(path, input_sha256, max_steps, expected_shape=(N, N, M)):
    with np.load(path, allow_pickle=False) as saved:
        if str(saved["input_sha256"]) != input_sha256:
            raise ValueError("checkpoint input hash mismatch")
        field = np.asarray(saved["field"], dtype=np.float64)
        residual = np.asarray(saved["residual"], dtype=np.float64)
        step = int(saved["step"])
        rows = json.loads(str(saved["rows"]))
        if (int(saved["n"]), int(saved["m"])) != (expected_shape[0], expected_shape[-1]) or int(saved["aperture_nodes"]) != EXPECTED_APERTURE_NODES:
            raise ValueError("checkpoint grid provenance mismatch")
    if field.shape != expected_shape or residual.shape != field.shape or not np.isfinite(field).all() or not np.isfinite(residual).all():
        raise ValueError("invalid checkpoint field")
    if step < 0 or step > max_steps or len(rows) != step:
        raise ValueError("invalid checkpoint step history")
    return field, residual, step, rows


def preparation_contract():
    nodes = schedule(Q, N)["nodes"]
    if nodes != EXPECTED_APERTURE_NODES:
        raise RuntimeError(f"schedule(Q,459) returned {nodes}, expected {EXPECTED_APERTURE_NODES}")
    return {
        "format": "bressloff-angular-459-preparation-v1",
        "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001",
        "implementation_status": "preparation only; no production calculation performed",
        "public_claim_level": "conditional numerical diagnostic only",
        "rights_status": "generated summary metrics only",
        "calibration_claim_allowed": False,
        "stability_claim_allowed": False,
        "n": N, "m": M, "p": P, "fine_diagnostic_p": FINE_P,
        "source_m": SOURCE_M, "q": Q, "mu": MU, "bias": BIAS,
        "aperture_nodes": nodes,
        "input_sha256": EXPECTED_INPUT_SHA256,
        "output_sha256": None,
        "fresh_map_validation": {"max": None, "target": TOLERANCE},
        "fine_residual_diagnostic": {"max": None, "target": TOLERANCE},
        "stationary_solve_performed": False,
        "metadata": {
            "angular_resampling": "real periodic FFT interpolation with explicit split of M96 Nyquist coefficient",
            "response_grid": "3N",
            "independent_check_grid": "5N",
            "max_steps": MAX_STEPS, "max_seconds": MAX_SECONDS,
            "history_memory": HISTORY_MEMORY,
            "estimated_peak_memory_gib": 7.5,
            "memory_accounting": "14 retained history arrays (7 fields + 7 deltas), one streamed difference at a time; transient response/slope/local batches; histories freed before verification",
            "estimated_runtime_minutes": "20-120, based on the N459 M96 streamed solver and M120 cost multiplier",
            "checkpoint": "atomic checkpoint.npz with input hash, dimensions, and accepted-step history",
            "pause_markers": [marker.as_posix() for marker in DEFAULT_PAUSE_MARKERS],
            "input_report": "reports/bressloff-spatial-459.json",
        },
        "false_claims": [
            "No eigenvalue, stability, calibration, continuum, or perceptual claim follows.",
            "No source-paper figure is reproduced; all intended outputs are generated diagnostics.",
        ],
    }


def solve(input_path, work, output, report, pause_markers, max_steps=MAX_STEPS,
          max_seconds=MAX_SECONDS, tolerance=TOLERANCE):
    """Run the later-authorized stationary correction with bounded verification."""
    validate_bounds(max_steps, max_seconds, tolerance)
    input_path, work, output, report = map(Path, (input_path, work, output, report))
    markers = [Path(marker) for marker in pause_markers]
    for marker in markers:
        check_pause(marker)
    if sha256(input_path) != EXPECTED_INPUT_SHA256:
        raise ValueError("input SHA-256 guard failed")
    source = np.load(input_path, allow_pickle=False)
    if source.shape != (N, N, SOURCE_M) or source.dtype != np.float64 or not np.isfinite(source).all():
        raise ValueError("expected finite float64 N459 M96 input")
    input_hash = sha256(input_path)
    initial = axial_interpolate(source, M)
    if initial.shape != (N, N, M) or not np.isfinite(initial).all():
        raise ValueError("invalid M120 angular interpolation")
    interpolation = checked_interpolation(source, initial)
    del source
    order = schedule(Q, N)["nodes"]
    if order != EXPECTED_APERTURE_NODES:
        raise RuntimeError("aperture schedule guard failed")
    work.mkdir(parents=True, exist_ok=True)
    checkpoint = work / "checkpoint.npz"
    if checkpoint.exists():
        field, residual, steps, rows = load_checkpoint(checkpoint, input_hash, max_steps, (N, N, M))
        residual, slope = rhs(field, N, Q, MU, BIAS, order, M, 3)
    else:
        field = initial.copy()
        residual, slope = rhs(field, N, Q, MU, BIAS, order, M, 3)
        steps, rows = 0, []
    checked_metrics(residual)
    started = time.monotonic()
    history_field, history_delta = [], []
    while True:
        for marker in markers:
            check_pause(marker)
        if time.monotonic() - started > max_seconds or steps >= max_steps:
            break
        current = checked_metrics(residual)
        if current["max"] <= tolerance:
            break
        write_status(work / "status.txt", state="step_start", step=steps + 1, elapsed_seconds=time.monotonic() - started,
                     current_rms=current["rms"], current_max=current["max"])
        delta = 0.5 * local_delta(residual, slope, MU)
        history_field.append(field)
        history_delta.append(delta)
        del history_field[:-HISTORY_MEMORY - 1], history_delta[:-HISTORY_MEMORY - 1]
        proposal, history_count, regularizer = scaled_type2_candidate_streamed(field, delta, history_field, history_delta)

        def evaluate(candidate):
            candidate_residual, candidate_slope = rhs(candidate, N, Q, MU, BIAS, order, M, 3)
            return candidate_residual, candidate_slope, checked_metrics(candidate_residual)

        candidate, candidate_residual, candidate_metrics, method, candidate_slope = choose_decreasing_candidate(
            field, delta, proposal, current["rms"], evaluate)
        field, residual, slope, steps = candidate, candidate_residual, candidate_slope, steps + 1
        row = {"step": steps, "method": method, "history_count": history_count,
               "regularizer": regularizer, **candidate_metrics,
               "drift_against_interpolated_input": drift_metrics(initial, field)}
        rows.append(row)
        write_checkpoint(work, field, candidate_residual, steps, rows, input_hash)
        write_status(work / "status.txt", state="step_complete", step=steps, elapsed_seconds=time.monotonic() - started,
                     method=method, current_rms=candidate_metrics["rms"], current_max=candidate_metrics["max"])
        gc.collect()
    for marker in markers:
        check_pause(marker)
    history_field.clear(); history_delta.clear(); del residual, slope
    gc.collect()
    fresh3, _ = rhs(field, N, Q, MU, BIAS, order, M, 3)
    fine5, _ = rhs(field, N, Q, MU, BIAS, order, M, 5)
    fresh = checked_metrics(fresh3)
    fine = checked_metrics(fine5)
    inversion_residual = field - np.roll(field[::-1, ::-1], (1, 1), axis=(0, 1))
    inversion = checked_metrics(inversion_residual)
    if fresh["max"] > tolerance or fine["max"] > tolerance or inversion["max"] > tolerance:
        raise RuntimeError("fresh 3N/5N or inversion verification failed")
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{output.stem}-", suffix=".npy", dir=output.parent)
    os.close(fd)
    try:
        with open(temporary, "wb") as stream:
            np.save(stream, field, allow_pickle=False); stream.flush(); os.fsync(stream.fileno())
        if not np.array_equal(np.load(temporary, allow_pickle=False), field):
            raise ValueError("output roundtrip failed")
        os.replace(temporary, output)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    result = preparation_contract()
    result.update({"format": "bressloff-angular-459-v1", "implementation_status": "stationary N459 M120 angular refinement",
                   "stationary_solve_performed": True, "output_sha256": sha256(output),
                   "interpolation_check": interpolation, "output_written": True,
                   "fresh_map_validation": fresh, "fine_residual_diagnostic": fine,
                   "inversion_validation": inversion, "accepted_steps": steps,
                   "drift_against_interpolated_input": drift_metrics(initial, field), "rows": rows,
                   "input": {"file": input_path.name, "sha256": input_hash, "shape": [N, N, SOURCE_M]},
                   "output": {"file": output.name, "shape": [N, N, M]},
                   "reproducible_cli": "python tools/bressloff_angular_459.py --input Figure38-122/spatial_459/m96-459.npy --work Figure38-123/angular_459 --out Figure38-123/angular_459/m120-459.npy --report Figure38-123/angular_459/result.json --pause Figure38-122/PAUSE --pause Figure38-123/PAUSE"})
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true", help="print the contract without calculating")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--pause", type=Path, action="append",
                        default=list(DEFAULT_PAUSE_MARKERS))
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    parser.add_argument("--max-seconds", type=float, default=MAX_SECONDS)
    args = parser.parse_args()
    if args.prepare:
        print(json.dumps(preparation_contract(), indent=2))
        return
    required = (args.input, args.work, args.out, args.report)
    if any(value is None for value in required):
        parser.error("--input, --work, --out and --report are required unless --prepare is used")
    print(json.dumps(solve(args.input, args.work, args.out, args.report, args.pause,
                           args.max_steps, args.max_seconds), indent=2))


if __name__ == "__main__":
    main()
