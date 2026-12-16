"""Bounded M96 stationary refinement from N387 to N423."""
import argparse
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np
from scipy.signal import resample

import bressloff_angular_correct as ac
import bressloff_continuum as c
from bressloff_exchange import response

N, M = 423, 96
Q, MU, BIAS = 1.0036017573926368, 0.9953930048807454, 0.01


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def warm_interpolate(field):
    if field.shape != (387, 387, M) or field.dtype != np.float64:
        raise ValueError("expected validated float64 N387 M96 field")
    out = resample(resample(field, N, axis=0), N, axis=1).real
    if out.shape != (N, N, M) or not np.isfinite(out).all():
        raise ValueError("invalid warm interpolation")
    return np.asarray(out, dtype=np.float64)


def inversion_even(field):
    return 0.5 * (field + np.roll(field[::-1, ::-1, :], (1, 1), axis=(0, 1)))


def inversion_metrics(field):
    defect = field - np.roll(field[::-1, ::-1, :], (1, 1), axis=(0, 1))
    return dict(max=float(np.max(np.abs(defect))), rms=float(np.sqrt(np.mean(defect * defect))))


def _write_status(path, **values):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("".join(f"{key}={value}\n" for key, value in values.items()), encoding="utf-8")


def _check_pause(marker):
    if marker and Path(marker).exists():
        raise RuntimeError("PAUSE sentinel present")


def _check_origin(saved, source_hash):
    if "input_sha256" not in saved or str(saved["input_sha256"]) != source_hash:
        raise ValueError("unverified checkpoint source, use a fresh output directory")


def _checkpoint(path, field, residual, iteration, rows, source_hash):
    target = Path(path)
    fd, temporary = tempfile.mkstemp(prefix=".checkpoint-", suffix=".npz", dir=target.parent)
    os.close(fd)
    try:
        with open(temporary, "wb") as stream:
            np.savez(stream, field=field, residual=residual, iteration=np.array(iteration),
                     rows=np.array(json.dumps(rows)), input_sha256=np.array(source_hash))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _save_field(field, path):
    if field.dtype != np.float64 or not np.isrealobj(field) or not np.isfinite(field).all():
        raise ValueError("refusing invalid field export")
    target = Path(path)
    fd, temporary = tempfile.mkstemp(prefix=f".{target.stem}-", suffix=".npy", dir=target.parent)
    os.close(fd)
    try:
        with open(temporary, "wb") as stream:
            np.save(stream, field, allow_pickle=False)
            stream.flush()
            os.fsync(stream.fileno())
        loaded = np.load(temporary, allow_pickle=False)
        if loaded.dtype != np.float64 or not np.array_equal(loaded, field):
            raise ValueError("field export roundtrip failed")
        os.replace(temporary, target)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def independent_rhs_5n(field, diagonal, local):
    """Independent fine-grid residual assembly, streamed one orientation at a time."""
    p = 5 * N
    response_band = np.empty((N, N, M), dtype=complex)
    for k in range(M):
        lifted = ac.spatial_lift(field[..., k], p)
        value, _ = response(lifted, BIAS)
        response_band[..., k] = ac.retained_fft(value, N)
        del lifted
    filtered = response_band * diagonal + response_band @ local
    result = MU * np.fft.ifft2(filtered, axes=(0, 1), norm="forward").real - field
    return result


def solve(source, work, max_calls=95, tolerance=1e-12):
    source, work = Path(source), Path(work)
    work.mkdir(parents=True, exist_ok=True)
    if not source.exists():
        raise FileNotFoundError(source)
    source_hash = sha256_file(source)
    pause = os.environ.get("BRESSLOFF_PAUSE")
    _check_pause(pause)
    prior = json.loads(Path(__file__).resolve().parents[1].joinpath("reports/bressloff-spatial-387.json").read_bytes())
    if source_hash != prior["output_sha256"] or prior["n"] != 387 or prior["m"] != M:
        raise ValueError("N387 spatial-387 report hash guard failed")
    if (prior["q"], prior["mu"], prior["bias"]) != (Q, MU, BIAS):
        raise ValueError("WIDER parameter provenance mismatch")
    source_field = np.load(source, allow_pickle=False)
    try:
        warm = warm_interpolate(source_field)
        x = warm
    finally:
        del source_field
    plan = c.schedule(Q, N)
    order = plan["nodes"]
    diagonal, local = ac.correction_operator(N, Q, MU, BIAS, order)
    checkpoint = work / "checkpoint.npz"
    rows, calls = [], 0
    if checkpoint.exists():
        with np.load(checkpoint, allow_pickle=False) as saved:
            _check_origin(saved, source_hash)
            x = np.asarray(saved["field"], dtype=np.float64)
            residual = np.asarray(saved["residual"], dtype=np.float64)
            calls = int(saved["iteration"])
            rows = json.loads(str(saved["rows"]))
        if x.shape != (N, N, M) or residual.shape != x.shape or calls < 0 or calls > max_calls or len(rows) != calls:
            raise ValueError("invalid checkpoint")
        if not np.isfinite(x).all() or not np.isfinite(residual).all():
            raise ValueError("non-finite checkpoint")
    pid = os.getpid()
    _write_status(work / "status.txt", state="running", pid=pid, input=source.name,
                  input_sha256=source_hash, n=N, m=M, response_grid=3*N,
                  aperture_nodes=order, calls=calls, max_calls=max_calls,
                  output="m96-423.npy", updated=time.time())
    residual, slope = ac.rhs(x, N, 3*N, Q, MU, BIAS, diagonal, local, return_slope=True)
    current = ac.angular_rms(residual)
    history_x, history_d = [], []
    while current["max"] > tolerance and calls < max_calls:
        _check_pause(pause)
        delta = 0.5 * ac.preconditioned_delta(residual, slope, local, MU)
        history_x.append(x.copy()); history_d.append(delta.copy())
        del history_x[:-7], history_d[:-7]
        candidate, history, regularizer = ac.scaled_type2_candidate(x, delta, history_x, history_d, memory=6)
        candidate = inversion_even(candidate)
        candidate_residual, slope = ac.rhs(candidate, N, 3*N, Q, MU, BIAS, diagonal, local, return_slope=True)
        candidate_metrics = ac.angular_rms(candidate_residual)
        accepted = candidate_metrics["rms"] < current["rms"]
        method = "type2"
        if not accepted:
            candidate = inversion_even(x + 0.5 * delta)
            candidate_residual, slope = ac.rhs(candidate, N, 3*N, Q, MU, BIAS, diagonal, local, return_slope=True)
            candidate_metrics = ac.angular_rms(candidate_residual)
            method, accepted = "raw_half_backstop", candidate_metrics["rms"] < current["rms"]
        calls += 1
        row = dict(iteration=calls, method=method, history=history, regularizer=regularizer,
                   accepted=bool(accepted), **candidate_metrics, inversion=inversion_metrics(candidate))
        rows.append(row)
        _checkpoint(checkpoint, candidate if accepted else x, candidate_residual if accepted else residual,
                    calls, rows, source_hash)
        if not accepted:
            _write_status(work / "status.txt", state="stalled", pid=pid, calls=calls, updated=time.time())
            raise RuntimeError("stationary correction stalled")
        x, residual, current = candidate, candidate_residual, candidate_metrics
        _write_status(work / "status.txt", state="running", pid=pid, calls=calls,
                      last_max=current["max"], last_rms=current["rms"], updated=time.time())
    fresh3 = ac.angular_rms(ac.rhs(x, N, 3*N, Q, MU, BIAS, diagonal, local))
    inv = inversion_metrics(x)
    if inv["max"] > 1e-12:
        x = inversion_even(x)
        fresh3 = ac.angular_rms(ac.rhs(x, N, 3*N, Q, MU, BIAS, diagonal, local))
        inv = inversion_metrics(x)
    if not (0 <= fresh3["max"] <= tolerance and 0 <= inv["max"] <= 1e-12):
        raise RuntimeError("fresh 3N residual or inversion validation failed")
    output = work / "m96-423.npy"
    _save_field(x, output)
    result = dict(format="bressloff-spatial-field-v1", model_family="bressloff_orientation_hypercolumn",
                  source_key="bressloff-2001", implementation_status="stationary M96 spatial refinement",
                  public_claim_level="conditional numerical diagnostic", rights_status="generated summary metrics only",
                  calibration_claim_allowed=False, stationary_solve_performed=True, stability_claim_allowed=False,
                  n=N, m=M, p=3*N, fine_diagnostic_p=5*N, q=Q, mu=MU, bias=BIAS,
                  parameter_provenance="Q, MU and BIAS match the N387 WIDER report. Aperture nodes follow schedule(Q,423).",
                  warm_field_provenance="verified N387 M96 real field; interpolated with scipy.signal.resample",
                  schedule_source="bressloff_continuum.schedule(Q, N)",
                  aperture_nodes=order, schedule=plan, input_file=source.name, input_sha256=source_hash,
                  output_file=output.name, output_sha256=sha256_file(output), nonlinear_calls=calls,
                  tolerance=tolerance, rows=rows, fresh_map_validation=fresh3,
                  inversion_validation=inv, warm_interpolation_drift=ac.mismatch(x, warm),
                  relative_l2_to_n387=ac.relative_l2(warm, x),
                  reproducible_cli="python tools/bressloff_spatial_423.py --input Figure38-119/spatial_387/m96-387.npy --work Figure38-120/spatial_423",
                  unresolved_limits="Finite-grid stationary field only; no eigenvalue, stability, calibration, or continuum claim; no mode solve performed.",
                  next_discriminating_step="Use the stationary field in the paired weak-shift calculation at N423.")
    (work / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    _write_status(work / "status.txt", state="3N_verified_5N_running", pid=pid, calls=calls,
                  fresh_max=fresh3["max"], output=output.name, output_sha256=result["output_sha256"], updated=time.time())
    _check_pause(pause)
    fine = ac.angular_rms(independent_rhs_5n(x, diagonal, local))
    result["fine_residual_diagnostic"] = fine
    (work / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    _write_status(work / "status.txt", state="complete", pid=pid, calls=calls, fresh_max=fresh3["max"],
                  fine_max=fine["max"], output=output.name, output_sha256=result["output_sha256"], updated=time.time())
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--max-calls", type=int, default=105)
    args = parser.parse_args()
    solve(args.input, args.work, args.max_calls)
