"""Continue the validated M96 stationary field from N279 to N315."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np
from scipy.signal import resample

import bressloff_angular_correct as ac
import bressloff_continuum as c

N = 315
M = 96
Q = 1.0036017573926368
MU = 0.9953930048807454
BIAS = 0.01


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def warm_interpolate(field, n=N):
    if field.shape != (279, 279, M) or field.dtype != np.float64:
        raise ValueError("expected the validated float64 N279 M96 field")
    out = resample(resample(field, n, axis=0), n, axis=1).real
    if out.shape != (n, n, M) or not np.isfinite(out).all():
        raise ValueError("invalid warm interpolation")
    return np.asarray(out, dtype=np.float64)


def _write_status(path, **values):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{key}={value}" for key, value in values.items()]
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _checkpoint(path, field, residual, iteration, rows):
    target = Path(path)
    temporary = target.with_name("." + target.name + ".tmp.npz")
    np.savez(temporary, field=field, residual=residual,
             iteration=np.array(iteration), rows=np.array(json.dumps(rows)))
    os.replace(temporary, target)


def public_result(result):
    result = dict(result)
    result.pop("solver_pid", None)
    result["implementation_status"] = "stationary M96 spatial refinement"
    result["reproducible_cli"] = ("python tools/bressloff_spatial_field.py "
                                  "--input Figure38-115/m96-279.npy --work Figure38-117/spatial_field")
    result["next_discriminating_step"] = "Refine the angular resolution at fixed spatial resolution."
    return result


def append_history(xs, ds, x, d):
    # Six secant differences need only the most recent seven iterates.
    xs.append(x.copy())
    ds.append(d.copy())
    del xs[:-7], ds[:-7]


def solve(source, work, max_calls=60, tolerance=1e-12):
    source = Path(source)
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    if not source.exists():
        raise FileNotFoundError(source)
    source_hash = sha256_file(source)
    root = Path(__file__).resolve().parents[1]
    prior = json.loads((root / "reports/bressloff-angular-polish.json").read_bytes())
    if source_hash != prior["runs"]["279"]["field_sha256"]:
        raise ValueError("N279 seed hash mismatch")
    if not 0 < tolerance <= 1e-12:
        raise ValueError("invalid stationary tolerance")
    source_field = np.load(source, allow_pickle=False)
    try:
        warm = warm_interpolate(source_field)
    finally:
        del source_field
    plan = c.schedule(Q, N)
    order = plan["nodes"]
    diagonal, local = ac.correction_operator(N, Q, MU, BIAS, order)
    checkpoint = work / "checkpoint.npz"
    rows = []
    x = warm.copy()
    calls = 0
    if checkpoint.exists():
        with np.load(checkpoint, allow_pickle=False) as saved:
            if saved["field"].shape != x.shape or int(saved["iteration"]) < 0:
                raise ValueError("invalid checkpoint")
            x = np.asarray(saved["field"], dtype=np.float64)
            rows = json.loads(str(saved["rows"]))
            calls = int(saved["iteration"])
        if not np.isfinite(x).all() or calls > max_calls or len(rows) != calls:
            raise ValueError("invalid checkpoint data")
    pid = os.getpid()
    _write_status(work / "status.txt", state="running", pid=pid, input=source.name,
                  input_sha256=source_hash, n=N, m=M, response_grid=3*N,
                  aperture_nodes=order, calls=calls, max_calls=max_calls,
                  output="m96-315.npy", updated=time.time())
    residual, slope = ac.rhs(x, N, 3 * N, Q, MU, BIAS, diagonal, local, return_slope=True)
    current = ac.angular_rms(residual)
    history_x, history_d = [], []
    while current["max"] > tolerance and calls < max_calls:
        delta = 0.5 * ac.preconditioned_delta(residual, slope, local, MU)
        append_history(history_x, history_d, x, delta)
        candidate, history, regularizer = ac.scaled_type2_candidate(
            x, delta, history_x, history_d, memory=6)
        candidate_residual, slope = ac.rhs(candidate, N, 3 * N, Q, MU, BIAS, diagonal, local, return_slope=True)
        candidate_metrics = ac.angular_rms(candidate_residual)
        accepted = candidate_metrics["rms"] < current["rms"]
        if not accepted:
            candidate = x + 0.5 * delta
            candidate_residual, slope = ac.rhs(candidate, N, 3 * N, Q, MU, BIAS, diagonal, local, return_slope=True)
            candidate_metrics = ac.angular_rms(candidate_residual)
            method = "raw_half_backstop"
            accepted = candidate_metrics["rms"] < current["rms"]
        else:
            method = "type2"
        calls += 1
        row = dict(iteration=calls, method=method, history=history,
                   regularizer=regularizer, accepted=bool(accepted), **candidate_metrics)
        rows.append(row)
        if not accepted:
            _checkpoint(checkpoint, x, residual, calls, rows)
            _write_status(work / "status.txt", state="stalled", pid=pid, calls=calls,
                          last_max=candidate_metrics["max"], updated=time.time())
            raise RuntimeError("stationary correction stalled")
        x, residual, current = candidate, candidate_residual, candidate_metrics
        _checkpoint(checkpoint, x, residual, calls, rows)
        _write_status(work / "status.txt", state="running", pid=pid, calls=calls,
                      last_max=current["max"], last_rms=current["rms"], updated=time.time())
    fresh = ac.rhs(x, N, 3 * N, Q, MU, BIAS, diagonal, local)
    fresh_metrics = ac.angular_rms(fresh)
    drift = ac.mismatch(x, warm)
    if not np.isfinite(fresh).all() or fresh_metrics["max"] > tolerance:
        _write_status(work / "status.txt", state="incomplete", pid=pid, calls=calls,
                      fresh_max=fresh_metrics["max"], updated=time.time())
        raise RuntimeError("fresh residual did not meet tolerance")
    output = work / "m96-315.npy"
    ac._save_field_atomic(x, output)
    result = dict(format="bressloff-spatial-field-v1", model_family="bressloff_orientation_hypercolumn",
                  source_key="bressloff-2001", implementation_status="stationary M96 continuum refinement",
                  public_claim_level="conditional numerical diagnostic", rights_status="generated summary metrics only",
                  calibration_claim_allowed=False, stationary_solve_performed=True, stability_claim_allowed=False,
                  n=N, m=M, p=3*N, q=Q, mu=MU, bias=BIAS, aperture_nodes=order,
                  schedule=plan, input_file=source.name, input_sha256=source_hash,
                  output_file=output.name, output_sha256=sha256_file(output), solver_pid=pid,
                  nonlinear_calls=calls, tolerance=tolerance, rows=rows,
                  warm_interpolation_drift=drift, fresh_map_validation=fresh_metrics,
                  unresolved_limits="Finite-grid stationary field only; no eigenvalue or continuum claim.",
                  next_discriminating_step="Compare this fixed-M96 field against the validated N279 field and independently refine angular resolution.")
    result = public_result(result)
    (work / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    _write_status(work / "status.txt", state="complete", pid=pid, calls=calls,
                  fresh_max=fresh_metrics["max"], output=output.name,
                  output_sha256=result["output_sha256"], updated=time.time())
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--max-calls", type=int, default=60)
    args = parser.parse_args()
    solve(args.input, args.work, args.max_calls)
