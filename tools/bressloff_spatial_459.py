"""Bounded M96 stationary refinement from N423 to N459.

The numerical primitives are isolated from the verified N423 worker and are
configured here for this refinement only. No mode or eigenvalue solve occurs.
"""
import argparse
import importlib.util
import json
import os
import time
from pathlib import Path

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np
from scipy.signal import resample

_spec = importlib.util.spec_from_file_location("_bressloff_spatial_423_core", Path(__file__).with_name("bressloff_spatial_423.py"))
core = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(core)

N, M = 459, 96
Q, MU, BIAS = 1.0036017573926368, 0.9953930048807454, 0.01
EXPECTED_SCHEDULE_NODES = 4349


def warm_interpolate(field):
    if field.shape != (423, 423, M) or field.dtype != np.float64:
        raise ValueError("expected validated float64 N423 M96 field")
    out = resample(resample(field, N, axis=0), N, axis=1).real
    if out.shape != (N, N, M) or not np.isfinite(out).all():
        raise ValueError("invalid warm interpolation")
    return np.asarray(out, dtype=np.float64)


def _check_pause(marker):
    if marker and Path(marker).exists():
        raise RuntimeError("PAUSE sentinel present")


def _load_checkpoint(path, source_hash, max_calls):
    with np.load(path, allow_pickle=False) as saved:
        if str(saved["input_sha256"]) != source_hash:
            raise ValueError("unverified checkpoint source")
        x = np.asarray(saved["field"], dtype=np.float64)
        residual = np.asarray(saved["residual"], dtype=np.float64)
        calls = int(saved["iteration"])
        rows = json.loads(str(saved["rows"]))
    if x.shape != (N, N, M) or residual.shape != x.shape or calls < 0 or calls > max_calls or len(rows) != calls:
        raise ValueError("invalid checkpoint")
    if not np.isfinite(x).all() or not np.isfinite(residual).all():
        raise ValueError("non-finite checkpoint")
    return x, residual, calls, rows


def solve(source, work, max_calls=100, tolerance=1e-12):
    source, work = Path(source), Path(work)
    work.mkdir(parents=True, exist_ok=True)
    if not source.exists():
        raise FileNotFoundError(source)
    pause = os.environ.get("BRESSLOFF_PAUSE")
    _check_pause(pause)
    source_hash = core.sha256_file(source)
    expected_hash = "d56e9810cf6cea5538de27798be7059cac5f7eaf6725975fd1da39581bbc569a"
    if source_hash != expected_hash:
        raise ValueError("N423 source hash guard failed")
    prior_path = Path(__file__).resolve().parents[1] / "reports/bressloff-spatial-423.json"
    prior = json.loads(prior_path.read_bytes())
    if prior["output_sha256"] != source_hash or prior["n"] != 423 or prior["m"] != M:
        raise ValueError("N423 prior report provenance guard failed")
    if (prior["q"], prior["mu"], prior["bias"]) != (Q, MU, BIAS):
        raise ValueError("WIDER parameter provenance mismatch")

    core.N, core.M, core.Q, core.MU, core.BIAS = N, M, Q, MU, BIAS
    source_field = np.load(source, allow_pickle=False)
    try:
        warm = warm_interpolate(source_field)
        x = warm
    finally:
        del source_field
    plan = core.c.schedule(Q, N)
    if plan["nodes"] != EXPECTED_SCHEDULE_NODES:
        raise ValueError(f"schedule(Q,459) node guard failed: {plan['nodes']}")
    order = plan["nodes"]
    diagonal, local = core.ac.correction_operator(N, Q, MU, BIAS, order)
    checkpoint = work / "checkpoint.npz"
    rows, calls = [], 0
    if checkpoint.exists():
        x, residual, calls, rows = _load_checkpoint(checkpoint, source_hash, max_calls)
    pid = os.getpid()
    core._write_status(work / "status.txt", state="running", pid=pid, input=source.name,
                       input_sha256=source_hash, n=N, m=M, response_grid=3*N,
                       aperture_nodes=order, calls=calls, max_calls=max_calls,
                       output="m96-459.npy", updated=time.time())
    residual, slope = core.ac.rhs(x, N, 3*N, Q, MU, BIAS, diagonal, local, return_slope=True)
    current = core.ac.angular_rms(residual)
    history_x, history_d = [], []
    while current["max"] > tolerance and calls < max_calls:
        _check_pause(pause)
        delta = 0.5 * core.ac.preconditioned_delta(residual, slope, local, MU)
        history_x.append(x.copy()); history_d.append(delta.copy())
        del history_x[:-7], history_d[:-7]
        candidate, history, regularizer = core.ac.scaled_type2_candidate(x, delta, history_x, history_d, memory=6)
        candidate = core.inversion_even(candidate)
        candidate_residual, slope = core.ac.rhs(candidate, N, 3*N, Q, MU, BIAS, diagonal, local, return_slope=True)
        candidate_metrics = core.ac.angular_rms(candidate_residual)
        accepted = candidate_metrics["rms"] < current["rms"]
        method = "type2"
        if not accepted:
            candidate = core.inversion_even(x + 0.5 * delta)
            candidate_residual, slope = core.ac.rhs(candidate, N, 3*N, Q, MU, BIAS, diagonal, local, return_slope=True)
            candidate_metrics = core.ac.angular_rms(candidate_residual)
            method, accepted = "raw_half_backstop", candidate_metrics["rms"] < current["rms"]
        calls += 1
        row = dict(iteration=calls, method=method, history=history, regularizer=regularizer,
                   accepted=bool(accepted), **candidate_metrics, inversion=core.inversion_metrics(candidate))
        rows.append(row)
        core._checkpoint(checkpoint, candidate if accepted else x, candidate_residual if accepted else residual,
                         calls, rows, source_hash)
        if not accepted:
            core._write_status(work / "status.txt", state="stalled", pid=pid, calls=calls, updated=time.time())
            raise RuntimeError("stationary correction stalled")
        x, residual, current = candidate, candidate_residual, candidate_metrics
        core._write_status(work / "status.txt", state="running", pid=pid, calls=calls,
                           last_max=current["max"], last_rms=current["rms"], updated=time.time())
    fresh3 = core.ac.angular_rms(core.ac.rhs(x, N, 3*N, Q, MU, BIAS, diagonal, local))
    inv = core.inversion_metrics(x)
    if inv["max"] > 1e-12:
        x = core.inversion_even(x)
        fresh3 = core.ac.angular_rms(core.ac.rhs(x, N, 3*N, Q, MU, BIAS, diagonal, local))
        inv = core.inversion_metrics(x)
    if not (0 <= fresh3["max"] <= tolerance and 0 <= inv["max"] <= 1e-12):
        raise RuntimeError("fresh 3N residual or inversion validation failed")
    output = work / "m96-459.npy"
    core._save_field(x, output)
    result = dict(format="bressloff-spatial-field-v1", model_family="bressloff_orientation_hypercolumn",
                  source_key="bressloff-2001", implementation_status="stationary M96 spatial refinement",
                  public_claim_level="conditional numerical diagnostic", rights_status="generated summary metrics only",
                  calibration_claim_allowed=False, stationary_solve_performed=True, stability_claim_allowed=False,
                  n=N, m=M, p=3*N, fine_diagnostic_p=5*N, q=Q, mu=MU, bias=BIAS,
                  parameter_provenance="Q, MU and BIAS match the verified N423 WIDER report; aperture nodes follow schedule(Q,459).",
                  warm_field_provenance="verified unshifted N423 M96 real field; interpolated with scipy.signal.resample",
                  schedule_source="bressloff_continuum.schedule(Q, N)", aperture_nodes=order, schedule=plan,
                  input_file=source.name, input_sha256=source_hash, output_file=output.name,
                  output_sha256=core.sha256_file(output), nonlinear_calls=calls, tolerance=tolerance, rows=rows,
                  fresh_map_validation=fresh3, inversion_validation=inv,
                  warm_interpolation_drift=core.ac.mismatch(x, warm), relative_l2_to_n423=core.ac.relative_l2(warm, x),
                  reproducible_cli="python tools/bressloff_spatial_459.py --input Figure38-120/spatial_423/m96-423.npy --work Figure38-122/spatial_459",
                  unresolved_limits="Finite-grid stationary field only; no eigenvalue, stability, calibration, or continuum claim; no mode solve performed.",
                  next_discriminating_step="Use this accepted field only for a separately authorized downstream refinement.")
    (work / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    core._write_status(work / "status.txt", state="3N_verified_5N_running", pid=pid, calls=calls,
                       fresh_max=fresh3["max"], output=output.name, output_sha256=result["output_sha256"], updated=time.time())
    _check_pause(pause)
    fine = core.ac.angular_rms(core.independent_rhs_5n(x, diagonal, local))
    result["fine_residual_diagnostic"] = fine
    (work / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    core._write_status(work / "status.txt", state="complete", pid=pid, calls=calls,
                       fresh_max=fresh3["max"], fine_max=fine["max"], output=output.name,
                       output_sha256=result["output_sha256"], updated=time.time())
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--max-calls", type=int, default=100)
    args = parser.parse_args()
    solve(args.input, args.work, args.max_calls)
