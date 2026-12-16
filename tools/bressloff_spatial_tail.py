"""Integration-inclusive M96 spatial-tail diagnostics from tracked budget reports."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np


PARAMETERS = {
    "q": 1.0036017573926368,
    "mu": 0.9953930048807454,
    "bias": 0.01,
    "shift": [0.009003755154396532, 0.004017676080134898],
}
EXPECTED_N = (243, 279, 315, 351, 387)


@dataclass(frozen=True)
class RateRecord:
    n: int
    rate_name: str
    value: float
    uncertainty: float
    residual: float = 0.0
    field_sha256: str = ""
    vector_sha256: str = ""
    source: str = ""


def _finite(value: object) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def _assert_parameters(data: dict, label: str) -> None:
    for key in ("q", "mu", "bias"):
        if not _finite(data.get(key)) or not math.isclose(float(data[key]), PARAMETERS[key], rel_tol=0.0, abs_tol=1e-14):
            raise ValueError(f"{label}: parameter guard failed for {key}")
    shift = data.get("shift")
    if not isinstance(shift, list) or len(shift) != 2 or any(not _finite(x) for x in shift):
        raise ValueError(f"{label}: invalid shift")
    if not np.allclose(shift, PARAMETERS["shift"], rtol=0.0, atol=1e-14):
        raise ValueError(f"{label}: shift guard failed")


def _row_record(key: str, row: dict, source: str) -> RateRecord:
    parts = key.split("-")
    if len(parts) == 3:
        n, m, rate_name = int(parts[0]), int(parts[1]), parts[2]
    else:
        n, rate_name = int(parts[0]), parts[1]
        m = int(row.get("m", 0))
    if n != int(row.get("n", -1)) or m != 96 or rate_name not in {"first", "neighbor"}:
        raise ValueError(f"{source}:{key}: M96 row guard failed")
    values = [row.get(k) for k in ("rate", "radius", "residual")]
    if any(not _finite(v) for v in values) or float(row["radius"]) <= 0.0 or float(row["residual"]) < 0.0:
        raise ValueError(f"{source}:{key}: non-finite or invalid uncertainty data")
    field = row.get("field_sha256")
    vector = row.get("vector_sha256")
    if not isinstance(field, str) or not field or not isinstance(vector, str) or not vector:
        raise ValueError(f"{source}:{key}: missing source hashes")
    return RateRecord(n, rate_name, float(row["rate"]), float(row["radius"]), float(row["residual"]),
                      field, vector, f"{source}:rows:{key}")


def load_budget_records(cross_path: Path, refinement_path: Path) -> tuple[dict[str, list[RateRecord]], str, dict]:
    cross = json.loads(cross_path.read_text(encoding="utf-8"))
    refinement = json.loads(refinement_path.read_text(encoding="utf-8"))
    _assert_parameters(cross, "cross-budget")
    _assert_parameters(refinement, "refinement-budget")
    normalized_rows = {}
    records = {"first": [], "neighbor": []}
    for key, row in cross["rows"].items():
        parts = key.split("-")
        if len(parts) == 3 and int(parts[1]) == 96 and int(parts[0]) in {243, 279, 351, 387}:
            normalized_rows[key] = row
            record = _row_record(key, row, "reports/bressloff-cross-budget.json")
            records[record.rate_name].append(record)
    for key, row in refinement["rows"].items():
        if key in {"315-first", "315-neighbor"}:
            normalized_rows[key] = row
            record = _row_record(key, row, "reports/bressloff-refinement-budget.json")
            records[record.rate_name].append(record)
    for name in records:
        records[name].sort(key=lambda r: r.n)
        if [r.n for r in records[name]] != list(EXPECTED_N):
            raise ValueError(f"{name}: expected exactly five M96 grid sizes")
        fields = {r.n: r.field_sha256 for r in records[name]}
        other = records["neighbor"] if name == "first" else records["first"]
        for r in other:
            if fields[r.n] != r.field_sha256:
                raise ValueError(f"N={r.n}: first and neighbor do not use the same field")
    normalized = {"parameters": PARAMETERS, "rows": {k: normalized_rows[k] for k in sorted(normalized_rows)}}
    source_hash = hashlib.sha256(json.dumps(normalized, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return records, source_hash, {"m": 96, "n_spacing": 36, "n": list(EXPECTED_N)}


def _design(model: str, n: np.ndarray, exponent: float = 1.0) -> np.ndarray:
    if model == "constant":
        return np.ones((n.size, 1))
    if model == "inverse":
        return np.column_stack((np.ones(n.size), 1.0 / n))
    if model == "power":
        return np.column_stack((np.ones(n.size), n ** (-exponent)))
    raise ValueError(f"unknown model {model}")


def _fit_one(model: str, records: list[RateRecord], target_n: int, allowance: float) -> dict:
    n = np.asarray([r.n for r in records], dtype=float)
    y = np.asarray([r.value for r in records], dtype=float)
    sigma = np.maximum(np.sqrt(np.asarray([r.uncertainty for r in records]) ** 2 + allowance ** 2), 1e-15)
    exponents = [0.25, 0.5, 1.0, 1.5, 2.0] if model == "power" else [1.0]
    best = None
    for exponent in exponents:
        design = _design(model, n, exponent)
        weights = 1.0 / sigma
        beta = np.linalg.lstsq(design * weights[:, None], y * weights, rcond=None)[0]
        residual = y - design @ beta
        score = float(np.sum((residual / sigma) ** 2))
        candidate = (score, exponent, beta, residual)
        if best is None or candidate[0] < best[0]:
            best = candidate
    score, exponent, beta, residual = best
    target = float((_design(model, np.asarray([float(target_n)]), exponent) @ beta)[0])
    last = records[-1].value
    asymptote = float(beta[0])
    rmse = float(np.sqrt(np.mean(residual * residual)))
    radius = float(max(rmse, max(r.uncertainty for r in records), allowance))
    return {"model": model, "exponent": exponent, "coefficients": beta.tolist(), "estimate": target,
            "interval": [target - radius, target + radius], "asymptote": asymptote,
            "remaining_to_target": target - last, "remaining_to_asymptote": asymptote - target,
            "fit_chi2": score, "fit_rmse": rmse, "allowance": allowance}


def fit_rate_models(records: Iterable[RateRecord], target_n: int = 423, integration_allowance: float = 0.0,
                    require_hindcasts: bool = True) -> dict:
    records = sorted(list(records), key=lambda r: r.n)
    if not records or len({r.rate_name for r in records}) != 1 or len(records) < 2:
        raise ValueError("fit_rate_models requires at least two records for one rate")
    if any(r.uncertainty < 0 for r in records):
        raise ValueError("uncertainties must be non-negative")
    names = ["constant", "power", "inverse"]
    fits = [_fit_one(name, records, target_n, integration_allowance) for name in names]
    hindcasts = []
    for held_out in (351, 387):
        training = [r for r in records if r.n < held_out]
        observed = next((r for r in records if r.n == held_out), None)
        if observed is None or len(training) < 3:
            if not require_hindcasts:
                continue
            raise ValueError(f"hindcast {held_out} requires three smaller training points")
        candidates = [_fit_one(name, training, held_out, integration_allowance) for name in names]
        errors = [abs(row["estimate"] - observed.value) for row in candidates]
        hindcasts.append({"target_n": held_out, "observed": observed.value,
                          "observed_radius": observed.uncertainty, "predictions": candidates,
                          "absolute_errors": errors, "best_model": names[int(np.argmin(errors))]})
    errors = np.asarray([e for h in hindcasts for e in h["absolute_errors"]])
    weights = np.asarray([1.0 / (1e-30 + sum(h["absolute_errors"][i] for h in hindcasts)) for i in range(3)])
    estimates = np.asarray([row["estimate"] for row in fits])
    ensemble = float(np.sum(weights * estimates) / np.sum(weights))
    return {"models": names, "records": [asdict(r) for r in records], "fit_range": [records[0].n, records[-1].n],
            "target_n": target_n, "integration_allowance": integration_allowance, "fits": fits,
            "hindcasts": hindcasts, "primary_model": "inverse", "primary_prediction": next(r for r in fits if r["model"] == "inverse"),
            "asymptotic_tails": {r["model"]: {"remaining_to_target": r["remaining_to_target"],
                                                "remaining_to_asymptote": r["remaining_to_asymptote"],
                                                "asymptote": r["asymptote"]} for r in fits},
            "ensemble": {"estimate": ensemble, "interval": [float(np.min(estimates)), float(np.max(estimates))],
                          "model_weights": weights.tolist()}}


def score_observation(estimate: float, interval: Iterable[float], observed: float,
                      observed_interval: Iterable[float] | None = None) -> dict:
    if not _finite(estimate) or not _finite(observed):
        raise ValueError("estimate and observed must be finite")
    interval = list(interval)
    if len(interval) != 2 or any(not _finite(x) for x in interval) or interval[0] > interval[1]:
        raise ValueError("interval must be two finite ordered values")
    observed_interval = list(observed_interval) if observed_interval is not None else None
    if observed_interval is not None and (len(observed_interval) != 2 or any(not _finite(x) for x in observed_interval) or observed_interval[0] > observed_interval[1]):
        raise ValueError("observed_interval must be two finite ordered values")
    inside = interval[0] <= observed <= interval[1]
    status = "inside_prediction_interval" if inside else "outside_prediction_interval"
    if observed_interval is not None and not (observed_interval[0] <= estimate <= observed_interval[1]):
        status = "outside_observed_interval"
    elif observed_interval is not None and inside:
        status = "inside_both_intervals"
    return {"estimate": estimate, "prediction_interval": interval, "observed": observed,
            "observed_interval": observed_interval, "signed_error": observed - estimate,
            "absolute_error": abs(observed - estimate), "status": status}


def _write_status(path: Path, **values) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{key}={value}\n" for key, value in values.items()), encoding="utf-8")


def build_report(cross_path: Path, refinement_path: Path, output: Path, status: Path) -> dict:
    _write_status(status, state="running", pid=os.getpid(), iterations=0, results="loading_tracked_budgets")
    records, source_hash, checks = load_budget_records(cross_path, refinement_path)
    fits = {name: fit_rate_models(rows, integration_allowance=0.0) for name, rows in records.items()}
    sensitivity = {}
    for name, rows in records.items():
        allowance_rows = []
        for allowance in (0.0, 1e-11, 5e-11):
            fit = fit_rate_models(rows, integration_allowance=allowance, require_hindcasts=False)
            allowance_rows.append({"allowance": allowance, "estimate": fit["primary_prediction"]["estimate"],
                                   "remaining_to_target": fit["primary_prediction"]["remaining_to_target"],
                                   "asymptotic_tails": fit["asymptotic_tails"]})
        start_rows = []
        for start in (243, 279):
            fit = fit_rate_models([r for r in rows if r.n >= start], integration_allowance=0.0, require_hindcasts=False)
            start_rows.append({"start_n": start, "estimate": fit["primary_prediction"]["estimate"],
                               "asymptotic_tails": fit["asymptotic_tails"]})
        sensitivity[name] = {"integration_allowance": allowance_rows, "fit_start": start_rows}
    report = {"format": "bressloff-spatial-tail-v2", "model_family": "bressloff_orientation_hypercolumn",
              "source_key": "bressloff-2001", "implementation_status": "tracked integration-inclusive M96 tail diagnostic",
              "public_claim_level": "prospective numerical diagnostic", "rights_status": "generated summary metrics only",
              "calibration_claim_allowed": False, "stability_claim_allowed": False,
              "eigenvalue_computation_performed": False, "target_n": 423, "primary_model": "inverse",
              "primary_prediction_predefined_before_423": True, "parameter_checks": checks,
              "normalized_source_sha256": source_hash, "fits": fits, "sensitivity": sensitivity,
              "limits": ["No N423 mode computation or future result is used.",
                         "Extrapolation is not a proof of convergence, stability, or continuum behavior.",
                         "Radius is the integration-inclusive source budget; model envelopes are diagnostic, not confidence intervals."],
              "scoring_api": "score_observation(estimate, interval, observed, observed_interval=None)",
              "reproducible_cli": "python tools/bressloff_spatial_tail.py --cross-budget reports/bressloff-cross-budget.json --refinement-budget reports/bressloff-refinement-budget.json --output replay/spatial-tail.json --status replay/spatial-tail-status.txt"}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    _write_status(status, state="complete", pid=os.getpid(), iterations=1, results="report_written")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cross-budget", type=Path, default=Path("reports/bressloff-cross-budget.json"))
    parser.add_argument("--refinement-budget", type=Path, default=Path("reports/bressloff-refinement-budget.json"))
    parser.add_argument("--output", type=Path, default=Path("reports/bressloff-spatial-tail.json"))
    parser.add_argument("--status", type=Path, required=True)
    args = parser.parse_args()
    build_report(args.cross_budget, args.refinement_budget, args.output, args.status)


if __name__ == "__main__":
    main()
