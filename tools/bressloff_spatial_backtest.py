"""Retrospective leave-future-out tests for the pre-423 M96 spatial tail."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np


N_VALUES = (243, 279, 315, 351, 387)
POWER_EXPONENTS = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
PARAMETERS = {"q": 1.0036017573926368, "mu": 0.9953930048807454, "bias": 0.01,
              "shift": [0.009003755154396532, 0.004017676080134898]}
REPRODUCIBLE_CLI = ("$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:PYTHONPATH='tools'; python tools/bressloff_spatial_backtest.py "
                    "--cross-budget reports/bressloff-cross-budget.json "
                    "--refinement-budget reports/bressloff-refinement-budget.json "
                    "--tail-report reports/bressloff-spatial-tail.json "
                    "--output reports/bressloff-spatial-backtest.json "
                    "--status Figure38-121/spatial_backtest/status.txt")


@dataclass(frozen=True)
class RatePoint:
    n: int
    mode: str
    value: float
    radius: float


def _finite(value: object) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def _design(kind: str, n: np.ndarray, exponent: float = 1.0) -> np.ndarray:
    if kind == "constant":
        return np.ones((n.size, 1))
    return np.column_stack((np.ones(n.size), n ** (-exponent)))


def _fit(points: list[RatePoint], kind: str, exponent: float = 1.0) -> dict:
    n = np.asarray([p.n for p in points], dtype=float)
    y = np.asarray([p.value for p in points], dtype=float)
    sigma = np.maximum(np.asarray([p.radius for p in points], dtype=float), 1e-15)
    design = _design(kind, n, exponent)
    weights = 1.0 / sigma
    beta = np.linalg.lstsq(design * weights[:, None], y * weights, rcond=None)[0]
    residual = y - design @ beta
    asymptote = float(beta[0])
    estimate_423 = float((_design(kind, np.asarray([423.0]), exponent) @ beta)[0])
    estimate_459 = float((_design(kind, np.asarray([459.0]), exponent) @ beta)[0])
    return {"model": kind if kind == "constant" else f"power_p{exponent:g}",
            "family": kind, "exponent": None if kind == "constant" else exponent,
            "plausible_exponent_range": list(POWER_EXPONENTS) if kind == "power" else None,
            "coefficients": beta.tolist(), "asymptote": asymptote,
            "estimate_423": estimate_423, "estimate_459": estimate_459,
            "tail_387_to_423": estimate_423 - points[-1].value,
            "tail_423_to_asymptote": asymptote - estimate_423,
            "tail_387_to_459": estimate_459 - points[-1].value,
            "tail_459_to_asymptote": asymptote - estimate_459,
            "fit_rmse": float(np.sqrt(np.mean(residual * residual))),
            "fit_max_abs_residual": float(np.max(np.abs(residual)))}


def _prediction_at(fit: dict, n: int) -> float:
    design = _design("constant" if fit["family"] == "constant" else "power",
                     np.asarray([float(n)]), fit["exponent"] or 1.0)
    return float((design @ np.asarray(fit["coefficients"]))[0])


def _sensitivity_entry(points: list[RatePoint], fit: dict, n: int | None = None,
                       asymptote: bool = False) -> dict:
    values = np.asarray([p.value for p in points], dtype=float)
    radii = np.asarray([p.radius for p in points], dtype=float)
    ns = np.asarray([p.n for p in points], dtype=float)
    exponent = fit["exponent"] or 1.0
    design = _design("constant" if fit["family"] == "constant" else "power", ns, exponent)
    weights = 1.0 / np.maximum(radii, 1e-15)
    influence_beta = np.linalg.pinv(design * weights[:, None]) @ np.diag(weights)
    row = np.asarray([[1.0, 0.0] if asymptote and design.shape[1] == 2 else
                      [1.0] if asymptote else
                      _design("constant" if fit["family"] == "constant" else "power",
                              np.asarray([float(n)]), exponent)[0]])
    influence = (row @ influence_beta)[0]
    nominal = float(influence @ values)
    endpoint_deltas = [float(influence @ (values + np.asarray(signs) * radii) - nominal)
                       for signs in itertools.product((-1.0, 1.0), repeat=len(values))]
    endpoint = max(abs(delta) for delta in endpoint_deltas)
    return {"worst_case": float(np.sum(np.abs(influence) * radii)),
            "signed_endpoint_worst_case": float(endpoint),
            "signed_endpoint_deltas": endpoint_deltas,
            "influence_coefficients": influence.tolist()}


def _sensitivity_report(points: list[RatePoint], fits: list[dict]) -> dict:
    full_window = {"N423": {}, "N459": {}, "asymptote": {}}
    for fit in fits:
        name = fit["model"]
        full_window["N423"][name] = _sensitivity_entry(points, fit, n=423)
        full_window["N459"][name] = _sensitivity_entry(points, fit, n=459)
        full_window["asymptote"][name] = _sensitivity_entry(points, fit, asymptote=True)
    hindcasts = {"N351": {}, "N387": {}}
    for target in (351, 387):
        training = [p for p in points if p.n < target]
        for fit in _fits(training):
            hindcasts[f"N{target}"][fit["model"]] = _sensitivity_entry(training, fit, n=target)
    return {"full_window": full_window, "hindcasts": hindcasts,
            "method": "fixed-weight weighted-pseudoinverse influence sum abs(coef)*radius",
            "endpoint_check": "independent signed y+radius and y-radius evaluations"}


def _fits(points: list[RatePoint]) -> list[dict]:
    fits = [_fit(points, "constant")]
    fits.extend(_fit(points, "power", exponent) for exponent in POWER_EXPONENTS)
    fits.append(_fit(points, "power", 1.0))
    fits[-1]["model"] = "inverse"
    return fits


def _selected_rows(cross: dict, refinement: dict) -> dict[str, dict]:
    rows = {}
    for key, row in cross["rows"].items():
        bits = key.split("-")
        if len(bits) == 3 and bits[1] == "96" and int(bits[0]) in {243, 279, 351, 387}:
            rows[key] = row
    for key in ("315-first", "315-neighbor"):
        rows[key] = refinement["rows"][key]
    return rows


def load_evidence(cross_path: Path, refinement_path: Path, tail_path: Path):
    cross = json.loads(cross_path.read_text(encoding="utf-8"))
    refinement = json.loads(refinement_path.read_text(encoding="utf-8"))
    frozen = json.loads(tail_path.read_text(encoding="utf-8"))
    for data in (cross, refinement):
        for key in ("q", "mu", "bias"):
            if not _finite(data.get(key)) or not math.isclose(float(data[key]), PARAMETERS[key], abs_tol=1e-14, rel_tol=0.0):
                raise ValueError(f"parameter mismatch: {key}")
        if data.get("shift") != PARAMETERS["shift"]:
            raise ValueError("shift mismatch")
    rows = _selected_rows(cross, refinement)
    series = {"first": [], "neighbor": []}
    fields = {}
    for key, row in rows.items():
        bits = key.split("-")
        n = int(bits[0])
        mode = bits[-1]
        if row.get("m") != 96 or n not in N_VALUES or mode not in series:
            raise ValueError(f"invalid selected row {key}")
        if not all(_finite(row.get(k)) for k in ("rate", "radius", "residual")) or row["radius"] <= 0 or row["residual"] < 0:
            raise ValueError(f"invalid numeric budget row {key}")
        field = row.get("field_sha256")
        if not isinstance(field, str) or not field:
            raise ValueError(f"missing field hash {key}")
        fields.setdefault(n, field)
        if fields[n] != field:
            raise ValueError(f"modes do not use same field at N={n}")
        series[mode].append(RatePoint(n, mode, float(row["rate"]), float(row["radius"])))
    for mode in series:
        series[mode].sort(key=lambda p: p.n)
        if [p.n for p in series[mode]] != list(N_VALUES):
            raise ValueError("selected evidence is not the five required N values")
    canonical = {"parameters": PARAMETERS, "rows": {k: rows[k] for k in sorted(rows)}}
    source_hash = hashlib.sha256(json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    frozen_predictions = {}
    for mode in series:
        primary = frozen["fits"][mode]["primary_prediction"]
        if primary["model"] != "inverse" or frozen.get("target_n") != 423:
            raise ValueError("frozen 1.20 primary prediction guard failed")
        frozen_predictions[mode] = {"estimate_423": primary["estimate"], "interval": primary["interval"],
                                    "remaining_to_target": primary["remaining_to_target"]}
    return series, frozen_predictions, {"m": 96, "n": list(N_VALUES), "n_spacing": 36,
                                        "source_sha256": source_hash, "future_data_read": False,
                                        "field_hashes": fields,
                                        "angular_confounds_available_at": [243, 279]}


def backtest_series(points: Iterable[RatePoint]) -> dict:
    points = sorted(list(points), key=lambda p: p.n)
    if [p.n for p in points] != list(N_VALUES):
        raise ValueError("backtest requires all five equally spaced N values")
    models = _fits(points)
    hindcasts = []
    for target in (351, 387):
        training = [p for p in points if p.n < target]
        observed = next(p for p in points if p.n == target)
        if len(training) < 3:
            raise ValueError("nested hindcast requires three smaller training points")
        candidates = _fits(training)
        predictions = []
        for c in candidates:
            estimate = _prediction_at(c, target)
            error = abs(estimate - observed.value)
            predictions.append({"model": c["model"], "estimate": estimate,
                                "absolute_error": error,
                                "relative_error": error / abs(observed.value)})
        hindcasts.append({"target_n": target, "training_n": [p.n for p in training],
                          "observed": observed.value, "observed_radius": observed.radius,
                          "predictions": predictions})
    max_error = max(x["absolute_error"] for h in hindcasts for x in h["predictions"])
    max_relative = max(x["relative_error"] for h in hindcasts for x in h["predictions"])
    errors = {}
    for model in [m["model"] for m in models]:
        errors[model] = [x["relative_error"] for h in hindcasts for x in h["predictions"] if x["model"] == model]
    power_errors = [v for name, values in errors.items() if name.startswith("power_p") for v in values]
    inverse_errors = errors["inverse"]
    radius = max(p.radius for p in points)
    return {"models": models, "hindcasts": hindcasts,
            "numerical_input_sensitivity": {"max_radius": radius, "median_radius": float(np.median([p.radius for p in points])),
                                              "max_relative_radius": radius / min(abs(p.value) for p in points)},
            "extrapolation_model_error": {"max_hindcast_absolute_error": max_error,
                                           "max_hindcast_relative_error": max_relative,
                                           "all_models_within_0_1_percent": max_relative <= 0.001},
            "hindcast_error_summary": {
                "constant_max_relative_error": max(errors["constant"]),
                "constant_max_relative_error_percent": 100.0 * max(errors["constant"]),
                "inverse_max_relative_error": max(inverse_errors),
                "inverse_max_relative_error_percent": 100.0 * max(inverse_errors),
                "inverse_min_relative_error_percent": 100.0 * min(inverse_errors),
                "power_range_min_relative_error_percent": 100.0 * min(power_errors),
                "power_range_max_relative_error_percent": 100.0 * max(power_errors),
                "power_range_max_relative_error": max(power_errors),
                "worst_case_source": "constant_baseline"},
            "propagated_input_sensitivity": _sensitivity_report(points, models),
            "identifiability": {"estimate_423_spread": max(m["estimate_423"] for m in models) - min(m["estimate_423"] for m in models),
                                 "estimate_459_spread": max(m["estimate_459"] for m in models) - min(m["estimate_459"] for m in models),
                                 "primary_model": "inverse", "identified": False}}


def score_prediction(estimate: float, interval: Iterable[float], observed: float) -> dict:
    if not _finite(estimate) or not _finite(observed):
        raise ValueError("estimate and observed must be finite")
    interval = list(interval)
    if len(interval) != 2 or any(not _finite(x) for x in interval) or interval[0] > interval[1]:
        raise ValueError("interval must contain two ordered finite values")
    return {"estimate": estimate, "interval": interval, "observed": observed,
            "signed_error": observed - estimate, "absolute_error": abs(observed - estimate),
            "inside_interval": interval[0] <= observed <= interval[1]}


def _status(path: Path, **values):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{k}={v}\n" for k, v in values.items()), encoding="utf-8")


def build_report(cross_path: Path, refinement_path: Path, tail_path: Path, output: Path, status: Path) -> dict:
    _status(status, state="running", pid=os.getpid(), iterations=0, results="loading_pre423_evidence")
    series, frozen, metadata = load_evidence(cross_path, refinement_path, tail_path)
    results = {mode: backtest_series(points) for mode, points in series.items()}
    angular = {}
    cross = json.loads(cross_path.read_text(encoding="utf-8"))
    for mode in ("first", "neighbor"):
        differences = []
        for n in (243, 279):
            m96 = cross["rows"][f"{n}-96-{mode}"]["rate"]
            m120 = cross["rows"][f"{n}-120-{mode}"]["rate"]
            differences.append({"n": n, "relative_difference": abs(m120 - m96) / abs(m96)})
        angular[mode] = {"available_comparisons": differences, "confounding_status": "separate angular input sensitivity; not used in spatial fit"}
    report = {"format": "bressloff-spatial-backtest-v1", "model_family": "bressloff_orientation_hypercolumn",
              "source_key": "bressloff-2001", "implementation_status": "retrospective pre-423 M96 leave-future-out backtest",
              "public_claim_level": "conditional numerical diagnostic", "rights_status": "generated summary metrics only",
              "calibration_claim_allowed": False, "stability_claim_allowed": False,
              "target_n": 423, "next_projection_n": 459, "metadata": metadata,
              "frozen_1_20_predictions": frozen, "modes": results, "angular_confounding": angular,
              "limits": ["Only N<=387 evidence and frozen 1.20 predictions are used.",
                         "No N423 measurement, mode solve, or future result is read.",
                         "Leave-future-out performance cannot identify the true asymptotic law.",
                         "Angular comparisons exist only at N243 and N279 and are not spatial evidence."],
              "reproducible_cli": REPRODUCIBLE_CLI}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    _status(status, state="complete", pid=os.getpid(), iterations=1, results="report_written")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cross-budget", type=Path, default=Path("reports/bressloff-cross-budget.json"))
    parser.add_argument("--refinement-budget", type=Path, default=Path("reports/bressloff-refinement-budget.json"))
    parser.add_argument("--tail-report", type=Path, default=Path("reports/bressloff-spatial-tail.json"))
    parser.add_argument("--output", type=Path, default=Path("reports/bressloff-spatial-backtest.json"))
    parser.add_argument("--status", type=Path, default=Path("Figure38-121/spatial_backtest/status.txt"))
    args = parser.parse_args()
    build_report(args.cross_budget, args.refinement_budget, args.tail_report, args.output, args.status)


if __name__ == "__main__":
    main()
