"""Blinded, low-memory M96 spatial-rate forecast for N495.

Only four validated scalar JSON reports are read.  No field or vector arrays
are loaded, and the forecast code has no access path for N495 results.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Iterable

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np

MODELS = ("constant", "power_p0.25", "power_p0.5", "power_p0.75",
          "inverse", "power_p1.5", "power_p2")
EXPONENTS = {"power_p0.25": 0.25, "power_p0.5": 0.5,
             "power_p0.75": 0.75, "inverse": 1.0,
             "power_p1.5": 1.5, "power_p2": 2.0}
MODES = ("first", "neighbor")
N_ALL = (243, 279, 315, 351, 387, 423, 459)
INPUT_CONTRACT = {
    "bressloff-cross-budget.json": (15983, "d18af00c5c0f58199ce0fdd15cbab6d68111c007db078a2a0fc2bd83afa9bd21"),
    "bressloff-refinement-budget.json": (10913, "88fdad54e0aad3f648d405452773359a88ea6435d3775fba25cbdeb9ca4bcacb"),
    "bressloff-spatial-holdout.json": (15991, "7575cb28dc0a5767d39141ff2b2ba469102c473ece2c0cc1975dcf400d03c9da"),
    "bressloff-spatial-step-459.json": (8299, "9f2054428819301cddddc8cf93544472714c19ed4a387cff92e00873b7b10624"),
}
FROZEN_CONTROL_TOLERANCE = 2e-18


def lf_bytes(path: Path) -> bytes:
    return path.read_bytes().replace(b"\r\n", b"\n")


def lf_digest(path: Path) -> str:
    return hashlib.sha256(lf_bytes(path)).hexdigest()


def validate_input_contract(path: Path) -> dict:
    if path.name not in INPUT_CONTRACT:
        raise ValueError(f"unexpected input report: {path.name}")
    expected_size, expected_digest = INPUT_CONTRACT[path.name]
    data = lf_bytes(path)
    digest = hashlib.sha256(data).hexdigest()
    if len(data) != expected_size or digest != expected_digest:
        raise ValueError(f"input digest/size mismatch: {path.name}")
    return {"path": f"reports/{path.name}", "lf_bytes": len(data), "lf_sha256": digest}


def design(model: str, ns: np.ndarray) -> np.ndarray:
    if model == "constant":
        return np.ones((len(ns), 1))
    return np.column_stack((np.ones(len(ns)), ns ** -EXPONENTS[model]))


def _validate_rows(rows: Iterable[dict], expected_ns: tuple[int, ...] | None = None) -> list[dict]:
    result = list(rows)
    if expected_ns is not None and tuple(row.get("n") for row in result) != expected_ns:
        raise ValueError("unexpected spatial N sequence")
    for row in result:
        if row.get("m") not in (None, 96):
            raise ValueError("non-M96 row")
        if not isinstance(row.get("n"), int) or row["n"] not in N_ALL:
            raise ValueError("invalid N")
        rate = row.get("rate")
        radius = row.get("radius")
        if not isinstance(rate, (int, float)) or not math.isfinite(float(rate)):
            raise ValueError("rate is not finite")
        if not isinstance(radius, (int, float)) or not math.isfinite(float(radius)) or radius <= 0:
            raise ValueError("radius must be finite and positive")
        field_hash = row.get("field_sha256")
        if not isinstance(field_hash, str) or len(field_hash) != 64:
            raise ValueError("missing field hash")
    return result


def fit_raw(rows: list[dict], model: str, target: int) -> tuple[float, float]:
    ns = np.asarray([row["n"] for row in rows], dtype=float)
    rates = np.asarray([row["rate"] for row in rows], dtype=float)
    radii = np.asarray([row["radius"] for row in rows], dtype=float)
    matrix = design(model, ns)
    weights = 1.0 / radii
    beta = np.linalg.lstsq(matrix * weights[:, None], rates * weights, rcond=None)[0]
    prediction = float(design(model, np.asarray([float(target)]))[0] @ beta)
    return prediction, float(beta[0])


def sensitivity_01_percent(rows: list[dict], model: str, target: int) -> dict:
    baseline_prediction, baseline_limit = fit_raw(rows, model, target)
    changes = []
    for sign in (-1.0, 1.0):
        perturbed = [dict(row, rate=row["rate"] * (1.0 + sign * 0.001)) for row in rows]
        prediction, limit = fit_raw(perturbed, model, target)
        changes.append({"sign": int(sign), "estimate_delta": prediction - baseline_prediction,
                        "model_limit_delta": limit - baseline_limit})
    return {
        "input_rate_fraction": 0.001,
        "interpretation": "simultaneous uniform scaling sensitivity only; not an individual-input bound",
        "max_abs_estimate_delta": max(abs(item["estimate_delta"]) for item in changes),
        "max_abs_model_limit_delta": max(abs(item["model_limit_delta"]) for item in changes),
        "signed": changes,
    }


def fit(rows: list[dict], model: str, target: int) -> dict:
    _validate_rows(rows)
    ns = np.asarray([row["n"] for row in rows], dtype=float)
    rates = np.asarray([row["rate"] for row in rows], dtype=float)
    radii = np.asarray([row["radius"] for row in rows], dtype=float)
    matrix = design(model, ns)
    weights = 1.0 / radii
    beta = np.linalg.lstsq(matrix * weights[:, None], rates * weights, rcond=None)[0]
    influence_beta = np.linalg.pinv(matrix * weights[:, None]) @ np.diag(weights)
    target_row = design(model, np.asarray([float(target)]))[0]
    target_influence = target_row @ influence_beta
    limit_influence = np.array([1.0] + [0.0] * (matrix.shape[1] - 1)) @ influence_beta
    estimate = float(target_row @ beta)
    model_limit = float(beta[0])
    last_rate = float(rates[-1])
    return {
        "model": model,
        "exponent": None if model == "constant" else EXPONENTS[model],
        "coefficients": beta.tolist(),
        "estimate": estimate,
        "model_limit": model_limit,
        "numerical_uncertainty": float(np.sum(np.abs(target_influence) * radii)),
        "model_limit_numerical_uncertainty": float(np.sum(np.abs(limit_influence) * radii)),
        "influence_coefficients": target_influence.tolist(),
        "fit_rmse": float(np.sqrt(np.mean((rates - matrix @ beta) ** 2))),
        "tail_from_N459": estimate - last_rate,
        "tail_to_model_limit": model_limit - estimate,
        "absolute_fractional_N459_to_N495": (estimate - last_rate) / abs(estimate),
        "absolute_fractional_N495_to_model_limit": (model_limit - estimate) / abs(model_limit),
        "relative_tail_denominators": {
            "N459_to_N495": "abs(predicted_N495)",
            "N495_to_model_limit": "abs(model_limit)",
        },
        "sensitivity_0p1_percent": sensitivity_01_percent(rows, model, target),
    }


def _row_from_report(row: dict, n: int) -> dict:
    return {"n": n, "m": row.get("m", 96), "rate": row["rate"],
            "radius": row.get("radius", row.get("uncertainty")),
            "field_sha256": row["field_sha256"]}


def rows_from_reports(cross: dict, refinement: dict, step459: dict) -> dict[str, list[dict]]:
    rows = {mode: [] for mode in MODES}
    for mode in MODES:
        for n in (243, 279, 351, 387):
            rows[mode].append(_row_from_report(cross["rows"][f"{n}-96-{mode}"], n))
        rows[mode].append(_row_from_report(refinement["rows"][f"315-{mode}"], 315))
        for n in (423, 459):
            rows[mode].append(_row_from_report(step459["rows"][f"{n}-{mode}"], n))
        rows[mode].sort(key=lambda row: row["n"])
        _validate_rows(rows[mode], N_ALL)
        field_hashes = {row["field_sha256"] for row in rows[mode]}
        if len(field_hashes) != len(N_ALL):
            raise ValueError("unexpected field-hash structure")
    if rows["first"][-1]["field_sha256"] != rows["neighbor"][-1]["field_sha256"]:
        raise ValueError("first/neighbor N459 field hashes do not match")
    return rows


def load_inputs(repo: Path) -> tuple[dict, dict]:
    report_dir = repo / "reports"
    paths = {name: report_dir / name for name in INPUT_CONTRACT}
    metadata = {name: validate_input_contract(path) for name, path in paths.items()}
    loaded = {name: json.loads(path.read_text(encoding="utf-8")) for name, path in paths.items()}
    expected_formats = {
        "bressloff-cross-budget.json": "bressloff-cross-budget-v1",
        "bressloff-refinement-budget.json": "bressloff-refinement-budget-v1",
        "bressloff-spatial-holdout.json": "bressloff-spatial-holdout-v1",
        "bressloff-spatial-step-459.json": "bressloff-spatial-step-v1",
    }
    for name, expected in expected_formats.items():
        if loaded[name].get("format") != expected:
            raise ValueError(f"unexpected format: {name}")
    return loaded, metadata


def rolling_holdouts(rows: list[dict]) -> dict:
    result = {}
    for target, train_end in ((423, 387), (459, 423)):
        training = [row for row in rows if row["n"] <= train_end]
        observed = next(row for row in rows if row["n"] == target)
        result[f"N{target}"] = {}
        for model in MODELS:
            prediction, _ = fit_raw(training, model, target)
            error = observed["rate"] - prediction
            result[f"N{target}"][model] = {
                "estimate": prediction, "observed": observed["rate"],
                "signed_error": error,
                "relative_abs_error": abs(error) / abs(observed["rate"]),
            }
    return result


def build_report(repo: Path) -> dict:
    loaded, input_metadata = load_inputs(repo)
    rows = rows_from_reports(loaded["bressloff-cross-budget.json"],
                             loaded["bressloff-refinement-budget.json"],
                             loaded["bressloff-spatial-step-459.json"])
    holdout = loaded["bressloff-spatial-holdout.json"]
    control = {}
    forecasts = {}
    for mode in MODES:
        short = rows[mode][:5]
        errors = {}
        for model in MODELS:
            estimate, _ = fit_raw(short, model, 459)
            frozen = float(holdout["modes"][mode]["forecasts"][model]["estimate"])
            errors[model] = estimate - frozen
        max_error = max(abs(value) for value in errors.values())
        if max_error > FROZEN_CONTROL_TOLERANCE:
            raise ValueError(f"N459 frozen control failed: {mode}")
        control[mode] = {
            "fit_ns": [row["n"] for row in short],
            "max_abs_error": max_error,
            "tolerance": FROZEN_CONTROL_TOLERANCE,
            "errors": errors,
        }
        model_fits = {model: fit(rows[mode], model, 495) for model in MODELS}
        estimates = [item["estimate"] for item in model_fits.values()]
        limits = [item["model_limit"] for item in model_fits.values()]
        forecasts[mode] = {
            "points": rows[mode], "models": model_fits,
            "rolling_one_step_holdouts": rolling_holdouts(rows[mode]),
            "model_spread_N495": max(estimates) - min(estimates),
            "model_spread_limit": max(limits) - min(limits),
            "spread_interpretation": "assumed model spread; separate from fixed-weight integration uncertainty",
            "primary_model": "inverse",
        }
    return {
        "format": "bressloff-spatial-forecast-495-v1",
        "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001",
        "implementation_status": "blinded conditional M96 scalar forecast prepared before N495 modal results",
        "public_claim_level": "conditional numerical diagnostic",
        "rights_status": "generated summary metrics only",
        "calibration_claim_allowed": False, "stability_claim_allowed": False,
        "target_n": 495, "m": 96, "models": list(MODELS), "primary_model": "inverse",
        "weighting": "row scaling by 1/radius in least squares; this is inverse-variance weighted squared residual under radius-as-standard-error convention",
        "uncertainty": {
            "integration": "fixed-weight influence sum abs(coefficient)*radius",
            "model_spread": "assumed model spread, reported separately and not folded into integration errors",
            "sensitivity": "exactly +/-0.1% simultaneous uniform rate scaling; not a bound for individual input perturbations",
        },
        "provenance": {
            "inputs": input_metadata, "n_values": list(N_ALL), "all_m96_only": True,
            "field_arrays_loaded": False, "future_data_read": False,
            "forbidden_n495_or_newer_read": False, "lf_normalized_sizes_and_hashes": True,
        },
        "frozen_n459_control": control, "modes": forecasts,
        "limits": [
            "This is a conditional extrapolation, not a continuum or convergence claim.",
            "The forecast is blinded to N495 and newer modal results.",
            "All seven fixed models are retained; rolling errors are diagnostics and do not select a model.",
            "Fixed-weight integration uncertainty and assumed model spread are separate quantities.",
            "No field arrays are loaded or run.",
        ],
        "reproducible_cli": "python tools/bressloff_spatial_forecast_495.py --repo . --output reports/bressloff-spatial-forecast-495.json",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, default=Path("reports/bressloff-spatial-forecast-495.json"))
    args = parser.parse_args()
    report = build_report(args.repo.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                           encoding="utf-8", newline="\n")
    print(json.dumps({"output": str(args.output), "lf_sha256": lf_digest(args.output)}, sort_keys=True))


if __name__ == "__main__":
    main()
