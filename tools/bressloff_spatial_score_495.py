#!/usr/bin/env python3
"""Score the frozen 14-scalar Bressloff N495 spatial forecast against accepted modes."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

FROZEN_SHA256 = "06e7769c503293d7ed549873f36a703adaaa512aff05245aebf0ac44126e02f4"
FORMAT = "bressloff-spatial-score-495-v1"
FORECAST_FORMAT = "bressloff-spatial-forecast-495-v1"
ACTUAL_FORMAT = "bressloff-spatial-modes-495-v1"
MODES = ("first", "neighbor")
MODELS = (
    "constant", "power_p0.25", "power_p0.5", "power_p0.75",
    "inverse", "power_p1.5", "power_p2",
)
N_VALUES = (243, 279, 315, 351, 387, 423, 459)
EXACT_Q = 1.0036017573926368
EXACT_MU = 0.9953930048807454
EXACT_SHIFT = (0.009003755154396532, 0.004017676080134898)
EXACT_APERTURE_NODES = 4698
EXACT_P = 1485


def _finite(value: Any, label: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be finite numeric")
    try:
        result = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{label} must be finite numeric") from None
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite numeric")
    return result


def _nonnegative(value: Any, label: str) -> float:
    result = _finite(value, label)
    if result < 0:
        raise ValueError(f"{label} must be non-negative")
    return result


def normalized_bytes(document: dict[str, Any]) -> bytes:
    try:
        return (json.dumps(document, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    except (TypeError, ValueError) as exc:
        raise ValueError(f"document is not JSON-normalizable: {exc}") from None


def normalized_sha256(document: dict[str, Any]) -> str:
    return hashlib.sha256(normalized_bytes(document)).hexdigest()


def _freeze_payload(forecast: dict[str, Any]) -> dict[str, Any]:
    return {
        name: {
            model_name: [model[key] for key in (
                "estimate", "model_limit", "numerical_uncertainty",
                "model_limit_numerical_uncertainty",
            )]
            for model_name, model in mode["models"].items()
        }
        for name, mode in forecast["modes"].items()
    }


def freeze_sha256(forecast: dict[str, Any]) -> str:
    try:
        raw = json.dumps(_freeze_payload(forecast), sort_keys=True, indent=2, allow_nan=False) + "\n"
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"forecast freeze payload is malformed: {exc}") from None
    return hashlib.sha256(raw.encode()).hexdigest()


def validate_forecast(forecast: dict[str, Any], *, expected_hash: str = FROZEN_SHA256) -> None:
    if not isinstance(forecast, dict) or forecast.get("format") != FORECAST_FORMAT:
        raise ValueError("forecast format is missing or malformed")
    for key, value in (("model_family", "bressloff_orientation_hypercolumn"),
                       ("source_key", "bressloff-2001"),
                       ("implementation_status", "blinded conditional M96 scalar forecast prepared before N495 modal results"),
                       ("public_claim_level", "conditional numerical diagnostic"),
                       ("rights_status", "generated summary metrics only"),
                       ("target_n", 495), ("m", 96)):
        if forecast.get(key) != value:
            raise ValueError(f"forecast {key} mismatch")
    if forecast.get("models") != list(MODELS) or forecast.get("primary_model") != "inverse":
        raise ValueError("forecast models or primary model mismatch")
    provenance = forecast.get("provenance")
    if not isinstance(provenance, dict) or provenance.get("future_data_read") is not False \
            or provenance.get("forbidden_n495_or_newer_read") is not False:
        raise ValueError("forecast future-data provenance is unsafe")
    modes = forecast.get("modes")
    if not isinstance(modes, dict) or set(modes) != set(MODES):
        raise ValueError("forecast modes are missing or malformed")
    for mode_name in MODES:
        mode = modes[mode_name]
        if not isinstance(mode, dict) or mode.get("primary_model") != "inverse":
            raise ValueError(f"forecast {mode_name} metadata is malformed")
        points = mode.get("points")
        if not isinstance(points, list) or [point.get("n") for point in points] != list(N_VALUES):
            raise ValueError(f"forecast {mode_name} points are malformed")
        if any(point.get("m") != 96 for point in points):
            raise ValueError(f"forecast {mode_name} point m mismatch")
        models = mode.get("models")
        if not isinstance(models, dict) or set(models) != set(MODELS):
            raise ValueError(f"forecast {mode_name} models are missing or malformed")
        for model_name in MODELS:
            model = models[model_name]
            if model.get("model") != model_name:
                raise ValueError(f"forecast model label mismatch: {mode_name}/{model_name}")
            for key in ("estimate", "model_limit", "numerical_uncertainty",
                        "model_limit_numerical_uncertainty"):
                value = _finite(model.get(key), f"forecast {mode_name}/{model_name}/{key}")
                if key.endswith("uncertainty") and value < 0:
                    raise ValueError(f"forecast {mode_name}/{model_name}/{key} is negative")
            sensitivity = model.get("sensitivity_0p1_percent")
            if not isinstance(sensitivity, dict) or _finite(
                    sensitivity.get("input_rate_fraction"), "forecast sensitivity") != 0.001:
                raise ValueError(f"forecast {mode_name}/{model_name} sensitivity is malformed")
            expected_estimate_delta = abs(float(model["estimate"])) * 0.001
            expected_limit_delta = abs(float(model["model_limit"])) * 0.001
            if not math.isclose(_finite(sensitivity.get("max_abs_estimate_delta"), "forecast sensitivity"),
                                expected_estimate_delta, rel_tol=1e-10, abs_tol=1e-30):
                raise ValueError(f"forecast {mode_name}/{model_name} sensitivity equation mismatch")
            if not math.isclose(_finite(sensitivity.get("max_abs_model_limit_delta"), "forecast sensitivity"),
                                expected_limit_delta, rel_tol=1e-10, abs_tol=1e-30):
                raise ValueError(f"forecast {mode_name}/{model_name} sensitivity equation mismatch")
            signed = sensitivity.get("signed")
            if not isinstance(signed, list) or len(signed) != 2:
                raise ValueError(f"forecast {mode_name}/{model_name} signed sensitivity is malformed")
            for item, sign in zip(signed, (-1, 1)):
                if item.get("sign") != sign or not math.isclose(
                        float(item.get("estimate_delta")), -sign * expected_estimate_delta,
                        rel_tol=1e-10, abs_tol=1e-30) or not math.isclose(
                        float(item.get("model_limit_delta")), -sign * expected_limit_delta,
                        rel_tol=1e-10, abs_tol=1e-30):
                    raise ValueError(f"forecast {mode_name}/{model_name} signed sensitivity equation mismatch")
    actual_hash = freeze_sha256(forecast)
    if actual_hash != expected_hash:
        raise ValueError(f"forecast freeze hash mismatch: {actual_hash}")


def _actual_mode(mode: dict[str, Any], name: str) -> tuple[float, float]:
    required = {
        "format": ACTUAL_FORMAT,
        "aggregate_version": "bressloff-spatial-modes-495-aggregate-v1",
        "mode_schema": "step124-first-neighbor-v1",
        "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001",
        "public_claim_level": "conditional numerical diagnostic",
        "rights_status": "generated summary metrics only",
        "status": "converged", "output_written": True,
        "n": 495, "m": 96, "p": EXACT_P, "q": EXACT_Q, "mu": EXACT_MU,
        "bias": 0.01, "shift": list(EXACT_SHIFT),
        "aperture_nodes": EXACT_APERTURE_NODES,
        "response_grid": "3N", "field_provenance_grid": "5N",
        "target_residual": 1e-11,
    }
    if not isinstance(mode, dict) or any(mode.get(key) != value for key, value in required.items()):
        raise ValueError(f"actual {name} metadata is missing or mismatched")
    expected_role = "first" if name == "first" else "neighbor"
    if mode.get("phase") != expected_role or mode.get("kind") != expected_role:
        raise ValueError(f"actual {name} role metadata mismatch")
    flags = mode.get("false_claim_flags")
    if not isinstance(flags, dict) or flags.get("calibration_claim_allowed") is not False \
            or flags.get("stability_claim_allowed") is not False:
        raise ValueError(f"actual {name} false-claim flags are unsafe")
    if not isinstance(mode.get("implementation_status"), str) \
            or not mode["implementation_status"].startswith("N495 M96 "):
        raise ValueError(f"actual {name} implementation metadata is malformed")
    input_meta = mode.get("input")
    if (not isinstance(input_meta, dict) or input_meta.get("shape") != [495, 495, 96]
            or input_meta.get("dtype") != "float64"
            or not isinstance(input_meta.get("sha256"), str)
            or len(input_meta["sha256"]) != 64):
        raise ValueError(f"actual {name} field provenance is malformed")
    warm_meta = mode.get("warm_start")
    if (not isinstance(warm_meta, dict) or warm_meta.get("shape") != [459, 459, 96]
            or warm_meta.get("source_n") != 459
            or not isinstance(warm_meta.get("sha256"), str)
            or len(warm_meta["sha256"]) != 64):
        raise ValueError(f"actual {name} warm-start provenance is malformed")
    pair = mode.get("eigenpair")
    if not isinstance(pair, dict):
        raise ValueError(f"actual {name} eigenpair is missing")
    rate = _finite(pair.get("shifted_rate"), f"actual {name} signed rate")
    if not isinstance(pair.get("vector_sha256"), str) or len(pair["vector_sha256"]) != 64:
        raise ValueError(f"actual {name} vector provenance is malformed")
    if abs(_finite(pair.get("vector_norm"), f"actual {name} vector norm") - 1.0) > 1e-10:
        raise ValueError(f"actual {name} vector normalization failed")
    check = pair.get("independent_check")
    if not isinstance(check, dict):
        raise ValueError(f"actual {name} independent check is missing")
    physical = _nonnegative(check.get("physical_residual"), f"actual {name} physical residual")
    metric = _nonnegative(check.get("metric_residual"), f"actual {name} metric residual")
    if not physical < 1e-11 or not metric < 1e-11:
        raise ValueError(f"actual {name} independent residual must be strictly below 1e-11")
    if name == "first":
        if not _nonnegative(pair.get("eigen_residual"), f"actual {name} eigen residual") < 1e-11:
            raise ValueError(f"actual {name} eigen residual exceeds target")
    else:
        for key in ("projected_residual", "original_full_unprojected_residual"):
            if not _nonnegative(pair.get(key), f"actual {name} {key}") < 1e-11:
                raise ValueError(f"actual {name} {key} exceeds target")
        if not _nonnegative(pair.get("d_weighted_orthogonality"), f"actual {name} deflation") < 1e-10:
            raise ValueError(f"actual {name} deflation check failed")
    uncertainty = metric
    return rate, uncertainty


def validate_actual(actual: dict[str, Any]) -> None:
    required = {
        "format": ACTUAL_FORMAT,
        "aggregate_version": "bressloff-spatial-modes-495-aggregate-v1",
        "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001", "status": "assembled", "n": 495, "m": 96,
        "implementation_status": "assembled verified N495 spatial modes",
        "public_claim_level": "conditional numerical diagnostic",
        "rights_status": "generated summary metrics only",
        "calibration_claim_allowed": False, "stability_claim_allowed": False,
    }
    if not isinstance(actual, dict) or any(actual.get(key) != value for key, value in required.items()):
        raise ValueError("actual mode report metadata is missing, malformed, or unsafe")
    field_hashes = []
    first_vector_hash = None
    for mode_name in MODES:
        field_hashes.append((actual.get(mode_name, {}).get("input") or {}).get("sha256"))
        _actual_mode(actual.get(mode_name), mode_name)
        if mode_name == "first":
            first_vector_hash = actual[mode_name]["eigenpair"]["vector_sha256"]
    if field_hashes[0] != field_hashes[1]:
        raise ValueError("actual modes are not bound to the same field")
    saved = (actual["neighbor"].get("saved_mode") or {}).get("sha256")
    if saved != first_vector_hash:
        raise ValueError("actual neighbor saved-mode SHA does not match first mode")


def score_documents(forecast: dict[str, Any], actual: dict[str, Any], *,
                    expected_freeze_hash: str = FROZEN_SHA256) -> dict[str, Any]:
    validate_forecast(forecast, expected_hash=expected_freeze_hash)
    validate_actual(actual)
    scored: dict[str, Any] = {}
    limits: dict[str, Any] = {}
    sensitivity: dict[str, Any] = {}
    for mode_name in MODES:
        measured_rate, measurement_uncertainty = _actual_mode(actual[mode_name], mode_name)
        scored[mode_name] = {"actual_signed_rate": measured_rate,
                             "measurement_numerical_uncertainty": measurement_uncertainty,
                             "models": {}}
        limits[mode_name] = {}
        sensitivity[mode_name] = {}
        for model_name in MODELS:
            model = forecast["modes"][mode_name]["models"][model_name]
            estimate = float(model["estimate"])
            forecast_uncertainty = float(model["numerical_uncertainty"])
            error = measured_rate - estimate
            combined = measurement_uncertainty + forecast_uncertainty
            zero_actual_denominator = measured_rate == 0.0
            relative_error = None if zero_actual_denominator else abs(error) / abs(measured_rate)
            sensitivity_data = dict(model["sensitivity_0p1_percent"])
            sensitivity_data["separate_from_numerical_uncertainty"] = True
            sensitivity_data["absolute_error_over_0p1_percent_estimate_sensitivity"] = (
                abs(error) / sensitivity_data["max_abs_estimate_delta"]
            )
            scored[mode_name]["models"][model_name] = {
                "model": model_name, "primary": model_name == "inverse",
                "prediction": estimate, "actual_signed_rate": measured_rate,
                "signed_error": error, "absolute_error": abs(error),
                "forecast_numerical_uncertainty": forecast_uncertainty,
                "measurement_numerical_uncertainty": measurement_uncertainty,
                "combined_numerical_uncertainty": combined,
                "within_combined_numerical_uncertainty": abs(error) <= combined,
                "normalized_signed_error": error / combined if combined else None,
                "relative_abs_error_to_actual": relative_error,
                "relative_error_le_0p1_percent_of_actual": (
                    False if zero_actual_denominator else relative_error <= 0.001
                ),
                "zero_actual_denominator_guard": zero_actual_denominator,
                "uncertainty_aware_distinguishable": abs(error) > combined,
            }
            limits[mode_name][model_name] = {
                "model_limit": float(model["model_limit"]),
                "model_limit_numerical_uncertainty": float(model["model_limit_numerical_uncertainty"]),
                "model_dependence_only": True,
                "not_scored_as_N495_measurement": True,
            }
            sensitivity[mode_name][model_name] = sensitivity_data
    within = [row["within_combined_numerical_uncertainty"]
              for mode in scored.values() for row in mode["models"].values()]
    return {
        "format": FORMAT, "model_family": forecast["model_family"],
        "source_key": forecast["source_key"],
        "implementation_status": "scored accepted N495 spatial mode report against frozen forecast",
        "public_claim_level": "conditional numerical diagnostic",
        "rights_status": "generated summary metrics only", "target_n": 495, "m": 96,
        "calibration_claim_allowed": False, "stability_claim_allowed": False,
        "status": "scored", "primary_model": "inverse",
        "claim_scope": "14 scalar signed-rate diagnostics only; no leading, continuum, stability, or calibration claim",
        "modes": scored, "limits": limits, "sensitivity_0p1_percent": sensitivity,
        "summary": {"prediction_count": len(within), "within_combined_uncertainty_count": sum(within),
                    "all_within_combined_uncertainty": all(within)},
        "provenance": {
            "forecast_freeze_sha256": freeze_sha256(forecast),
            "normalized_report_hashes": {"forecast": normalized_sha256(forecast),
                                         "actual": normalized_sha256(actual)},
            "uncertainty_rule": "additive measurement residual plus forecast numerical uncertainty",
            "sensitivity_rule": "uniform +/-0.1% rate scaling retained separately",
        },
        "reproducible_cli": "python tools/bressloff_spatial_score_495.py --forecast reports/bressloff-spatial-forecast-495.json --actual reports/bressloff-spatial-modes-495.json --out reports/bressloff-spatial-score-495.json",
    }


def _read_json(path: Path) -> dict[str, Any]:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read JSON {path}: {exc}") from None
    if not isinstance(document, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return document


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forecast", type=Path, required=True)
    parser.add_argument("--actual", type=Path, required=True,
                        help="accepted bressloff-spatial-modes-495 aggregate report")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    result = score_documents(_read_json(args.forecast), _read_json(args.actual))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(normalized_bytes(result))
    print(json.dumps({"status": "scored", "out": args.out.as_posix(),
                      "prediction_count": result["summary"]["prediction_count"]}))


if __name__ == "__main__":
    main()
