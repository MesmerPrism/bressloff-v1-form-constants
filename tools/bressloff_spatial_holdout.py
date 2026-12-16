"""Score frozen spatial forecasts at a later N without refitting at N423."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"


MODES = ("first", "neighbor")
MODELS = ("constant", "power_p0.25", "power_p0.5", "power_p0.75",
          "inverse", "power_p1.5", "power_p2")
FORECAST_LF_SHA256 = "686b081e854c5790d51caef26caef1eead4a824b832de2509fa75c77d584ffac"
BACKTEST_LF_SHA256 = "7f331694b33600d6ec16082ed4dcde0cdf65e3a47128cf8a91e0f892fda71bee"
REPRODUCIBLE_CLI = ("python tools/bressloff_spatial_holdout.py "
                    "--forecast reports/bressloff-forecast-score.json "
                    "--backtest reports/bressloff-spatial-backtest.json "
                    "--spatial-step-459 reports/bressloff-spatial-step-459.json "
                    "--output reports/bressloff-spatial-holdout.json "
                    "--status Figure38-122/spatial_holdout/status.txt")


def _finite(value):
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def _lf_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _canonical_model(model):
    return "inverse" if model == "power_p1" else model


def _require_finite(row, keys, label):
    if any(not _finite(row.get(key)) for key in keys):
        raise ValueError(f"nonfinite input: {label}")


def load_frozen_inputs(forecast_path: Path, backtest_path: Path) -> dict:
    forecast_bytes = forecast_path.read_bytes()
    backtest_bytes = backtest_path.read_bytes()
    forecast = json.loads(forecast_bytes.decode("utf-8"))
    backtest = json.loads(backtest_bytes.decode("utf-8"))
    forecast_hash = hashlib.sha256(forecast_bytes.replace(b"\r\n", b"\n")).hexdigest()
    backtest_hash = hashlib.sha256(backtest_bytes.replace(b"\r\n", b"\n")).hexdigest()
    if forecast_hash != FORECAST_LF_SHA256 or backtest_hash != BACKTEST_LF_SHA256:
        raise ValueError("frozen forecast input hash changed")
    if forecast.get("format") != "bressloff-forecast-score-v1":
        raise ValueError("unexpected forecast-score schema")
    if backtest.get("format") != "bressloff-spatial-backtest-v1":
        raise ValueError("unexpected spatial-backtest schema")
    for data in (forecast, backtest):
        if data.get("calibration_claim_allowed") is not False or data.get("stability_claim_allowed") is not False:
            raise ValueError("claim metadata is not restrictive")

    forecasts = {}
    for mode in MODES:
        entries = forecast["modes"][mode]["untested_459_predictions"]
        models = {}
        for raw_model, item in entries.items():
            model = _canonical_model(raw_model)
            _require_finite(item, ("estimate", "asymptote"), f"forecast:{mode}:{model}")
            if model in models:
                raise ValueError(f"duplicate frozen forecast model: {mode}:{model}")
            models[model] = {"estimate_459": float(item["estimate"]),
                             "asymptote": float(item["asymptote"]), "source": item.get("source")}
        if set(models) != set(MODELS):
            raise ValueError(f"forecast family mismatch for {mode}")
        back_models = {}
        for item in backtest["modes"][mode]["models"]:
            model = _canonical_model(item["model"])
            if model in back_models:
                if item["model"] != "inverse":
                    continue
            _require_finite(item, ("estimate_423", "estimate_459", "asymptote"), f"backtest:{mode}:{model}")
            back_models[model] = item
        if set(back_models) != set(MODELS):
            raise ValueError(f"backtest family mismatch for {mode}")
        for model in MODELS:
            if models[model]["estimate_459"] != back_models[model]["estimate_459"]:
                raise ValueError(f"frozen N459 forecast changed: {mode}:{model}")
            target_423 = forecast["modes"][mode]["targets"]["423"]["forecasts"].get(model)
            if target_423 is None or target_423["estimate"] != back_models[model]["estimate_423"]:
                raise ValueError(f"frozen N423 forecast changed: {mode}:{model}")
        forecasts[mode] = models

    return {"forecast": forecast, "backtest": backtest, "forecasts": forecasts,
            "forecast_lf_sha256": forecast_hash, "backtest_lf_sha256": backtest_hash}


def _validate_rows(step: dict) -> dict:
    rows = step.get("rows")
    required = {f"{n}-{mode}" for n in (423, 459) for mode in MODES}
    if not isinstance(rows, dict) or set(rows) != required:
        raise ValueError("spatial-step-459 rows must contain exactly four 423/459 mode keys")
    by_n = {}
    for key in sorted(required):
        row = rows[key]
        n, mode = key.split("-", 1)
        n = int(n)
        if not isinstance(row, dict) or row.get("n") != n or row.get("m") != 96:
            raise ValueError(f"n/m mismatch in {key}")
        _require_finite(row, ("rate", "radius"), key)
        if row["radius"] < 0 or not isinstance(row.get("field_sha256"), str) or not row["field_sha256"]:
            raise ValueError(f"invalid rate/radius/field in {key}")
        by_n.setdefault(n, {})[mode] = row
    checks = {"required_rows": True, "m96": True, "finite_rate_and_radius": True,
              "same_field_sha256_within_n": True}
    for n, pair in by_n.items():
        if pair["first"]["field_sha256"] != pair["neighbor"]["field_sha256"]:
            checks["same_field_sha256_within_n"] = False
    if not checks["same_field_sha256_within_n"]:
        raise ValueError("first/neighbor field hash mismatch at one N")
    return {"rows": rows, "checks": checks,
            "field_sha256": {str(n): by_n[n]["first"]["field_sha256"] for n in sorted(by_n)}}


def _sensitivity(loaded, mode, model):
    item = loaded["backtest"]["modes"][mode]["propagated_input_sensitivity"]["full_window"]["N459"].get(model)
    if item is None:
        raise ValueError(f"missing N459 input sensitivity: {mode}:{model}")
    value = item["worst_case"]
    if not _finite(value) or value < 0:
        raise ValueError("invalid N459 propagated input sensitivity")
    return float(value)


def _observed_351(loaded, mode):
    for item in loaded["backtest"]["modes"][mode]["hindcasts"]:
        if item["target_n"] == 351:
            _require_finite(item, ("observed", "observed_radius"), f"hindcast:{mode}:351")
            return float(item["observed"]), float(item["observed_radius"])
    raise ValueError(f"missing observed N351 anchor: {mode}")


def _score_prediction(forecast, observed, radius, input_sensitivity):
    estimate = forecast["estimate_459"]
    asymptote = forecast["asymptote"]
    if not all(_finite(value) for value in (estimate, asymptote, observed, radius, input_sensitivity)):
        raise ValueError("nonfinite holdout score value")
    if radius < 0 or input_sensitivity < 0 or observed == 0:
        raise ValueError("invalid holdout radius or observed rate")
    signed = float(observed - estimate)
    allowance = float(radius + input_sensitivity)
    return {"estimate": estimate, "observed": float(observed), "signed_miss": signed,
            "absolute_miss": abs(signed), "relative_absolute_miss": abs(signed) / abs(observed),
            "observed_radius": float(radius), "input_sensitivity": float(input_sensitivity),
            "compatibility_allowance": allowance,
            "compatible_with_data_radius": bool(abs(signed) <= allowance),
            "asymptote": asymptote, "source": forecast.get("source")}


def _responses(loaded, mode, rows):
    rate351, radius351 = _observed_351(loaded, mode)
    rate423 = float(rows[f"423-{mode}"]["rate"])
    rate459 = float(rows[f"459-{mode}"]["rate"])
    observed_adjacent = rate459 - rate423
    observed_cumulative = rate459 - rate351
    predictions = {}
    for model in MODELS:
        estimate423 = loaded["backtest"]["modes"][mode]["models"]
        match = next(item for item in estimate423 if _canonical_model(item["model"]) == model and
                     (item["model"] == "inverse" or model != "inverse"))
        estimate423 = match["estimate_423"]
        estimate459 = loaded["forecasts"][mode][model]["estimate_459"]
        predicted_adjacent = estimate459 - estimate423
        predicted_cumulative = estimate459 - rate351
        predictions[model] = {
            "predicted_adjacent_423_to_459": predicted_adjacent,
            "observed_minus_predicted_adjacent": observed_adjacent - predicted_adjacent,
            "predicted_cumulative_351_to_459": predicted_cumulative,
            "observed_minus_predicted_cumulative": observed_cumulative - predicted_cumulative,
        }
    return {"observed_anchor_351": rate351, "observed_anchor_351_radius": radius351,
            "observed_adjacent_423_to_459": observed_adjacent,
            "observed_adjacent_radius_sum": rows[f"423-{mode}"]["radius"] + rows[f"459-{mode}"]["radius"],
            "observed_cumulative_351_to_459": observed_cumulative,
            "observed_cumulative_radius_sum": radius351 + rows[f"459-{mode}"]["radius"],
            "predictions": predictions}


def score_holdout(loaded: dict, spatial_step_459: dict) -> dict:
    validated = _validate_rows(spatial_step_459)
    rows = validated["rows"]
    modes = {}
    for mode in MODES:
        scored = {model: _score_prediction(loaded["forecasts"][mode][model],
                                           rows[f"459-{mode}"]["rate"], rows[f"459-{mode}"]["radius"],
                                           _sensitivity(loaded, mode, model))
                  for model in MODELS}
        modes[mode] = {"anchor_423": {"rate": rows[f"423-{mode}"]["rate"],
                                      "radius": rows[f"423-{mode}"]["radius"],
                                      "field_sha256": rows[f"423-{mode}"]["field_sha256"]},
                       "forecasts": scored, "responses": _responses(loaded, mode, rows)}
    return {"format": "bressloff-spatial-holdout-v1",
            "model_family": "bressloff_orientation_hypercolumn", "source_key": "bressloff-2001",
            "implementation_status": "N459 out-of-sample score of frozen 1.21 predictions",
            "public_claim_level": "descriptive numerical diagnostic",
            "rights_status": "generated summary metrics only", "calibration_claim_allowed": False,
            "stability_claim_allowed": False, "scored_target": 459,
            "fit_exclusion": {"excluded_423_from_fitting": True,
                               "description": "all forecasts were frozen before N459; 423 rows are anchors only"},
            "source_hashes_lf": {"forecast": loaded["forecast_lf_sha256"],
                                  "spatial_backtest": loaded["backtest_lf_sha256"]},
            "data_consistency": validated["checks"], "field_sha256_by_n": validated["field_sha256"],
            "modes": modes, "limits": [
                "N459 scoring is a single out-of-sample point comparison, not a confidence interval.",
                "Observed radii and propagated sensitivities define a diagnostic compatibility heuristic only.",
                "Adjacent and cumulative responses share observations and are descriptive, not independent evidence.",
                "No model is refit using N423 or N459 rows."], "reproducible_cli": REPRODUCIBLE_CLI}


def _status(path: Path, **values):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{key}={value}\n" for key, value in values.items()), encoding="utf-8")


def build_report(forecast_path, backtest_path, step_path, output, status):
    _status(status, state="running", pid=os.getpid(), iterations=0, results="loading_frozen_inputs")
    loaded = load_frozen_inputs(forecast_path, backtest_path)
    step = json.loads(step_path.read_text(encoding="utf-8"))
    report = score_holdout(loaded, step)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    _status(status, state="complete", pid=os.getpid(), iterations=1, results="holdout_report_written")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forecast", type=Path, default=Path("reports/bressloff-forecast-score.json"))
    parser.add_argument("--backtest", type=Path, default=Path("reports/bressloff-spatial-backtest.json"))
    parser.add_argument("--spatial-step-459", type=Path, default=Path("reports/bressloff-spatial-step-459.json"))
    parser.add_argument("--output", type=Path, default=Path("reports/bressloff-spatial-holdout.json"))
    parser.add_argument("--status", type=Path, default=Path("Figure38-122/spatial_holdout/status.txt"))
    args = parser.parse_args()
    build_report(args.forecast, args.backtest, args.spatial_step_459, args.output, args.status)


if __name__ == "__main__":
    main()
