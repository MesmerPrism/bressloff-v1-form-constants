"""Score frozen spatial-tail forecasts without treating them as confidence bands."""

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
UNTESTED_TARGETS = [459]
MODEL_ORDER = ("constant", "power_p0.25", "power_p0.5", "power_p0.75",
               "inverse", "power_p1.5", "power_p2")
BACKTEST_DIGEST = "7a14f56604352c647d8fe212074bc3cdd2291fc9a4394439aa929828c5c2bb81"
TAIL_DIGEST = "e91389f8a36f975b53318e7c29886f8fe3ba9f757e6ba39ad14ca256f696efb9"
REPRODUCIBLE_CLI = ("python tools/bressloff_forecast_score.py "
                    "--backtest reports/bressloff-spatial-backtest.json "
                    "--tail-report reports/bressloff-spatial-tail.json "
                    "--spatial-step reports/bressloff-spatial-step.json "
                    "--output reports/bressloff-forecast-score.json "
                    "--status Figure38-121/forecast_score/status.txt")


def _finite(value):
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def _canonical_model(model, exponent=None):
    if model == "inverse" or model == "power_p1" or (model == "power" and exponent == 1.0):
        return "inverse"
    if model == "power" and exponent is not None:
        return f"power_p{float(exponent):g}"
    return model


def _require_finite(row, keys, label):
    if any(not _finite(row.get(key)) for key in keys):
        raise ValueError(f"nonfinite forecast/source value: {label}")


def _digest_backtest(data):
    obj = {}
    for mode in MODES:
        obj[mode] = [{key: item[key] for key in ("model", "estimate_423", "estimate_459", "asymptote")}
                     for item in data["modes"][mode]["models"]]
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(payload).hexdigest()


def _digest_tail(data):
    obj = {}
    for mode in MODES:
        fit = data["fits"][mode]
        obj[mode] = {
            "primary": {key: fit["primary_prediction"][key]
                        for key in ("model", "estimate", "asymptote", "remaining_to_target")},
            "fits": [{key: item[key] for key in ("model", "exponent", "estimate", "asymptote", "remaining_to_target")}
                     for item in fit["fits"]],
        }
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(payload).hexdigest()


def _forecast_record(item, source, model=None):
    model = model or _canonical_model(item.get("model"), item.get("exponent"))
    required = ("estimate_423", "estimate_459", "asymptote")
    _require_finite(item, required, f"{source}:{model}")
    return {"model": model, "estimate_423": float(item["estimate_423"]),
            "estimate_459": float(item["estimate_459"]), "asymptote": float(item["asymptote"]),
            "source": source}


def load_forecast_sources(backtest_path: Path, tail_path: Path) -> dict:
    backtest = json.loads(backtest_path.read_text(encoding="utf-8"))
    tail = json.loads(tail_path.read_text(encoding="utf-8"))
    if backtest.get("format") != "bressloff-spatial-backtest-v1":
        raise ValueError("unexpected spatial-backtest schema")
    if tail.get("format") != "bressloff-spatial-tail-v2":
        raise ValueError("unexpected spatial-tail schema")
    if not backtest.get("calibration_claim_allowed") is False or not backtest.get("stability_claim_allowed") is False:
        raise ValueError("claim metadata is not restrictive")
    if not tail.get("calibration_claim_allowed") is False or not tail.get("stability_claim_allowed") is False:
        raise ValueError("tail claim metadata is not restrictive")
    backtest_digest = _digest_backtest(backtest)
    tail_digest = _digest_tail(tail)
    if backtest_digest != BACKTEST_DIGEST or tail_digest != TAIL_DIGEST:
        raise ValueError("frozen forecast numeric digest changed")

    forecasts = {}
    tail_forecasts = {}
    for mode in MODES:
        forecasts[mode] = {}
        for item in backtest["modes"][mode]["models"]:
            record = _forecast_record(item, "spatial_backtest")
            # The explicit inverse entry is the single p=1 vote.
            if record["model"] not in forecasts[mode] or item.get("model") == "inverse":
                forecasts[mode][record["model"]] = record
        tail_forecasts[mode] = {}
        tail_fit = tail["fits"][mode]
        for item in tail_fit["fits"]:
            model = _canonical_model(item.get("model"), item.get("exponent"))
            record = {"model": model, "estimate_423": float(item["estimate"]),
                      "estimate_459": float(item["estimate"]), "asymptote": float(item["asymptote"]),
                      "source": "spatial_tail"}
            _require_finite(record, ("estimate_423", "estimate_459", "asymptote"), f"tail:{mode}:{model}")
            tail_forecasts[mode][model] = record
            if model in forecasts[mode]:
                existing = forecasts[mode][model]
                if any(existing[key] != record[key] for key in ("estimate_423", "asymptote")):
                    raise ValueError(f"tail/backtest forecast mismatch: {mode}:{model}")
                existing["source"] = "spatial_backtest+spatial_tail"

    return {"forecasts": forecasts, "tail_forecasts": tail_forecasts,
            "backtest": backtest, "tail": tail,
            "backtest_digest": backtest_digest, "tail_digest": tail_digest}


def _sensitivity(loaded, mode, target, model):
    data = loaded["backtest"]["modes"][mode]["propagated_input_sensitivity"]
    if target in (351, 387):
        section = data["hindcasts"][f"N{target}"]
    else:
        section = data["full_window"][f"N{target}"]
    item = section.get(model)
    if item is None and model == "inverse":
        item = section.get("power_p1")
    if item is None:
        raise ValueError(f"missing input sensitivity: {mode}:{target}:{model}")
    value = item["worst_case"]
    if not _finite(value) or value < 0:
        raise ValueError("invalid propagated input sensitivity")
    return float(value)


def _score_one(forecast, observed, observed_radius, input_sensitivity, estimate=None):
    estimate = forecast["estimate_423"] if estimate is None else estimate
    asymptote = forecast["asymptote"]
    if not all(_finite(value) for value in (estimate, asymptote, observed, observed_radius, input_sensitivity)):
        raise ValueError("forecast and observation must be finite")
    if observed_radius < 0 or input_sensitivity < 0:
        raise ValueError("radii must be nonnegative")
    signed = float(observed - estimate)
    if observed == 0:
        raise ValueError("observed rate must be nonzero")
    return {"estimate": float(estimate), "observed": float(observed), "signed_miss": signed,
            "absolute_miss": abs(signed), "relative_absolute_miss": abs(signed) / abs(observed),
            "observed_radius": float(observed_radius), "input_sensitivity": input_sensitivity,
            "compatibility_allowance": float(observed_radius + input_sensitivity),
            "compatible_with_data_radius": bool(abs(signed) <= observed_radius + input_sensitivity),
            "asymptote": asymptote, "source": forecast["source"]}


def _summary(forecasts, scored):
    names = list(forecasts)
    compatible = [name for name in names if scored[name]["compatible_with_data_radius"]]
    values = [scored[name]["estimate"] for name in names]
    compatible_values = [scored[name]["estimate"] for name in compatible]
    limits = [scored[name]["asymptote"] for name in compatible]
    return {"models_scored": names, "compatible_models": compatible,
            "spread_all": {"min": min(values), "max": max(values), "width": max(values) - min(values)},
            "spread_compatible": ({"min": min(compatible_values), "max": max(compatible_values),
                                    "width": max(compatible_values) - min(compatible_values)}
                                   if compatible_values else None),
            "finite_limit_inference": {"models": compatible, "min": min(limits) if limits else None,
                                        "max": max(limits) if limits else None,
                                        "spread": max(limits) - min(limits) if limits else None}}


def score_observations(loaded: dict, spatial_step: dict) -> dict:
    rows = spatial_step.get("rows")
    if not isinstance(rows, dict):
        raise ValueError("spatial-step report requires rows dict")
    results = {"first": {"targets": {}}, "neighbor": {"targets": {}}
               }
    for mode in MODES:
        back_mode = loaded["backtest"]["modes"][mode]
        for hindcast in back_mode["hindcasts"]:
            target = int(hindcast["target_n"])
            observed = hindcast["observed"]
            observed_radius = hindcast["observed_radius"]
            scored = {}
            for prediction in hindcast["predictions"]:
                model = _canonical_model(prediction["model"])
                if model not in loaded["forecasts"][mode] or model in scored:
                    continue
                forecast = loaded["forecasts"][mode][model]
                scored[model] = _score_one(forecast, observed, observed_radius,
                                           _sensitivity(loaded, mode, target, model),
                                           estimate=prediction["estimate"])
            results[mode]["targets"][str(target)] = {"observed": observed,
                "observed_radius": observed_radius, "forecasts": scored,
                "summary": _summary(loaded["forecasts"][mode], scored)}
        for key in (f"423-{mode}",):
            row = rows.get(key)
            if not isinstance(row, dict):
                raise ValueError(f"missing spatial-step row: {key}")
            _require_finite(row, ("rate", "radius"), key)
            if row["radius"] < 0:
                raise ValueError(f"invalid spatial-step radius: {key}")
            scored = {}
            for model, forecast in loaded["forecasts"][mode].items():
                scored[model] = _score_one(forecast, row["rate"], row["radius"],
                                           _sensitivity(loaded, mode, 423, model))
            results[mode]["targets"]["423"] = {"observed": row["rate"],
                "observed_radius": row["radius"], "forecasts": scored,
                "summary": _summary(loaded["forecasts"][mode], scored)}
        results[mode]["untested_459_predictions"] = {
            model: {"estimate": forecast["estimate_459"], "asymptote": forecast["asymptote"],
                    "source": forecast["source"]}
            for model, forecast in loaded["forecasts"][mode].items()}
    return {"format": "bressloff-forecast-score-v1", "model_family": "bressloff_orientation_hypercolumn",
            "source_key": "bressloff-2001", "implementation_status": "retrospective scoring with N423 input",
            "public_claim_level": "descriptive point comparison", "rights_status": "generated summary metrics only",
            "calibration_claim_allowed": False, "stability_claim_allowed": False,
            "heuristic_forecasts_not_confidence_bands": True, "shared_observations": True,
            "compatibility_definition": "finite asymptote and absolute signed miss <= observed radius + fixed-weight propagated input sensitivity",
            "excluded_duplicate_vote": "power p=1 is represented once as inverse",
            "forecast_digests": {"spatial_backtest": loaded["backtest_digest"], "spatial_tail": loaded["tail_digest"]},
            "modes": results, "untested_targets": UNTESTED_TARGETS,
            "limits": ["N423 is scored only from the supplied spatial-step rows.",
                       "Compatibility is a radius heuristic, not a confidence or prediction interval.",
                       "Shared observations make model comparisons descriptive rather than independent evidence.",
                       "459 predictions remain prospective and untested."],
            "reproducible_cli": REPRODUCIBLE_CLI}


def _status(path: Path, **values):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{key}={value}\n" for key, value in values.items()), encoding="utf-8")


def build_report(backtest_path, tail_path, spatial_step_path, output, status):
    _status(status, state="running", pid=os.getpid(), iterations=0, results="loading_frozen_forecasts")
    loaded = load_forecast_sources(backtest_path, tail_path)
    step = json.loads(spatial_step_path.read_text(encoding="utf-8"))
    report = score_observations(loaded, step)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    _status(status, state="complete", pid=os.getpid(), iterations=1, results="forecast_score_written")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backtest", type=Path, default=Path("reports/bressloff-spatial-backtest.json"))
    parser.add_argument("--tail-report", type=Path, default=Path("reports/bressloff-spatial-tail.json"))
    parser.add_argument("--spatial-step", type=Path, default=Path("reports/bressloff-spatial-step.json"))
    parser.add_argument("--output", type=Path, default=Path("reports/bressloff-forecast-score.json"))
    parser.add_argument("--status", type=Path, default=Path("Figure38-121/forecast_score/status.txt"))
    args = parser.parse_args()
    build_report(args.backtest, args.tail_report, args.spatial_step, args.output, args.status)


if __name__ == "__main__":
    main()
