"""Scalar N33 inner-radius extension of the conditional translation bound."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

from bressloff_translation_transfer import full_lower_bound, graph_lift_h
from bressloff_translation_relative import coefficient, load_inputs


TRANSFER_PIN = "9D48A082B28DC3AF2F71C19F4CABF0430A713AFAE06B5F6C02AE2E45214CB10F"
TRANSLATION_PIN = "E1CAFF7232C6D4D5535E324A8FAF25503259F5EC4882DE7F13A6EC83AEA2F959"
SCHUR_PIN = "85876C1CCC15E4A23C1F2A69F28EBBE7A8509BA4EB275CE59C43FD40AD5858C7"
PAUSE_FIGURES = ("Figure38-123", "Figure38-124", "Figure38-125")
D = E = 1.0e-8
SCALE = 0.71


def normalized_sha256(path: Path) -> str:
    data = path.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return hashlib.sha256(data).hexdigest().upper()


def check_pause(study_root: Path) -> None:
    for figure in PAUSE_FIGURES:
        marker = study_root / figure / "PAUSE"
        if marker.is_file():
            raise RuntimeError(f"PAUSE marker appeared: {marker}")


def finite_positive(value: float, label: str) -> float:
    value = float(value)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{label} is not finite and positive")
    return value


def evaluate(constants, conversion, a: float, b: float, delta_h: float) -> dict:
    source = coefficient(constants, conversion, a, b, D, E, SCALE)
    g = finite_positive(conversion["g"], "g")
    row = {"a": a, "b": b, "d": D, "E": E, "moment_scale": SCALE,
           "coefficient": source["coefficient"], "rho": source["rho"],
           "weighted_E": source["weighted_E"], "w": constants["w"], "g": g,
           "coefficient_finite_positive": False, "failure": None}
    coefficient_value = source["coefficient"]
    if coefficient_value is None or not math.isfinite(float(coefficient_value)):
        row["failure"] = "relative sufficient coefficient is unavailable/non-finite"
        return row
    row["coefficient_finite_positive"] = float(coefficient_value) > 0.0
    if not row["coefficient_finite_positive"]:
        row["failure"] = "relative sufficient coefficient is non-positive"
        return row
    rho = float(source["rho"])
    if not (0.0 <= rho < 1.0):
        row["failure"] = "graph complement rho is outside [0,1)"
        return row
    h = graph_lift_h(b, float(constants["w"]), float(source["weighted_E"]), rho, g)
    before = full_lower_bound(float(coefficient_value), a, rho, g, h)
    after = full_lower_bound(float(coefficient_value), a, rho, g, h, delta_h)
    row.update({"graph_lift_h": h, "ordinary_lower_before_transfer": before,
                "ordinary_lower_after_transfer": after,
                "transfer_passes": after > 0.0,
                "failure": None if after > 0.0 else "transferred sufficient lower bound is non-positive"})
    return row


def build(args) -> dict:
    check_pause(args.study_root)
    transfer_hash = normalized_sha256(args.transfer_report)
    if transfer_hash != TRANSFER_PIN:
        raise ValueError(f"transfer report pin mismatch: {transfer_hash}")
    translation_hash = normalized_sha256(args.translation_report)
    schur_hash = normalized_sha256(args.schur_report)
    if translation_hash != TRANSLATION_PIN or schur_hash != SCHUR_PIN:
        raise ValueError("N33 generated report pin mismatch")
    transfer = json.loads(args.transfer_report.read_text(encoding="utf-8"))
    if transfer.get("model_family") != "bressloff_orientation_hypercolumn":
        raise ValueError("unexpected model family")
    if transfer.get("solves_run") or transfer.get("production_eigensolve_run"):
        raise ValueError("scalar-only study received solve flags")
    delta_h = finite_positive(transfer["operator_change"]["delta_h_bound"], "delta_h")
    loaded = load_inputs({33: (args.translation_report, args.schur_report)})[0]
    _, _, _, constants, conversion, input_files = loaded
    check_pause(args.study_root)

    fixed = [evaluate(constants, conversion, 0.0023, 0.0105, delta_h),
             evaluate(constants, conversion, 0.0105, 0.016, delta_h)]
    cuts = (0.0023, 0.003, 0.004, 0.006, 0.0105)
    bins = [evaluate(constants, conversion, a, b, delta_h)
            for a, b in zip(cuts, cuts[1:])]
    negative = evaluate(constants, conversion, 0.002, 0.002, delta_h)
    threshold_samples = [evaluate(constants, conversion, a, a, delta_h)
                         for a in (0.002, 0.0023)]
    outer = json.loads(args.transfer_report.read_text(encoding="utf-8"))
    outer_row = next(row for row in outer["rows"] if row["a"] == 0.0105 and row["radius"] == 0.016)
    join = fixed[1]
    return {
        "format": "bressloff-translation-inner-transfer-v1",
        "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001",
        "implementation_status": "conditional scalar inner-radius extension",
        "public_claim_level": "conditional finite-grid arithmetic diagnostic; no stability claim",
        "rights_status": "generated summary metrics only",
        "calibration_claim_allowed": False, "stability_claim_allowed": False,
        "continuum_claim_allowed": False, "release_claim_allowed": False,
        "solves_run": False, "production_eigensolve_run": False, "threads": 1,
        "parameters": {"d": D, "E": E, "moment_scale": SCALE,
                       "absolute_operator_change": delta_h,
                       "source_transfer_report": "pinned generated transfer report"},
        "validity": {"g": conversion["g"], "g_finite_positive": conversion["g"] > 0,
                     "coefficient": "requires finite positive relative sufficient coefficient",
                     "rho_requirement": "0 <= rho < 1"},
        "fixed_intervals": fixed, "bins": bins,
        "negative_control": negative,
        "threshold_samples": {"interpretation": "bracket for equal-radius positivity of this sufficient test only; not a physical threshold",
                              "samples": threshold_samples,
                              "bracketed": (not threshold_samples[0]["transfer_passes"] and
                                             threshold_samples[1]["transfer_passes"])},
        "outer_join": {"interval": [0.0105, 0.016], "inner_recomputed": join,
                       "previous_transfer_row": outer_row,
                       "consistent_after_transfer": abs(join["ordinary_lower_after_transfer"] -
                                                         outer_row["ordinary_lower_after_transfer"]) < 1e-18},
        "input_identity": {"transfer_report_normalized_sha256": transfer_hash,
                           "translation_report_normalized_sha256": translation_hash,
                           "schur_report_normalized_sha256": schur_hash,
                           "relative_loader_inputs": input_files},
        "failure_metadata": {"negative_test": negative["failure"],
                             "calibration": "forbidden", "stability": "forbidden",
                             "continuum": "forbidden", "physical_threshold": "not inferred"},
        "assumptions": [
            "All calculations are scalar N33 arithmetic using the verified relative coefficient and transfer bound.",
            "No arrays, solves, eigensolves, calibration, or stability inference are performed.",
            "The outer [0.0105, 0.016] interval is joined by recomputing its endpoint pair and comparing the pinned transfer row.",
            "The threshold samples bracket only positivity of this sufficient test at b=0.0105.",
        ],
        "reproducible_cli": "python tools/bressloff_translation_inner_transfer.py --study-root . --transfer-report reports/bressloff-translation-transfer.json --translation-report reports/bressloff-translation-33.json --schur-report reports/bressloff-schur-33.json --out reports/bressloff-translation-inner-transfer.json",
    }


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--study-root", type=Path, required=True)
    parser.add_argument("--transfer-report", type=Path, required=True)
    parser.add_argument("--translation-report", type=Path, required=True)
    parser.add_argument("--schur-report", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    result = build(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": "written", "out": str(args.out),
                      "fixed": len(result["fixed_intervals"]), "bins": len(result["bins"])}))


if __name__ == "__main__":
    main()
