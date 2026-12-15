"""Bound the corrected 243/279 field change without a second solve."""
import argparse
import json
import os
import tempfile
from pathlib import Path

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np
from scipy.signal import resample

from bressloff_angular_correct import run_alternative
from bressloff_angular_defect import ARCHIVE_SHA256, SOURCE_SHA256, axial_interpolate, load_fields


def rms(value):
    return float(np.sqrt(np.mean(np.asarray(value) ** 2)))


def spatial_resample(value, target_n):
    return resample(resample(value, target_n, axis=0), target_n, axis=1)


def interpolation_measurement(field):
    lifted = axial_interpolate(field, 96)
    return lifted, {
        "source_field_label": "corrected stationary field, m=48",
        "interpolated_field_label": "same field, axial 48→96 real-Nyquist interpolation",
        "source_shape": list(field.shape),
        "interpolated_shape": list(lifted.shape),
        "coarse_recovery_rms": rms(lifted[..., ::2] - field),
        "coarse_recovery_max": float(np.max(np.abs(lifted[..., ::2] - field))),
        "interpolated_field_rms": rms(lifted),
        "nyquist_rule": "old real Nyquist coefficient split equally into +N/2 and -N/2",
    }


def triangle_bounds(a243, a279, correction243, correction279, target_n=279):
    resampled = spatial_resample(a243, target_n)
    base_delta = a279 - resampled
    base_rms = rms(base_delta)
    source_rms = rms(a243)
    target_rms = rms(a279)
    resampled_rms = rms(resampled)
    isometry_factor = resampled_rms / source_rms if source_rms else 1.0
    # Fourier resampling is an L2 isometry in the normalized RMS convention;
    # the observed factor is retained as a check, not substituted in the bound.
    correction_budget = correction243 + correction279
    numerator_lower = max(0.0, base_rms - correction_budget)
    numerator_upper = base_rms + correction_budget
    denominator_lower = max(0.0, target_rms - correction279)
    denominator_upper = target_rms + correction279
    return {
        "comparison_label": "corrected stationary point at N=279 minus Fourier-resampled corrected stationary point at N=243",
        "baseline_label": "48-angle archived fields after separate real-Nyquist 48→96 interpolation",
        "fourier_resample": "periodic spatial N243→N279 on both axes, scipy.signal.resample",
        "base_delta_rms": base_rms,
        "source_243_interpolated_rms": source_rms,
        "target_279_interpolated_rms": target_rms,
        "resampled_243_rms": resampled_rms,
        "observed_resample_rms_ratio": isometry_factor,
        "isometry_used": "Parseval/L2 isometry for the band-limited Fourier resample; ratio recorded as an audit check",
        "correction_243_rms": correction243,
        "correction_279_rms": correction279,
        "correction_triangle_budget_rms": correction_budget,
        "numerator_lower_rms": numerator_lower,
        "numerator_upper_rms": numerator_upper,
        "denominator_lower_rms": denominator_lower,
        "denominator_upper_rms": denominator_upper,
        "normalized_field_rms_change_lower": numerator_lower / denominator_upper if denominator_upper else 0.0,
        "normalized_field_rms_change_upper": numerator_upper / denominator_lower if denominator_lower else float("inf"),
        "inequality": "max(0,B-C243-C279)/(||A279||+C279) <= ||X279-R(X243)||/||X279|| <= (B+C243+C279)/(||A279||-C279)",
    }


def check_correction(row, n, meta):
    expected = dict(n=n, m=96, p=3*n, q=meta["q"], mu=meta["mu"], bias=.01,
                    aperture_nodes=meta["schedule"]["nodes"], source_sha256=meta["sha256"],
                    archive_sha256=ARCHIVE_SHA256, solver="alternative",
                    status="converged_to_tolerance", stationary_solve_performed=True)
    for key, value in expected.items():
        if row.get(key) != value:
            raise ValueError(f"N{n} inconsistent {key}")
    delta = row["mismatch_relative_to_interpolated"]["rms"]
    if not (0 <= row["fresh_map_validation"]["max"] <= 1e-12
            and np.isfinite(delta) and delta >= 0):
        raise ValueError(f"N{n} invalid residual or correction norm")


def build_report(source, correct_report, n243_result=None):
    with tempfile.TemporaryDirectory(prefix="bressloff-angular-pair-") as temp:
        fields = load_fields(source, Path(temp))
        u243, meta243 = fields[243]
        u279, meta279 = fields[279]
        a243, interp243 = interpolation_measurement(u243)
        a279, interp279 = interpolation_measurement(u279)
        n243 = (json.loads(Path(n243_result).read_bytes()) if n243_result else
                run_alternative(source, n=243, steps=4, tolerance=1e-12, max_calls=60))
        n279 = json.loads(Path(correct_report).read_bytes())
        check_correction(n243, 243, meta243)
        check_correction(n279, 279, meta279)
        if (meta243["q"], meta243["mu"]) != (meta279["q"], meta279["mu"]):
            raise ValueError("N243/N279 metadata q or mu differ")
        bounds = triangle_bounds(
            a243, a279,
            n243["mismatch_relative_to_interpolated"]["rms"],
            n279["mismatch_relative_to_interpolated"]["rms"],
        )
        return {
            "format": "bressloff-angular-pair-v1",
            "model_family": "bressloff_orientation_hypercolumn",
            "source_key": "bressloff-2001",
            "implementation_status": "bounded comparison of two corrected 96-orientation fields",
            "public_claim_level": "conditional numerical diagnostic",
            "rights_status": "generated summary metrics only",
            "calibration_claim_allowed": False,
            "stationary_solve_performed": True,
            "stability_claim_allowed": False,
            "archive_sha256": ARCHIVE_SHA256,
            "source_field_sha256": SOURCE_SHA256,
            "field_metadata_labels": {
                "n243": {"key": meta243["key"], "source": meta243["source"], "n": meta243["n"], "m": meta243["m"], "p": meta243["p"], "schedule_nodes": meta243["schedule"]["nodes"]},
                "n279": {"key": meta279["key"], "source": meta279["source"], "n": meta279["n"], "m": meta279["m"], "p": meta279["p"], "schedule_nodes": meta279["schedule"]["nodes"]},
            },
            "shared_q": meta243["q"],
            "shared_mu": meta243["mu"],
            "interpolations": {"n243": interp243, "n279": interp279},
            "n243_alternative": n243,
            "n279_final_evidence": {
                "n": n279["n"], "q": n279["q"], "mu": n279["mu"],
                "status": n279["status"], "fresh_map_validation": n279["fresh_map_validation"],
                "correction_norm": n279["mismatch_relative_to_interpolated"],
                "source_sha256": n279["source_sha256"],
                "archived_residual": n279["archived_residual"],
            },
            "triangle_bounds": bounds,
            "criterion_0_1_percent": {
                "checked": True,
                "both_converged": True,
                "bound_percent": [100.0 * bounds["normalized_field_rms_change_lower"], 100.0 * bounds["normalized_field_rms_change_upper"]],
                "below_threshold": bounds["normalized_field_rms_change_upper"] < 0.001,
                "comparison": "0.1% criterion is reported only because both bounded corrections converged",
            },
            "unresolved_limit": "These finite N=243/N=279 bounds do not prove infinite convergence or a continuum limit; no stability inference is made.",
            "next_discriminating_step": "Repeat the same hash-checked bound at a further independently archived spatial cutoff, without treating it as an infinite-convergence proof.",
            "replay": "python tools/bressloff_angular_pair.py --fields Figure38-wider-fields.zip --correct-report reports/bressloff-angular-correct.json --out replay/angular-pair.json",
        }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--fields", type=Path, required=True)
    cli.add_argument("--correct-report", type=Path, required=True)
    cli.add_argument("--n243-result", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    result = build_report(args.fields, args.correct_report, args.n243_result)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes((json.dumps(result, indent=2, allow_nan=False) + "\n").encode())
