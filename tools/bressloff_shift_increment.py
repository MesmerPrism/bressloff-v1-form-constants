"""Analyse the frozen-field translation-form increment from a completed report."""

import argparse
import json
from pathlib import Path

import numpy as np

from bressloff_tail_control import minimum_high_radius
import bressloff_joint as joint


FORMAT = "bressloff-translation-form-v2"
SHIFT_SOURCE = [0.009003755154396532, 0.004017676080134898]
ROUNDING_TOLERANCE = 5e-14
BENCHMARK = 1e-3


def symmetric_real_matrix(value, name, imaginary_tolerance=1e-12):
    array = np.asarray(value, dtype=np.complex128)
    if array.shape != (2, 2):
        raise ValueError(f"{name} must be a 2x2 matrix")
    imag_max = float(np.max(np.abs(array.imag)))
    if imag_max > imaginary_tolerance:
        raise ValueError(f"{name} has a material imaginary component {imag_max:g}")
    real = (array.real + array.real.T) / 2.0
    if not np.all(np.isfinite(real)):
        raise ValueError(f"{name} contains non-finite values")
    return real, imag_max


def _eig(matrix):
    return np.linalg.eigvalsh((matrix + matrix.T) / 2.0)


def generalized_eigenvalues(gram, form):
    gram = (gram + gram.T) / 2.0
    values, vectors = np.linalg.eigh(gram)
    if values.min() <= 0:
        raise ValueError("Gram matrix must be positive definite")
    root = (vectors / np.sqrt(values)) @ vectors.T
    return _eig(root @ ((form + form.T) / 2.0) @ root)


def check_matrix_enclosure(nominal, lower, upper, tolerance=ROUNDING_TOLERANCE):
    nominal = (nominal + nominal.T) / 2.0
    lower = (lower + lower.T) / 2.0
    upper = (upper + upper.T) / 2.0
    lower_gap = nominal - lower
    upper_gap = upper - nominal
    return {
        "lower_psd": bool(_eig(lower_gap).min() >= -tolerance),
        "upper_psd": bool(_eig(upper_gap).min() >= -tolerance),
        "entrywise_bound": bool(np.min(lower_gap) >= -tolerance and np.min(upper_gap) >= -tolerance),
        "lower_gap_min_eigenvalue": float(_eig(lower_gap).min()),
        "upper_gap_min_eigenvalue": float(_eig(upper_gap).min()),
    }


def _matrix(row, key):
    return symmetric_real_matrix(row[key], key)[0]


def _trial(row, name):
    matches = [trial for trial in row.get("rows", []) if trial.get("name") == name]
    if len(matches) != 1:
        raise ValueError(f"row {row.get('n')} must contain exactly one {name} trial")
    return matches[0]


def analyse_row(row, shift_source=SHIFT_SOURCE):
    if not isinstance(row, dict) or not row.get("n") or not row.get("p"):
        raise ValueError("each translation row needs n and p")
    q0 = _trial(row, "q0")
    shifted = _trial(row, "shift_source")
    if not np.allclose(shifted.get("shift"), shift_source, rtol=0, atol=0):
        raise ValueError("shift_source trial does not use the verbatim WIDER shift")
    gram, _ = symmetric_real_matrix(q0["compressed"]["gram"], "Gram")
    shifted_gram, _ = symmetric_real_matrix(shifted["compressed"]["gram"], "shifted Gram")
    if not np.allclose(gram, shifted_gram, rtol=0, atol=2e-12):
        raise ValueError("same-field trials must have the same translation Gram")
    q0_form = _matrix(q0["compressed"], "form")
    shifted_form = _matrix(shifted["compressed"], "form")
    q0_lift = _matrix(q0["lifted"], "form_nominal")
    shifted_lift = _matrix(shifted["lifted"], "form_nominal")
    compressed_delta = shifted_form - q0_form
    lifted_delta = shifted_lift - q0_lift
    q0_lower = _matrix(q0["lifted"], "form_lower")
    q0_upper = _matrix(q0["lifted"], "form_upper")
    shifted_lower = _matrix(shifted["lifted"], "form_lower")
    shifted_upper = _matrix(shifted["lifted"], "form_upper")
    q0_enclosure = check_matrix_enclosure(q0_lift, q0_lower, q0_upper)
    shifted_enclosure = check_matrix_enclosure(shifted_lift, shifted_lower, shifted_upper)
    delta_lower = shifted_lower - q0_upper
    delta_upper = shifted_upper - q0_lower
    delta_lower = (delta_lower + delta_lower.T) / 2.0
    delta_upper = (delta_upper + delta_upper.T) / 2.0
    q = float(row.get("q", 1.0036017573926368))
    schedule_error = float(row.get("schedule_error", 0.0))
    radii = {}
    taus = {}
    for name, shift in (("q0", [0.0, 0.0]), ("shift_source", shift_source)):
        radius = minimum_high_radius(int(row["n"]) // 2, *shift, q, n=int(row["p"]))
        radii[name] = {key: float(value) for key, value in radius.items()}
        taus[name] = float(joint.tail_multiplier(radius["finite_radius"]) + schedule_error)
    stored_tau = float(row["tau"])
    delta_generalized = generalized_eigenvalues(gram, compressed_delta)
    lifted_delta_generalized = generalized_eigenvalues(gram, lifted_delta)
    lower_generalized = generalized_eigenvalues(gram, delta_lower)
    upper_generalized = generalized_eigenvalues(gram, delta_upper)
    all_imag = 0.0
    for trial in (q0, shifted):
        for section in ("compressed", "lifted"):
            for key, value in trial[section].items():
                if isinstance(value, list) and np.asarray(value).shape == (2, 2):
                    all_imag = max(all_imag, symmetric_real_matrix(value, key)[1])
    return {
        "n": int(row["n"]), "p": int(row["p"]), "source": row.get("source"),
        "source_sha256": row.get("source_sha256"), "gram": gram.tolist(),
        "compressed_delta": compressed_delta.tolist(), "lifted_delta": lifted_delta.tolist(),
        "lifted_forms_by_shift": {
            "q0": {"nominal": q0_lift.tolist(), "lower": q0_lower.tolist(), "upper": q0_upper.tolist(),
                   "minimums": [float(_eig(q0_lower).min()), float(_eig(q0_lift).min()), float(_eig(q0_upper).min())]},
            "shift_source": {"nominal": shifted_lift.tolist(), "lower": shifted_lower.tolist(), "upper": shifted_upper.tolist(),
                             "minimums": [float(_eig(shifted_lower).min()), float(_eig(shifted_lift).min()), float(_eig(shifted_upper).min())]},
        },
        "lifted_delta_minus_compressed_delta_max_abs": float(np.max(np.abs(lifted_delta - compressed_delta))),
        "compressed_delta_eigenvalues": _eig(compressed_delta).tolist(),
        "lifted_delta_eigenvalues": _eig(lifted_delta).tolist(),
        "compressed_delta_generalized_eigenvalues": delta_generalized.tolist(),
        "lifted_delta_generalized_eigenvalues": lifted_delta_generalized.tolist(),
        "delta_lower_generalized_eigenvalues": lower_generalized.tolist(),
        "delta_upper_generalized_eigenvalues": upper_generalized.tolist(),
        "whole_span_stiffens": bool(delta_generalized.min() > ROUNDING_TOLERANCE),
        "interval_proves_whole_span_stiffens": bool(lower_generalized.min() >= -ROUNDING_TOLERANCE),
        "delta_lower": delta_lower.tolist(), "delta_upper": delta_upper.tolist(),
        "enclosure_checks": {"q0": q0_enclosure, "shift_source": shifted_enclosure},
        "radius_by_shift": radii, "tau_by_shift": taus, "stored_tau": stored_tau,
        "tau_bound_verified": bool(stored_tau + ROUNDING_TOLERANCE >= max(taus.values())),
        "zero_shift_radius_not_smaller": bool(radii["q0"]["finite_radius"] + ROUNDING_TOLERANCE >= radii["shift_source"]["finite_radius"]),
        "rounding_complex_component_max": all_imag,
        "coarse_0_1_percent_benchmark": {"value": BENCHMARK,
            "label": "non-equivalent scale reference, not a stability threshold",
            "generalized_delta_min_over_benchmark": float(delta_generalized.min() / BENCHMARK)},
    }


def load_translation_report(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("format") != FORMAT:
        raise ValueError(f"input format must be {FORMAT}")
    if not data.get("rows"):
        raise ValueError("input report has no rows")
    for row in data["rows"]:
        _trial(row, "q0")
        _trial(row, "shift_source")
    return data


def build_report(data):
    return {
        "format": "bressloff-shift-increment-v1",
        "model_family": data.get("model_family"), "source_key": data.get("source_key"),
        "implementation_status": "independent report-only translation increment",
        "public_claim_level": "conditional numerical diagnostic",
        "rights_status": data.get("rights_status", "generated summary metrics only"),
        "calibration_claim_allowed": False,
        "input_translation_report_format": data["format"],
        "shift_source": SHIFT_SOURCE,
        "shift_source_units": "native WIDER coordinate; verbatim, never rescaled",
        "units": "finite-cell translation-form units; generalized values are form units per Gram unit",
        "method": "same-field shift_source minus q0 matrices; symmetric 2x2 forms and Loewner remainder enclosures",
        "evidence": "frozen-field translation trial increment only; no field recomputation",
        "rows": [analyse_row(row) for row in data["rows"]],
        "coarse_benchmark_note": "0.1% is shown only as a clearly labeled non-equivalent scale reference, not as a stability criterion",
        "interpretation_limit": "does not determine the sign of the full spectrum and does not establish automatic translation neutrality",
        "exact_next_discriminating_step": "repeat the increment with an aperture-resolved lifted residual and an independently assembled full Jacobian spectral test",
        "reproducible_cli": "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python tools/bressloff_shift_increment.py --input reports/bressloff-translation-form.json --out reports/bressloff-shift-increment.json",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("reports/bressloff-translation-form.json"))
    parser.add_argument("--out", type=Path, default=Path("reports/bressloff-shift-increment.json"))
    args = parser.parse_args()
    report = build_report(load_translation_report(args.input))
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
