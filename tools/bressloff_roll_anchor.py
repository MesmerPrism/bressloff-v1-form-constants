"""Refine the finite-grid negative-product paired roll crossing."""
import argparse
import importlib
import json
import os
import sys
from pathlib import Path

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

from scipy.optimize import brentq


def _check_pause(pause_paths):
    if len(pause_paths) != 3:
        raise ValueError("supply exactly three --pause paths")
    if any(path.exists() for path in pause_paths):
        raise RuntimeError("PAUSE marker present")


def _exchange(repo_tools):
    repo_tools = Path(repo_tools).resolve()
    if not (repo_tools / "bressloff_exchange.py").exists():
        raise RuntimeError("run from the project repository root")
    sys.path.insert(0, str(repo_tools))
    return importlib.import_module("bressloff_exchange")


def _estimate(exchange, n, m, pause_paths):
    _check_pause(pause_paths)
    roll = exchange.Roll("even", n, m, "finite")
    bias = 0.01
    key = "paired_rate"
    original = exchange.crossing(roll, bias)
    _check_pause(pause_paths)
    e_original = float(original["excess"])

    # The broad source bracket is retained, but its signs are recorded explicitly.
    broad = (0.0001, 0.001)
    broad_signs = [float(roll.evaluate(bias, e)[key]) for e in broad]

    def rate(e):
        _check_pause(pause_paths)
        return float(roll.evaluate(bias, float(e))[key])

    tight_half_width = 1.0e-10
    tight = (e_original - tight_half_width, e_original + tight_half_width)
    tight_signs = [rate(e) for e in tight]
    if not tight_signs[0] * tight_signs[1] < 0.0:
        raise ArithmeticError("tight bracket has no opposite rate signs")
    refined = float(brentq(rate, tight[0], tight[1], xtol=5.0e-15, rtol=4.0 * 2.220446049250313e-16))
    row = roll.evaluate(bias, refined)
    narrow_half_width = 5.0e-13
    narrow = (refined - narrow_half_width, refined + narrow_half_width)
    narrow_signs = [rate(e) for e in narrow]
    if not narrow_signs[0] * narrow_signs[1] < 0.0:
        raise ArithmeticError("narrow bracket has no opposite rate signs")

    roots = {}
    for xtol in (2.0e-12, 1.0e-13, 1.0e-14, 5.0e-15):
        _check_pause(pause_paths)
        roots[format(xtol, ".0e")] = float(brentq(rate, broad[0], broad[1], xtol=xtol,
                                                    rtol=4.0 * 2.220446049250313e-16))

    h = 1.0e-8
    rp, rm = rate(refined + h), rate(refined - h)
    ap = float(roll.evaluate(bias, refined + h)["amplitude"])
    am = float(roll.evaluate(bias, refined - h)["amplitude"])
    rate_slope = (rp - rm) / (2.0 * h)
    amplitude_slope = (ap - am) / (2.0 * h)
    original_to_refined = abs(refined - e_original)
    tight_root_spread = max(roots["5e-15"], roots["1e-14"]) - min(roots["5e-15"], roots["1e-14"])
    rate_sensitivity = abs(rate_slope)
    signed_x0 = -abs(float(row["amplitude"]))
    signed_original_x0 = -abs(float(original["amplitude"]))
    signed_x0_slope = -abs(float(amplitude_slope))
    return {
        "n": n, "m": m, "bias": bias, "branch": "negative-product paired roll",
        "refined": {"e0": refined, "x0_abs": abs(float(row["amplitude"])), "x0_signed": signed_x0},
        "original_exchange_crossing": {"e0": e_original, "x0_abs": abs(float(original["amplitude"])),
                                        "x0_signed": signed_original_x0,
                                        "paired_rate": float(original[key])},
        "delta_from_original": {"e0": refined - e_original,
                                "x0_abs": abs(float(row["amplitude"])) - abs(float(original["amplitude"])),
                                "x0_signed": signed_x0 - signed_original_x0},
        "brackets": {"broad": list(broad), "broad_rate_signs": broad_signs,
                     "tight": list(tight), "tight_rate_signs": tight_signs,
                     "narrow_centered_at_refined": list(narrow), "narrow_rate_signs": narrow_signs},
        "root_by_xtol": roots,
        "uncertainty_diagnostics": {
            "original_to_refined_scale": float(original_to_refined),
            "tight_root_spread_xtol_le_1e-14": float(tight_root_spread),
            "eigensolver_rate_scale": abs(float(row[key])),
            "eigensolver_scale_divided_by_sensitivity": abs(float(row[key])) / rate_sensitivity,
            "translation_scale_divided_by_sensitivity": float(row["translation_residual"]) / rate_sensitivity,
            "interpretation": "empirical scales only; not rigorous error bounds",
        },
        "local_sensitivity": {"step": h, "paired_rate_per_excess": float(rate_slope),
                              "x0_abs_per_excess": abs(float(amplitude_slope)),
                              "x0_signed_per_excess": signed_x0_slope,
                              "rate_plus": rp, "rate_minus": rm},
        "evidence": {"stationary_residual": float(row["residual"]),
                     "translation_residual": float(row["translation_residual"]),
                     "paired_rate_at_refined": float(row[key]),
                     "other_rate": float(row["other_rate"]),
                     "transverse_rate": float(row["transverse_rate"])},
    }


def build_report(repo_tools, pause_paths):
    exchange = _exchange(repo_tools)
    cases = [_estimate(exchange, 19, 48, pause_paths), _estimate(exchange, 25, 48, pause_paths),
             _estimate(exchange, 19, 96, pause_paths)]
    return {
        "format": "bressloff-roll-anchor-v1", "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001", "implementation_status": "generated finite-grid roll crossing diagnostic",
        "public_claim_level": "numerical uncertainty diagnostic only", "rights_status": "generated summary metrics only",
        "calibration_claim_allowed": False, "prediction_claim_allowed": False, "stability_claim_allowed": False,
        "normalization": "repository bressloff_exchange normalization; x0_abs is the roll amplitude and x0_signed is its negative phase-gauge value",
        "bias": 0.01, "excess": "mu/mu_c - 1", "method": "stationary 1D roll; paired j=1 rate; no three-wave continuation",
        "solver": {"crossing_xtol": 2.0e-12, "refined_xtol": 5.0e-15,
                   "threads": 1, "claim": "reported scales are observed diagnostics, not proofs"},
        "reproducible_cli": "python tools/bressloff_roll_anchor.py --repo-tools tools --pause Figure38-123/PAUSE --pause Figure38-124/PAUSE --pause Figure38-125/PAUSE --out reports/bressloff-roll-anchor.json",
        "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-tools", type=Path, required=True)
    parser.add_argument("--pause", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = build_report(args.repo_tools, args.pause)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
