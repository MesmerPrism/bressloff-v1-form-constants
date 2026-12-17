"""Conditional scalar transfer bound from the accepted field to Newton polish."""

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np


N = 33
M = 96
MU = 0.9953930048807454
BIAS = 0.01
FIELD_SHA256 = "b669eca76121b7f040fb23489553a571900d0b25243d2ed6285930f1387a9b6a"
PAUSE_FIGURES = ("Figure38-123", "Figure38-124", "Figure38-125")
FIXED_RADII = (0.0105, 0.012, 0.014, 0.015, 0.016)
EXPECTED_INPUT_HASHES = {
    "translation_report": "E1CAFF7232C6D4D5535E324A8FAF25503259F5EC4882DE7F13A6EC83AEA2F959",
    "relative_report": "E9C5645CE34EF6C24377B4B37F0F1EEB119A5C696756F1BE09F55D7363C13C87",
    "alignment_report": "30C68C4AF9811BDFAFCCFD24895A2F204F992125F08B2E13CD22D7AA23664AFA",
    "polished_report": "86B366579AD84CD6A607DC864289DC944446446655E0C380DE1488A19FC65044",
}


def check_pause(study_root):
    root = Path(study_root)
    for figure in PAUSE_FIGURES:
        marker = root / figure / "PAUSE"
        if marker.is_file():
            raise RuntimeError(f"PAUSE marker appeared: {marker}")


def normalized_sha256(path):
    data = Path(path).read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return hashlib.sha256(data).hexdigest().upper()


def binary_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def slope_lipschitz(bias):
    return 4.0 / (3.0 * math.sqrt(3.0) * (1.0 - bias * bias))


def interpolation_constant(n, fractional_shifts):
    """Maximum absolute 1-D Dirichlet row sum for the requested shifts."""
    half = n // 2
    best = 0.0
    for fraction in fractional_shifts:
        total = 0.0
        for j in range(-half, half + 1):
            x = 2.0 * math.pi * (fraction - j) / n
            weight = 1.0 if abs(math.sin(x / 2.0)) < 1e-15 else math.sin(n * x / 2.0) / (n * math.sin(x / 2.0))
            total += abs(weight)
        best = max(best, total)
    return best


def h_change_bound(delta_s, kappa, s_original, s_polished, mu=MU):
    return float(delta_s * (1.0 + mu * kappa * (s_original + s_polished)))


def interval_pairs(cuts):
    """Nested radial intervals, then the remaining disjoint bins."""
    return [(cuts[0], b) for b in cuts] + list(zip(cuts[1:], cuts[2:]))


def graph_lift_h(b, w, weighted_e, rho, g):
    if not (0 <= rho < 1 and g > 0) or not all(
            math.isfinite(x) and x >= 0 for x in (b, w, weighted_e, g)):
        raise ValueError("invalid graph lift or complement")
    return float(b * w + b * weighted_e / ((1.0 - rho) * math.sqrt(g)))


def full_lower_bound(coefficient, radius, rho, g, h, delta_h=0.0):
    base = min(radius * radius * coefficient, (1.0 - rho) * g)
    return float(base / (1.0 + h) ** 2 - delta_h)


def local_operator_bound(repo_tools):
    """Bound K by local row-l1 plus the positive WIDER weight mass."""
    tools = Path(repo_tools).resolve()
    sys.path.insert(0, str(tools))
    try:
        from bressloff_angular_defect import physical_local
    finally:
        sys.path.pop(0)
    local = np.asarray(physical_local(M), dtype=float)
    local_l1 = float(np.max(np.sum(np.abs(local), axis=1)))
    wider_positive_mass = 0.2  # 0.1 * integral mass 2; subset/cutoff can only reduce it.
    return local_l1 + wider_positive_mass, local_l1, wider_positive_mass


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def report(args):
    check_pause(args.study_root)
    field_path = Path(args.field)
    polish_path = Path(args.polished_report)
    relative_path = Path(args.relative_report)
    alignment_path = Path(args.alignment_report)
    translation_path = Path(args.translation_report)
    input_paths = {"translation_report": translation_path,
                   "relative_report": relative_path,
                   "alignment_report": alignment_path,
                   "polished_report": polish_path}
    input_hashes = {key: normalized_sha256(path) for key, path in input_paths.items()}
    if input_hashes != EXPECTED_INPUT_HASHES:
        raise ValueError(f"LF-normalized input hash mismatch: {input_hashes}")
    polish = load_json(polish_path)
    relative = load_json(relative_path)
    alignment = load_json(alignment_path)
    check_pause(args.study_root)

    if polish.get("model_family") != "bressloff_orientation_hypercolumn" or relative.get("model_family") != "bressloff_orientation_hypercolumn":
        raise ValueError("unexpected model family")
    if relative.get("source_key") != "bressloff-2001" or alignment.get("source_key") != "bressloff-2001":
        raise ValueError("unexpected source key")
    if not isinstance(polish.get("corrections"), list) or len(polish["corrections"]) != 1:
        raise ValueError("expected exactly one polished correction")
    if not relative.get("production_report") or not alignment.get("assumptions"):
        raise ValueError("upstream bound assumptions are absent")

    field_digest = binary_sha256(field_path)
    if field_digest != FIELD_SHA256 or field_digest != polish["source"]["sha256"]:
        raise ValueError("field digest mismatch")
    field = np.load(field_path, allow_pickle=False)
    if field.shape != (N, N, M) or field.dtype != np.float64 or not np.isfinite(field).all():
        raise ValueError("field must be finite real float64 N33/M96 data")
    partner = np.roll(field[::-1, ::-1], (1, 1), axis=(0, 1))
    exact_even = bool(np.array_equal(field, partner))
    if not exact_even:
        raise ValueError("source field is not exactly inversion-even")

    step_max = float(polish["corrections"][0]["step_max"])
    interpolation_1d = interpolation_constant(N, (0.0, 0.2, 0.4, 0.6, 0.8))
    interpolation_2d = interpolation_1d * interpolation_1d
    delta_u_inf = step_max * interpolation_2d
    slope_l = slope_lipschitz(BIAS)
    delta_s = slope_l * delta_u_inf
    s_bound = 1.0 / (1.0 - BIAS * BIAS)
    kappa, local_l1, wider_mass = local_operator_bound(args.repo_tools)
    delta_h = h_change_bound(delta_s, kappa, s_bound, s_bound)

    relative_tools = Path(args.relative_tools).resolve()
    repo_reports = Path(args.repo_tools).resolve().parent / "reports"
    sys.path.insert(0, str(relative_tools))
    try:
        relative_module = __import__("bressloff_translation_relative")
        loaded = relative_module.load_inputs({33: (translation_path,
                                                    repo_reports / "bressloff-schur-33.json")})
        _, _, _, constants, conversion, _ = loaded[0]
    finally:
        sys.path.pop(0)
    rows = []
    for a, radius in interval_pairs(FIXED_RADII):
        source = relative_module.coefficient(constants, conversion, a,
                                             radius, 1e-8, 1e-8, 0.71)
        coefficient = source["coefficient"]
        g = float(conversion["g"])
        if coefficient is None or coefficient <= 0:
            rows.append({"a": a, "radius": radius, "available": False,
                         "failure": "relative sufficient coefficient is non-positive"})
            continue
        coefficient = float(coefficient)
        rho = float(source["rho"])
        weighted_e = float(source["weighted_E"])
        b = float(source["b"])
        h = graph_lift_h(b, float(constants["w"]), weighted_e, rho, g)
        lower_before = full_lower_bound(coefficient, a, rho, g, h)
        lower_after = full_lower_bound(coefficient, float(source["a"]), rho, g, h, delta_h)
        rows.append({"a": a, "radius": radius, "available": True, "b": b,
                     "coefficient": coefficient, "rho": rho, "weighted_E": weighted_e,
                     "w": float(constants["w"]),
                     "graph_lift_h": h, "ordinary_lower_before_transfer": lower_before,
                     "ordinary_lower_after_transfer": lower_after,
                     "transfer_passes": lower_after > 0.0})

    check_pause(args.study_root)
    missing = [row["radius"] for row in rows if not row["available"]]
    row16 = next(row for row in rows if row["radius"] == 0.016)
    wrong_h16 = graph_lift_h(0.016, row16["weighted_E"], row16["weighted_E"],
                             row16["rho"], g)
    repo_report_hashes = {}
    for name in ("bressloff-translation-33.json", "bressloff-translation-weighted.json", "bressloff-schur-33.json"):
        report_path = repo_reports / name
        if not report_path.is_file():
            raise FileNotFoundError(report_path)
        repo_report_hashes[name] = normalized_sha256(report_path)
    return {
        "format": "bressloff-translation-transfer-v1",
        "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001",
        "implementation_status": "conditional scalar transfer bound",
        "public_claim_level": "conditional finite-grid arithmetic diagnostic; no stability claim",
        "rights_status": "generated summary metrics only",
        "calibration_claim_allowed": False,
        "stability_claim_allowed": False,
        "continuum_claim_allowed": False,
        "release_claim_allowed": False,
        "solves_run": False,
        "production_eigensolve_run": False,
        "threads": 1,
        "assumptions": [
            "The polished and original H use the same finite Fourier K, clipping, retained modes, and radius terms.",
            "The positive angular weights sum to two. The finite cutoff only removes nonnegative terms.",
            "The response-slope sup norm is bounded by 1/(1-bias^2) for both fields.",
            "The one-step maximum bounds the N-grid change after inversion averaging.",
            "Roundoff is assumed negligible in the transfer computation. No interval arithmetic is used.",
            "The N33 aperture-averaged coefficients and d=E=1e-8 ceilings are conditional finite-grid inputs.",
        ],
        "source_validation": {
            "field": {"path": "Figure38-121/gap_scan/corrected-n33-5n.npy", "sha256": field_digest,
                      "expected_sha256": FIELD_SHA256, "exact_inversion_even": exact_even,
                      "shape": list(field.shape)},
            "polish_step_max": step_max,
            "polished_report": "generated polished stationary report",
        },
        "interpolation": {"n": N, "fractional_shifts": [0, .2, .4, .6, .8],
                          "one_dimensional_max_abs_row_sum": interpolation_1d,
                          "two_dimensional_constant": interpolation_2d,
                          "cardinal_constant_at_zero": interpolation_constant(N, [0.0]),
                          "delta_u_inf_bound": delta_u_inf},
        "operator_change": {"slope_lipschitz": slope_l, "delta_s_bound": delta_s,
                            "response_slope_sup_bound": s_bound, "kappa_bound": kappa,
                            "physical_local_row_l1": local_l1,
                            "wider_positive_weight_mass": wider_mass,
                            "delta_h_bound": delta_h,
                            "formula": "delta_h <= delta_S*(1+mu*kappa*(s_original+s_polished))"},
        "rows": rows,
        "missing_fixed_radii": missing,
        "negative_controls": {
            "weighted_E_substituted_for_w": {
                "correct_h": row16["graph_lift_h"], "wrong_h": wrong_h16,
                "rejected": abs(row16["graph_lift_h"] - wrong_h16) > 0.02,
            },
            "transfer_cost_exceeds_margin": {
                "lower_bound": full_lower_bound(1.0, 0.01, 0.0, 1.0, 0.0, 0.0002),
                "rejected": full_lower_bound(1.0, 0.01, 0.0, 1.0, 0.0, 0.0002) < 0.0,
            },
        },
        "upstream_identity_checks": {
            "lf_normalized_input_sha256": input_hashes,
            "repo_reports_normalized_sha256": repo_report_hashes,
            "alignment_solves_run": bool(alignment.get("solves_run", False)),
            "alignment_production_eigensolve_run": bool(alignment.get("production_eigensolve_run", False)),
        },
        "reproducible_cli": "python tools/bressloff_translation_transfer.py --study-root . --repo-tools tools --relative-tools tools --field Figure38-121/gap_scan/corrected-n33-5n.npy --translation-report reports/bressloff-translation-33.json --relative-report reports/bressloff-translation-relative.json --alignment-report reports/bressloff-translation-alignment.json --polished-report reports/bressloff-translation-polish.json --out reports/bressloff-translation-transfer.json",
    }


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--study-root", type=Path, required=True)
    parser.add_argument("--repo-tools", type=Path, required=True)
    parser.add_argument("--field", type=Path, required=True)
    parser.add_argument("--relative-tools", type=Path, required=True)
    parser.add_argument("--translation-report", type=Path, required=True)
    parser.add_argument("--polished-report", type=Path, required=True)
    parser.add_argument("--relative-report", type=Path, required=True)
    parser.add_argument("--alignment-report", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    result = report(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": "written", "out": str(args.out), "rows": len(result["rows"]), "missing": result["missing_fixed_radii"]}))


if __name__ == "__main__":
    main()
