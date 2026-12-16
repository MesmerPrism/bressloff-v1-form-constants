"""Finite N27/M96 weighted translation calculation adapter.

Repository modules are loaded under isolated names and configured locally.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
from bressloff_schur_27 import N27FourierOperator
from bressloff_angular_rate import Q, MU, BIAS
from bressloff_continuum import schedule

MARGIN = 5e-12
INERTIA_MARGIN = 1e-10
EXPECTED_N27_FIELD_SHA256 = "569ad5d6609f79449f643dd993d4419327634b4861c675e63600cfe0904f020d"
WEAK_RADIUS = 0.009859479091980988
PRINCIPAL = ((1e-4, 5e-4), (7e-5, 4.5e-4), (8e-5, 4.5e-4), (1e-4, 4e-4))
INNER = [3.7e-5, 7e-5]


@dataclass(frozen=True)
class N27Config:
    n: int = 27
    m: int = 96
    floating_margin: float = MARGIN
    weak_radius: float = WEAK_RADIUS

    @property
    def shape(self):
        return (self.n, self.n, self.m)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_weighted_module(repo_tools):
    """Load weighted code without binding or modifying its shared module name."""
    source = Path(repo_tools).resolve() / "bressloff_translation_weighted.py"
    if not source.is_file():
        raise FileNotFoundError(source)
    name = "_isolated_bressloff_translation_weighted_27"
    spec = importlib.util.spec_from_file_location(name, source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _validate_array(value, shape):
    value = np.asarray(value)
    if value.shape != shape or not np.isrealobj(value) or not np.isfinite(value).all():
        raise ValueError(f"expected finite real field with shape {shape}")
    return value.astype(float, copy=False)


def load_isolated_modules(repo_tools, config=N27Config()):
    tools = Path(repo_tools).resolve()
    weighted = load_weighted_module(tools)
    source = tools / "bressloff_translation_refinement.py"
    name = "_isolated_bressloff_translation_refinement_27"
    old_path = list(sys.path)
    sys.path.insert(0, str(tools))
    try:
        spec = importlib.util.spec_from_file_location(name, source)
        ref = importlib.util.module_from_spec(spec)
        sys.modules[name] = ref
        spec.loader.exec_module(ref)
    finally:
        sys.path[:] = old_path
    weighted.N, weighted.M = config.n, config.m
    weighted.FLOATING_MARGIN = config.floating_margin
    weighted.WEAK_RADIUS = config.weak_radius
    weighted.ANNULI = tuple(PRINCIPAL) + (tuple(INNER),)
    ref.N, ref.M = config.n, config.m
    ref.validate_field = lambda value: _validate_array(value, config.shape)
    ref.FourierOperator = N27FourierOperator
    return weighted, ref


def validate_field(field_path, expected_sha256=EXPECTED_N27_FIELD_SHA256, config=N27Config()):
    path = Path(field_path)
    field = np.load(path, allow_pickle=False)
    if field.shape != config.shape or not np.isrealobj(field) or not np.isfinite(field).all():
        raise ValueError(f"expected finite real field with shape {config.shape}")
    digest = sha256(path)
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(f"field digest mismatch: {digest}")
    return field.astype(float, copy=False), digest


def ordinary_complement_bound(*, third_schur, action_error, high_block, lift_cost,
                              inertia_margin=0.0, floating_margin=0.0):
    values = (third_schur, action_error, high_block, lift_cost, inertia_margin, floating_margin)
    if not all(np.isfinite(values)) or high_block <= 0 or lift_cost < 0 or inertia_margin < 0 or floating_margin < 0:
        raise ValueError("invalid ordinary complement inputs")
    residual = float(third_schur - action_error - inertia_margin)
    lower = float(min(residual, high_block) / (1.0 + lift_cost) ** 2 - floating_margin)
    return {"third_schur_minus_action_error_minus_inertia": residual, "high_block_lower": float(high_block),
            "lift_cost": float(lift_cost), "lower_bound": lower,
            "uses_generalized_spectrum": False, "positive": bool(lower > 0)}


def validate_schur_report(report_path, field_digest, config=N27Config()):
    path = Path(report_path)
    report = json.loads(path.read_text(encoding="utf-8"))
    if report.get("format") != "bressloff-schur-27-v1":
        raise ValueError("unexpected N27 Schur report format")
    source = report.get("source", {})
    if source.get("shape") != list(config.shape) or source.get("sha256") != field_digest:
        raise ValueError("Schur source provenance does not match field")
    row = report.get("row", {})
    ordinary = row.get("schur_eigenvalues", [])
    if len(ordinary) != 2 * config.n * config.n:
        raise ValueError("ordinary Schur spectrum must contain all 1458 values")
    ordinary = np.asarray(ordinary, dtype=float)
    if not np.isfinite(ordinary).all() or np.any(np.diff(ordinary) < 0):
        raise ValueError("ordinary Schur spectrum is not finite and ordered")
    if row.get("n") != config.n or row.get("m") != config.m or row.get("response_grid") != 5 * config.n:
        raise ValueError("N27/M96 response-grid parameters do not match")
    if (report.get("q"), report.get("mu"), report.get("bias")) != (Q, MU, BIAS):
        raise ValueError("unexpected physical parameters")
    if row.get("aperture_nodes") != schedule(Q, config.n)["nodes"]:
        raise ValueError("aperture-node provenance is missing")
    slope = row.get("slope_range", [])
    if len(slope) != 2 or not np.isfinite(slope).all() or not (0 < slope[0] <= slope[1]):
        raise ValueError("invalid physical slope range")
    for key in ("5", "7"):
        stationary = row.get("stationary_5n_7n", {}).get(key, {})
        stationary_values = [stationary.get("max"), stationary.get("rms")] if stationary else [None, None]
        if any(value is None for value in stationary_values) or not np.isfinite(stationary_values).all():
            raise ValueError("stationary-grid diagnostics are incomplete")
        if not 0 <= stationary["rms"] <= stationary["max"] <= 1e-12:
            raise ValueError("stationary-grid diagnostics failed")
    high = row.get("high_coercivity_bound", {})
    reconstruction = row.get("high_reconstruction", {})
    errors = row.get("error_budget", {})
    required = (high.get("coercivity"), reconstruction.get("coupling_sigma_upper"),
                errors.get("combined"), row.get("ordinary_third_schur_eigenvalue_after_two"),
                row.get("conditional_full_minus_J_lower_bound_after_two"))
    if any(value is None for value in required):
        raise ValueError("ordinary Schur report lacks bound residuals")
    nonnegative = [reconstruction.get(key) for key in ("max_relative_residual", "max_absolute_residual", "coupling_sigma_upper")]
    nonnegative += [errors.get(key) for key in ("action_error", "diagonalization_residual", "combined")]
    if any(value is None or not np.isfinite(value) or value < 0 for value in nonnegative):
        raise ValueError("Schur residual or lift diagnostics are invalid")
    if not np.isfinite(high["coercivity"]) or high["coercivity"] <= 0:
        raise ValueError("high-block coercivity is not positive")
    if not np.isfinite(row["conditional_full_minus_J_lower_bound_after_two"]) or row["conditional_full_minus_J_lower_bound_after_two"] <= 0:
        raise ValueError("conditional Schur lower bound is not positive")
    if row.get("ordinary_schur_excluded_modes") != 2:
        raise ValueError("ordinary Schur exclusion count is not two")
    if not math.isclose(float(row["ordinary_third_schur_eigenvalue_after_two"]), float(ordinary[2]), rel_tol=0, abs_tol=1e-13):
        raise ValueError("ordinary third Schur eigenvalue is inconsistent")
    bound = ordinary_complement_bound(third_schur=float(ordinary[2]), action_error=float(errors["combined"]),
                                      high_block=float(high["coercivity"]),
                                      lift_cost=float(reconstruction["coupling_sigma_upper"]),
                                      inertia_margin=INERTIA_MARGIN, floating_margin=MARGIN)
    if not bound["positive"]:
        raise ValueError("ordinary complement bound is inconclusive")
    if row.get("generalized_H_vs_S_eigenvalues"):
        generalized = np.asarray(row["generalized_H_vs_S_eigenvalues"], dtype=float)
        if generalized.size and not np.isfinite(generalized).all():
            raise ValueError("generalized spectrum is not finite")
    return {"report_sha256": sha256(path), "ordinary_spectrum_first_four": ordinary[:4].tolist(),
            "ordinary_schur_third": float(ordinary[2]), "bound": bound,
            "generalized_spectrum_ignored": True, "full_complement_lower": bound["lower_bound"],
            "floating_margin": MARGIN, "dimension": [config.n, config.n, config.m]}


def post_analysis_weyl(control, evidence):
    """Check measured A0 against the complement minus its measured e0 defect."""
    block = np.asarray(control.get("ordinary_low_projected_block"), dtype=float)
    if block.shape != (2, 2) or not np.isfinite(block).all():
        raise ArithmeticError("weighted analysis did not return a finite measured A0")
    e0 = float(control.get("basis_defect"))
    g = float(evidence["full_complement_lower"])
    initial = float(control.get("initial_weyl_rhs"))
    expected = g - e0
    maximum = float(np.linalg.eigvalsh((block + block.T) / 2.0)[-1])
    if not np.isfinite([e0, g, initial, expected, maximum]).all() or e0 < 0:
        raise ArithmeticError("invalid measured Weyl quantities")
    if not math.isclose(initial, expected, rel_tol=0.0, abs_tol=1e-14):
        raise ArithmeticError("weighted Weyl complement does not match Schur evidence minus e0")
    if not maximum < expected:
        raise ArithmeticError("measured A0 fails Weyl ordering against complement minus e0")
    return {"ordinary_low_projected_block": block.tolist(), "basis_defect_e0": e0,
            "complement_minus_e0": expected, "A0_max_eigenvalue": maximum,
            "weyl_ordering_satisfied": True}


def replay_bands(weak_radius=WEAK_RADIUS, outer=5e-4):
    edges = np.geomspace(outer, weak_radius, 21)
    return {"principal": [list(x) for x in PRINCIPAL],
            "geometric": [[float(a), float(b)] for a, b in zip(edges[:-1], edges[1:])],
            "inner": list(INNER), "allowance": MARGIN,
            "sign_test_uses_true_angular_bounds": True}


def smoke_n21(field_path, repo_tools):
    weighted = load_weighted_module(repo_tools)
    field = np.load(field_path, allow_pickle=False)
    if field.shape != (21, 21, 96) or not np.isfinite(field).all():
        raise ValueError("smoke field is not verified N21/M96")
    old_path = list(sys.path)
    sys.path.insert(0, str(Path(repo_tools).resolve()))
    try:
        from bressloff_schur_spectrum import FourierOperator
        operator = FourierOperator(field, (0.0, 0.0))
    finally:
        sys.path[:] = old_path
    probe = np.random.default_rng(38123).standard_normal((operator.size, operator.m))
    action = operator.H(probe)
    if not np.isfinite(action).all() or not np.linalg.norm(action) > 0:
        raise ArithmeticError("N21 Fourier operator smoke action failed")
    row = weighted.row_coefficients(
        1e-3, 2e-3, projected=-0.01, linear_norm=0.2, k=0.3,
        e0=1e-6, e1=2e-6, e2=3e-2, e3=4e-2, weighted_e2=5e-2,
        l1=0.1, l2=0.2, l3=0.3, l4=0.4, w=0.5, tau=1e-8,
        t3=0.06, g=0.9, weyl_ordering=True)
    expected = (2e-3 * 5e-2 + (1e-6 / 1e-3 + 2e-6 + 2e-3**2 * 4e-2
               + 2e-3**3 * (0.3 * 0.5 / 6 + 0.4 * math.sqrt(1 + (2e-3 * 0.5)**2) / 24)
               + 1e-8 * math.sqrt(1 + (2e-3 * 0.5)**2) / 1e-3) / math.sqrt(0.9))**2
    return {"shape": list(field.shape), "sha256": sha256(field_path),
            "operator_h_norm": float(np.linalg.norm(action)),
            "operator_slope_range": [operator.lower, operator.upper],
            "weighted_row_identity": math.isclose(row["weighted_schur_penalty"], expected / (1 - row["Delta"] / 0.9), rel_tol=1e-14)}


def _pause_requested(pause):
    pause = Path(pause)
    sibling = pause.parent.parent / "Figure38-122" / "PAUSE"
    return pause.exists() or sibling.exists()


def run_n27(field_path, schur_report, repo_tools, work, out, pause, config=N27Config()):
    if _pause_requested(pause):
        raise RuntimeError("PAUSE marker present before N27 run")
    field, digest = validate_field(field_path)
    evidence = validate_schur_report(schur_report, digest, config)
    weighted, ref = load_isolated_modules(repo_tools, config)
    if _pause_requested(pause):
        raise RuntimeError("PAUSE marker appeared before weighted analysis")
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    control = weighted.analyze(ref, field, evidence, work, Path(pause))
    control["post_analysis_weyl"] = post_analysis_weyl(control, evidence)
    if not control.get("weyl_ordering_satisfied", False):
        raise ArithmeticError("weighted analysis did not certify Weyl ordering")
    if _pause_requested(pause):
        raise RuntimeError("PAUSE marker appeared after weighted analysis")
    report = {
        "format": "bressloff-translation-weighted-27-v1",
        "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001",
        "implementation_status": "finite N27/M96 weighted translation calculation",
        "public_claim_level": "conditional finite sampled-grid sign only",
        "rights_status": "generated summary metrics only",
        "calibration_claim_allowed": False, "stability_claim_allowed": False,
        "n": config.n, "m": config.m, "floating_margin": MARGIN, "q": Q, "mu": MU, "bias": BIAS,
        "field": {"path": Path(field_path).name, "shape": list(field.shape), "sha256": digest},
        "schur_provenance": {"path": Path(schur_report).name, "sha256": sha256(schur_report),
                             "ordinary_only_complement_bound": evidence["bound"]},
        "bands": replay_bands(config.weak_radius), "control": control,
        "limits": ["fixed sampled grid only", "assumed 5e-12 margin", "no rigorous, continuum, global, calibration, or stability claim"],
        "reproducible_cli": "python tools/bressloff_translation_27.py --field Figure38-121/gap_scan/corrected-n27-5n.npy --schur-report reports/bressloff-schur-27.json --repo-tools tools --work Figure38-123/translation_27 --out reports/bressloff-translation-27.json --pause Figure38-123/PAUSE",
    }
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--field", type=Path, required=True)
    parser.add_argument("--schur-report", type=Path, required=True)
    parser.add_argument("--repo-tools", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pause", type=Path, required=True)
    args = parser.parse_args()
    if _pause_requested(args.pause):
        raise RuntimeError("PAUSE marker present")
    run_n27(args.field, args.schur_report, args.repo_tools, args.work, args.out, args.pause)


if __name__ == "__main__":
    main()
