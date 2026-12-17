"""N33/M96 translation-annulus study adapter for Figure 38 study 1.24.

This is a portable study adapter: it reads the supplied generated field and lazily
loads the expected production Schur operator when that module is available.
It never treats generalized H-vs-S eigenvalues as an ordinary lower bound.
"""
import argparse
import hashlib
import importlib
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

MARGIN = 5e-12
INERTIA_MARGIN = 1e-10
EXPECTED_FIELD_SHA256 = "b669eca76121b7f040fb23489553a571900d0b25243d2ed6285930f1387a9b6a"
WEAK_RADIUS = 0.009859479091980988
PRINCIPAL = ((1e-4, 5e-4), (7e-5, 4.5e-4), (8e-5, 4.5e-4), (1e-4, 4e-4))
INNER = [3.7e-5, 7e-5]


@dataclass(frozen=True)
class N33Config:
    n: int = 33
    m: int = 96
    floating_margin: float = MARGIN
    weak_radius: float = WEAK_RADIUS

    @property
    def shape(self):
        return (self.n, self.n, self.m)

    @property
    def order(self):
        return 9 * self.n


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_field(field_path, expected_sha256=EXPECTED_FIELD_SHA256, config=N33Config()):
    path = Path(field_path)
    field = np.load(path, allow_pickle=False)
    if field.shape != config.shape or not np.isrealobj(field) or not np.isfinite(field).all():
        raise ValueError(f"expected finite real field with shape {config.shape}")
    digest = sha256(path)
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(f"field digest mismatch: {digest}")
    return field.astype(float, copy=False), digest


def load_n33_operator(repo_tools, dependency_tools=None):
    """Load the N33 operator from the supplied tools directory."""
    tools_path = Path(repo_tools).resolve()
    source = tools_path / "bressloff_schur_33.py"
    if not source.is_file():
        raise ImportError("bressloff_schur_33 is not available; no production calculation was run")
    tools = str(tools_path)
    dependencies = str(Path(dependency_tools).resolve()) if dependency_tools else None
    old_path = list(sys.path)
    sys.path.insert(0, tools)
    if dependencies and dependencies not in sys.path:
        sys.path.insert(0, dependencies)
    try:
        module = _load_module(source, "_installed_bressloff_schur_33")
    except ModuleNotFoundError as exc:
        if exc.name == "bressloff_schur_33":
            raise ImportError("bressloff_schur_33 is not available; no production calculation was run") from exc
        raise
    finally:
        sys.path[:] = old_path
    operator = getattr(module, "N33FourierOperator", None)
    if operator is None:
        raise ImportError("bressloff_schur_33 lacks N33FourierOperator")
    return operator


def _load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, Path(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_isolated_modules(repo_tools, config=N33Config()):
    tools = Path(repo_tools).resolve()
    weighted = _load_module(tools / "bressloff_translation_weighted.py",
                            "_isolated_translation_weighted_33")
    old_path = list(sys.path)
    sys.path.insert(0, str(tools))
    try:
        ref = _load_module(tools / "bressloff_translation_refinement.py",
                           "_isolated_translation_refinement_33")
    finally:
        sys.path[:] = old_path
    weighted.N, weighted.M = config.n, config.m
    weighted.FLOATING_MARGIN = config.floating_margin
    weighted.WEAK_RADIUS = config.weak_radius
    weighted.ANNULI = tuple(PRINCIPAL) + (tuple(INNER),)
    weighted._paused = lambda pause: pause_requested(pause)
    ref.N, ref.M = config.n, config.m
    ref.FLOATING_MARGIN = config.floating_margin
    ref.ANNULI = tuple(PRINCIPAL) + (tuple(INNER),)
    ref.FourierOperator = load_n33_operator(tools)
    return weighted, ref


def ordinary_complement_bound(*, third_schur, action_error, high_block, lift_cost,
                              inertia_margin=0.0, floating_margin=0.0):
    values = (third_schur, action_error, high_block, lift_cost, inertia_margin, floating_margin)
    if not all(np.isfinite(values)) or high_block <= 0 or lift_cost < 0 or inertia_margin < 0 or floating_margin < 0:
        raise ValueError("invalid ordinary complement inputs")
    residual = float(third_schur - action_error - inertia_margin)
    lower = float(min(residual, high_block) / (1.0 + lift_cost) ** 2 - floating_margin)
    return {"third_schur_minus_action_error_minus_inertia": residual,
            "third_schur": float(third_schur), "action_error": float(action_error),
            "high_block": float(high_block), "high_block_lower": float(high_block),
            "lift_cost": float(lift_cost),
            "lower_bound": lower, "uses_generalized_spectrum": False,
            "positive": bool(lower > 0)}


def validate_schur_report(report_path, field_digest, config=N33Config(), repo_tools=None):
    report = json.loads(Path(report_path).read_text(encoding="utf-8"))
    if report.get("format") != "bressloff-schur-33-v1":
        raise ValueError("unexpected N33 Schur report format")
    source = report.get("source", {})
    if source.get("shape") != list(config.shape) or source.get("sha256") != field_digest:
        raise ValueError("Schur source provenance does not match field")
    row = report.get("row", {})
    ordinary = row.get("schur_eigenvalues", [])
    if len(ordinary) != 2 * config.n * config.n:
        raise ValueError("ordinary Schur spectrum must contain all 2178 values")
    ordinary = np.asarray(ordinary, dtype=float)
    if not np.isfinite(ordinary).all() or np.any(np.diff(ordinary) < 0):
        raise ValueError("ordinary Schur spectrum is not finite and ordered")
    if (row.get("n"), row.get("m"), row.get("response_grid"), row.get("aperture_nodes")) != (33, 96, 165, 297):
        raise ValueError("N33/M96 response-grid or aperture-node parameters do not match")
    old_path = list(sys.path)
    if repo_tools:
        sys.path.insert(0, str(Path(repo_tools).resolve()))
    try:
        angular = importlib.import_module("bressloff_angular_rate")
    finally:
        sys.path[:] = old_path
    if (report.get("q"), report.get("mu"), report.get("bias")) != (angular.Q, angular.MU, angular.BIAS):
        raise ValueError("unexpected physical parameters")
    required = (row.get("high_coercivity_bound", {}).get("coercivity"),
                row.get("high_reconstruction", {}).get("coupling_sigma_upper"),
                row.get("error_budget", {}).get("combined"),
                row.get("ordinary_third_schur_eigenvalue_after_two"),
                row.get("conditional_full_minus_J_lower_bound_after_two"))
    if any(value is None or not np.isfinite(value) for value in required):
        raise ValueError("ordinary Schur report lacks bound residuals")
    slope = row.get("slope_range", [])
    if len(slope) != 2 or not np.isfinite(slope).all() or not (0 < slope[0] <= slope[1]):
        raise ValueError("invalid physical slope range")
    for key in ("5", "7"):
        stationary = row.get("stationary_5n_7n", {}).get(key, {})
        values = [stationary.get("max"), stationary.get("rms")]
        if any(value is None or not np.isfinite(value) for value in values) or not 0 <= values[1] <= values[0] <= 1e-12:
            raise ValueError("stationary-grid diagnostics failed")
    reconstruction = row["high_reconstruction"]
    errors = row["error_budget"]
    nonnegative = [reconstruction.get(key) for key in
                   ("max_relative_residual", "max_absolute_residual", "coupling_sigma_upper")]
    nonnegative += [errors.get(key) for key in ("action_error", "diagonalization_residual", "combined")]
    if any(value is None or not np.isfinite(value) or value < 0 for value in nonnegative):
        raise ValueError("Schur residual or lift diagnostics are invalid")
    if reconstruction["max_relative_residual"] >= 1e-11:
        raise ValueError("Schur relative residual exceeds the accepted tolerance")
    if not math.isclose(float(errors["combined"]),
                        float(errors["action_error"]) + float(errors["diagonalization_residual"]),
                        rel_tol=1e-14, abs_tol=1e-14):
        raise ValueError("Schur combined budget is not action plus diagonalization")
    if not math.isclose(float(reconstruction["coupling_sigma_upper"]),
                        float(reconstruction["coupling_sigma_max_CinvB"]) + float(reconstruction["coupling_sigma_residual_uncertainty"]),
                        rel_tol=1e-14, abs_tol=1e-14):
        raise ValueError("Schur lift upper bound is not sigma plus uncertainty")
    if float(row["high_coercivity_bound"]["coercivity"]) <= 0 or float(row["conditional_full_minus_J_lower_bound_after_two"]) <= 0:
        raise ValueError("ordinary Schur lower-bound diagnostics are not positive")
    if row.get("ordinary_schur_excluded_modes") != 2:
        raise ValueError("ordinary Schur exclusion count is not two")
    if not math.isclose(float(row["ordinary_third_schur_eigenvalue_after_two"]), float(ordinary[2]), abs_tol=1e-13, rel_tol=0):
        raise ValueError("ordinary third Schur eigenvalue is inconsistent")
    bound = ordinary_complement_bound(
        third_schur=float(ordinary[2]),
        action_error=float(row["error_budget"]["combined"]),
        high_block=float(row["high_coercivity_bound"]["coercivity"]),
        lift_cost=float(row["high_reconstruction"]["coupling_sigma_upper"]),
        inertia_margin=INERTIA_MARGIN, floating_margin=MARGIN)
    if not bound["positive"]:
        raise ValueError("ordinary complement bound is inconclusive")
    generalized = row.get("generalized_H_vs_S_eigenvalues", [])
    if generalized and not np.isfinite(np.asarray(generalized, dtype=float)).all():
        raise ValueError("generalized spectrum is not finite")
    return {"report_sha256": sha256(report_path), "ordinary_spectrum_count": int(ordinary.size),
            "ordinary_spectrum_first_four": ordinary[:4].tolist(),
            "ordinary_schur_third": float(ordinary[2]), "bound": bound,
            "generalized_spectrum_ignored": True, "full_complement_lower": bound["lower_bound"],
            "floating_margin": MARGIN, "dimension": list(config.shape),
            "response_grid": int(row["response_grid"]), "aperture_nodes": int(row["aperture_nodes"]),
            "slope_range": [float(slope[0]), float(slope[1])]}


def post_analysis_weyl(control, evidence):
    block = np.asarray(control.get("ordinary_low_projected_block"), dtype=float)
    if block.shape != (2, 2) or not np.isfinite(block).all():
        raise ArithmeticError("weighted analysis did not return a finite measured A0")
    e0 = float(control.get("basis_defect"))
    complement = float(evidence["full_complement_lower"])
    initial = float(control.get("initial_weyl_rhs"))
    expected = complement - e0
    maximum = float(np.linalg.eigvalsh((block + block.T) / 2.0)[-1])
    if not np.isfinite([e0, complement, initial, expected, maximum]).all() or e0 < 0:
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


def pause_requested(pause):
    pause = Path(pause)
    return pause.exists() or any(
        (pause.parent.parent / f"Figure38-{version}" / "PAUSE").exists()
        for version in (123, 124, 125))


def run_translation_33(field, schur_report, repo_tools, work, out, pause, config=N33Config()):
    if pause_requested(pause):
        raise RuntimeError("PAUSE marker present before N33 run")
    values, digest = validate_field(field, config=config)
    evidence = validate_schur_report(schur_report, digest, config, repo_tools)
    # Keep the 1.23 implementation as the shared behavioral reference.
    old_path = list(sys.path)
    sys.path.insert(0, str(Path(repo_tools).resolve()))
    try:
        base = _load_module(Path(repo_tools) / "bressloff_translation_27.py", "_translation_27_reference")
    finally:
        sys.path[:] = old_path
    if base.ordinary_complement_bound(**{k: evidence["bound"][k] for k in
                                        ("third_schur", "action_error", "high_block", "lift_cost")},
                                      inertia_margin=INERTIA_MARGIN, floating_margin=MARGIN)["positive"] is not True:
        raise ArithmeticError("shared ordinary-complement reference rejected evidence")
    weighted, ref = load_isolated_modules(repo_tools, config)
    if pause_requested(pause):
        raise RuntimeError("PAUSE marker appeared before weighted analysis")
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    control = weighted.analyze(ref, values, evidence, work, Path(pause))
    control["post_analysis_weyl"] = post_analysis_weyl(control, evidence)
    if not control.get("weyl_ordering_satisfied", False):
        raise ArithmeticError("weighted analysis did not certify Weyl ordering")
    if pause_requested(pause):
        raise RuntimeError("PAUSE marker appeared after weighted analysis")
    angular = importlib.import_module("bressloff_angular_rate")
    report = {"format": "bressloff-translation-weighted-33-v1",
              "model_family": "bressloff_orientation_hypercolumn", "source_key": "bressloff-2001",
              "implementation_status": "finite N33/M96 weighted translation calculation",
              "public_claim_level": "conditional finite sampled-grid sign only",
              "rights_status": "generated summary metrics only", "calibration_claim_allowed": False,
              "stability_claim_allowed": False, "q": angular.Q, "mu": angular.MU,
              "bias": angular.BIAS, "n": config.n, "m": config.m,
              "floating_margin": MARGIN, "field": {"path": Path(field).name,
              "shape": list(values.shape), "sha256": digest}, "bands": replay_bands(),
              "response_grid": evidence["response_grid"], "aperture_nodes": evidence["aperture_nodes"],
              "slope_range": evidence["slope_range"],
              "schur_provenance": {"path": Path(schur_report).name, "sha256": sha256(schur_report),
              "ordinary_only_complement_bound": evidence["bound"]},
              "control": control, "limits": ["fixed sampled grid only", "assumed 5e-12 margin",
              "no rigorous, continuum, global, calibration, or stability claim"],
              "reproducible_cli": "python tools/bressloff_translation_33.py --field Figure38-121/gap_scan/corrected-n33-5n.npy --schur-report reports/bressloff-schur-33.json --repo-tools tools --work Figure38-124/translation_33 --out reports/bressloff-translation-33.json --pause Figure38-124/PAUSE"}
    Path(out).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("field", "schur-report", "repo-tools", "work", "out", "pause"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if pause_requested(args.pause):
        raise RuntimeError("PAUSE marker present")
    run_translation_33(args.field, args.schur_report, args.repo_tools, args.work, args.out, args.pause)


if __name__ == "__main__":
    main()
