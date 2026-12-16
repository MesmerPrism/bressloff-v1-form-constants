"""N387/M96 spatial-mode refinement, reusing the verified N351 solver core.

This module intentionally owns only the N387 configuration and provenance
boundary.  The Krylov operator, independent checks, centered padding, and
D-deflated neighbor calculation are reused from ``bressloff_spatial_modes_351``.
No solve is started by importing this module.
"""
import argparse
import importlib.util
import json
import os
from contextlib import contextmanager
from pathlib import Path

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np

import bressloff_continuum as continuum
import bressloff_rate_budget as rate_budget
import bressloff_angular_krylov as angular_krylov
from bressloff_angular_rate import BIAS, MU, Q, SHIFT

N, M, P = 387, 96, 3 * 387
WARM_N = 351
TARGET = 1e-11
MAX_SECONDS = 5400.0
ORDER = int(continuum.schedule(Q, N)["nodes"])
RESPONSE_GRID = "3N"
FIELD_PROVENANCE_GRID = "5N"
REPO_ROOT = Path(__file__).resolve().parents[1]
_SOLVER_PATH = Path(__file__).with_name("bressloff_spatial_modes_351.py")
_SOLVER_SPEC = importlib.util.spec_from_file_location("_bressloff_spatial_modes_387_solver", _SOLVER_PATH)
if _SOLVER_SPEC is None or _SOLVER_SPEC.loader is None:
    raise ImportError("unable to load reusable spatial-mode solver")
solver = importlib.util.module_from_spec(_SOLVER_SPEC)
_SOLVER_SPEC.loader.exec_module(solver)


def schedule_nodes():
    """Return the configured aperture-node count for the N387 calculation."""
    return int(continuum.schedule(Q, N)["nodes"])


def sha256(path):
    return solver.sha256(Path(path))


def _read(path):
    return json.loads(Path(path).read_bytes())


def expected_warm_hash(kind):
    if kind not in ("first", "neighbor"):
        raise ValueError("unknown warm-start kind")
    return _read(REPO_ROOT / "reports/bressloff-spatial-modes-351.json")[kind]["eigenpair"]["vector_sha256"]


def _field_result(field_path):
    result_path = Path(field_path).parent / "result.json"
    if not result_path.is_file():
        raise ValueError("independent N387 field result.json is unavailable")
    result = _read(result_path)
    if (result.get("stationary_solve_performed") is not True
            or result.get("output_sha256") != sha256(field_path)
            or result.get("n") != N or result.get("m") != M or result.get("p") != P
            or result.get("fine_diagnostic_p") != 5 * N
            or result.get("aperture_nodes") != ORDER
            or result.get("schedule", {}).get("nodes") != ORDER):
        raise ValueError("N387 field result is incomplete, stale, or mismatched")
    fresh = result.get("fresh_map_validation", {})
    fine = result.get("fine_residual_diagnostic", {})
    if (not np.isfinite([fresh.get("max", np.inf), fine.get("max", np.inf)]).all()
            or fresh.get("max", np.inf) > 1e-12 or fine.get("max", np.inf) > 1e-12):
        raise ValueError("N387 field 3N/5N fresh residual exceeds 1e-12")
    return result


def validate_field(field_path):
    field_path = Path(field_path)
    field = np.load(field_path, allow_pickle=False)
    if field.shape != (N, N, M) or field.dtype != np.float64 or not np.isfinite(field).all():
        raise ValueError("field must be finite float64 N387 x N387 x M96")
    _field_result(field_path)
    return field


def validate_warm(warm_path, kind):
    warm_path = Path(warm_path)
    warm = np.load(warm_path, allow_pickle=False)
    if warm.shape != (WARM_N, WARM_N, M) or warm.dtype != np.float64 or not np.isfinite(warm).all():
        raise ValueError("warm start must be finite float64 N351 x N351 x M96")
    if sha256(warm_path) != expected_warm_hash(kind):
        raise ValueError("warm start does not match the verified N351 report")
    return warm


def _common(status, field_path, warm_path, row, kind, output_written):
    return dict(
        format="bressloff-spatial-modes-387-v1",
        model_family="bressloff_orientation_hypercolumn",
        source_key="bressloff-2001",
        implementation_status=f"N387 M96 {kind} spatial mode refinement",
        public_claim_level="conditional numerical diagnostic",
        rights_status="generated summary metrics only",
        calibration_claim_allowed=False,
        stability_claim_allowed=False,
        status=status,
        input=dict(file=Path(field_path).name, sha256=sha256(field_path), shape=[N, N, M], dtype="float64"),
        warm_start=dict(file=Path(warm_path).name, sha256=sha256(warm_path), shape=[WARM_N, WARM_N, M], source_n=WARM_N),
        n=N, m=M, p=P, q=Q, mu=MU, bias=BIAS, shift=list(SHIFT), aperture_nodes=ORDER,
        response_grid=RESPONSE_GRID, field_provenance_grid=FIELD_PROVENANCE_GRID,
        operator="reused bressloff_spatial_modes_351 Krylov/deflation core; N387 schedule",
        centered_zero_padding=True, target_residual=TARGET, eigenpair=row, output_written=output_written,
        evidence=["The independent N387 field hash, finite shape, and 5N provenance were checked.",
                  "Both operator construction and independent verification use c.schedule(Q,387).",
                  "Independent physical and response-slope-metric residuals are required before output."],
        unresolved_limits=["This resolves targeted warm-start modes, not the full spectrum.",
                           "No stability, continuum, or calibration claim follows."],
    )


@contextmanager
def _solver_configuration():
    names = ("N", "M", "P", "WARM_N", "TARGET", "MAX_SECONDS", "ORDER", "_warm_hash", "_common",
             "validate_field", "validate_warm")
    saved = {name: getattr(solver, name) for name in names}
    saved_orders = dict(angular_krylov.ORDERS)
    solver.N, solver.M, solver.P, solver.WARM_N = N, M, P, WARM_N
    solver.TARGET, solver.MAX_SECONDS, solver.ORDER = TARGET, MAX_SECONDS, ORDER
    solver._warm_hash = expected_warm_hash
    solver._common = _common
    solver.validate_field = validate_field
    solver.validate_warm = validate_warm
    angular_krylov.ORDERS[N] = ORDER
    try:
        yield
    finally:
        for name, value in saved.items():
            setattr(solver, name, value)
        angular_krylov.ORDERS.clear()
        angular_krylov.ORDERS.update(saved_orders)


def _write(report, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def run_first(field_path, warm_path, output_path, report_path, max_seconds=MAX_SECONDS):
    validate_field(field_path)
    validate_warm(warm_path, "first")
    with _solver_configuration():
        report = solver.run_first(field_path, warm_path, output_path, report_path, max_seconds)
    report["reproducible_cli"] = "python tools/bressloff_spatial_modes_387.py --first --input Figure38-119/spatial_387/m96-387.npy --warm Figure38-118/spatial_modes_351/first-351.npy --out Figure38-119/spatial_modes_387/first-387.npy --report Figure38-119/spatial_modes_387/first-387.json --max-seconds 5400"
    return _write(report, report_path)


def run_neighbor(field_path, saved_path, warm_path, output_path, report_path, max_seconds=MAX_SECONDS):
    validate_field(field_path)
    validate_warm(warm_path, "neighbor")
    saved_path = Path(saved_path)
    first_report = saved_path.parent / "first-387.json"
    _verified_pair(saved_path.parent, "first")
    with _solver_configuration():
        report = solver.run_neighbor(field_path, saved_path, warm_path, output_path, report_path,
                                     max_seconds, first_report_path=first_report)
    report["reproducible_cli"] = "python tools/bressloff_spatial_modes_387.py --neighbor --input Figure38-119/spatial_387/m96-387.npy --saved Figure38-119/spatial_modes_387/first-387.npy --warm Figure38-118/spatial_modes_351/neighbor-351.npy --out Figure38-119/spatial_modes_387/neighbor-387.npy --report Figure38-119/spatial_modes_387/neighbor-387.json --max-seconds 5400"
    return _write(report, report_path)


def _verified_pair(directory, kind):
    suffix = f"{kind}-387"
    report_path = Path(directory) / f"{suffix}.json"
    if not report_path.is_file():
        raise ValueError(f"missing {suffix} report")
    report = _read(report_path)
    output = Path(directory) / f"{suffix}.npy"
    pair = report.get("eigenpair") or {}
    if report.get("status") != "converged" or not report.get("output_written") or not output.is_file():
        raise ValueError(f"{suffix} has no verified output")
    if pair.get("vector_sha256") != sha256(output):
        raise ValueError(f"{suffix} vector hash mismatch")
    checks = pair.get("independent_check", {})
    if any(not 0 <= checks.get(k, np.inf) < TARGET for k in ("physical_residual", "metric_residual")):
        raise ValueError(f"{suffix} independent residual exceeds target")
    expected_warm = expected_warm_hash(kind)
    if (report.get("input", {}).get("sha256") is None
            or report.get("warm_start", {}).get("sha256") != expected_warm
            or report.get("n") != N or report.get("m") != M or report.get("p") != P
            or report.get("q") != Q or report.get("mu") != MU or report.get("bias") != BIAS
            or report.get("shift") != list(SHIFT) or report.get("response_grid") != RESPONSE_GRID
            or report.get("field_provenance_grid") != FIELD_PROVENANCE_GRID
            or report.get("aperture_nodes") != ORDER):
        raise ValueError(f"{suffix} provenance or parameter metadata mismatch")
    if kind == "first":
        residuals = (pair.get("eigen_residual", np.inf),)
    else:
        residuals = (pair.get("projected_residual", np.inf), pair.get("original_full_unprojected_residual", np.inf))
    if any(not 0 <= value < TARGET for value in residuals):
        raise ValueError(f"{suffix} original/projected residual exceeds target")
    return report


def assemble(directory, report_path=None):
    directory = Path(directory)
    first, neighbor = _verified_pair(directory, "first"), _verified_pair(directory, "neighbor")
    if neighbor.get("saved_mode", {}).get("sha256") != first["eigenpair"]["vector_sha256"]:
        raise ValueError("neighbor projection used a different first mode")
    field_path = directory.parent / "spatial_387" / "m96-387.npy"
    field_result = _field_result(field_path)
    field_hash = sha256(field_path)
    for kind, report in (("first", first), ("neighbor", neighbor)):
        if report["input"]["sha256"] != field_hash:
            raise ValueError(f"{kind}-387 used a different field")
    if field_result["p"] != P or field_result["fine_diagnostic_p"] != 5 * N:
        raise ValueError("assembled field provenance does not match N387")
    old = _read(REPO_ROOT / "reports/bressloff-spatial-modes-351.json")
    relative = {}
    for kind in ("first", "neighbor"):
        relative[f"{kind}_351_to_387"] = rate_budget.differences(
            old[kind]["eigenpair"]["shifted_rate"], first["eigenpair"]["shifted_rate"] if kind == "first" else neighbor["eigenpair"]["shifted_rate"],
            old[kind]["eigenpair"]["independent_check"]["metric_residual"],
            (first if kind == "first" else neighbor)["eigenpair"]["independent_check"]["metric_residual"],
        )
    result = dict(format="bressloff-spatial-modes-387-v1", model_family=first["model_family"],
                  source_key=first["source_key"], implementation_status="assembled verified N387 spatial modes",
                  public_claim_level="conditional numerical diagnostic", rights_status="generated summary metrics only",
                  calibration_claim_allowed=False, stability_claim_allowed=False, status="assembled",
                  n=N, m=M, p=P, q=Q, mu=MU, bias=BIAS, shift=list(SHIFT), aperture_nodes=ORDER,
                  response_grid=RESPONSE_GRID, field_provenance_grid=FIELD_PROVENANCE_GRID,
                  first=first, neighbor=neighbor, relative_rate_differences=relative,
                  unresolved_limits=["The observed modes are not a full spectral certificate.",
                                     "No continuum, stability, calibration, or mode-transfer claim follows."],
                  reproducible_cli="python tools/bressloff_spatial_modes_387.py --assemble Figure38-119/spatial_modes_387 --report reports/bressloff-spatial-modes-387.json")
    return _write(result, report_path) if report_path else result


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--first", action="store_true")
    group.add_argument("--neighbor", action="store_true")
    group.add_argument("--assemble", type=Path)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--warm", type=Path)
    parser.add_argument("--saved", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--max-seconds", type=float, default=MAX_SECONDS)
    args = parser.parse_args()
    if args.first:
        result = run_first(args.input, args.warm, args.out, args.report, args.max_seconds)
    elif args.neighbor:
        result = run_neighbor(args.input, args.saved, args.warm, args.out, args.report, args.max_seconds)
    else:
        result = assemble(args.assemble, args.report)
    print(json.dumps({"status": result["status"]}, indent=2))


if __name__ == "__main__":
    main()
