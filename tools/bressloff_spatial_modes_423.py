"""N423/M96 spatial-mode refinement using the isolated N351 solver core.

Importing this adapter performs no solve.  The first, neighbor, and assemble
commands solve and check the two modes at the same nonzero shift.
"""

import argparse
import hashlib
import importlib.util
import json
import os
from contextlib import contextmanager
from pathlib import Path

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np

import bressloff_angular_krylov as angular_krylov
import bressloff_continuum as continuum
import bressloff_rate_budget as rate_budget
from bressloff_angular_rate import BIAS, MU, Q, SHIFT

N, M, P = 423, 96, 3 * 423
WARM_N = 387
TARGET = 1e-11
MAX_SECONDS = 7200.0
ORDER = int(continuum.schedule(Q, N)["nodes"])
RESPONSE_GRID = "3N"
FIELD_PROVENANCE_GRID = "5N"
FORMAT = "bressloff-spatial-modes-423-v1"
REPO_ROOT = Path(__file__).resolve().parents[1]
_SOLVER_PATH = Path(__file__).with_name("bressloff_spatial_modes_351.py")
_SOLVER_SPEC = importlib.util.spec_from_file_location("_bressloff_spatial_modes_423_solver", _SOLVER_PATH)
if _SOLVER_SPEC is None or _SOLVER_SPEC.loader is None:
    raise ImportError("unable to load reusable spatial-mode solver")
solver = importlib.util.module_from_spec(_SOLVER_SPEC)
_SOLVER_SPEC.loader.exec_module(solver)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def schedule_nodes():
    return int(continuum.schedule(Q, N)["nodes"])


def validate_parameters(*, q=Q, mu=MU, bias=BIAS, shift=SHIFT):
    if q != Q or mu != MU or bias != BIAS or tuple(shift) != tuple(SHIFT):
        raise ValueError("N423 parameters must match the verified weak shift")
    schedule = continuum.schedule(q, N)
    if int(schedule["nodes"]) != ORDER:
        raise ValueError("N423 schedule(Q,423) node count changed")
    return schedule


def _residual_ok(value, upper, inclusive=False):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return False
    return bool(np.isfinite(value) and value >= 0 and (value <= upper if inclusive else value < upper))


def expected_warm_hash(kind):
    if kind not in ("first", "neighbor"):
        raise ValueError("kind must be first or neighbor")
    report = _read(REPO_ROOT / "reports/bressloff-spatial-modes-387.json")
    return report[kind]["eigenpair"]["vector_sha256"]


def preparation_contract():
    schedule = validate_parameters()
    field_bytes = N * N * M * np.dtype(np.float64).itemsize
    return {
        "format": FORMAT,
        "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001",
        "implementation_status": "N423 M96 spatial mode solver interface",
        "public_claim_level": "conditional numerical diagnostic",
        "rights_status": "generated summary metrics only",
        "calibration_claim_allowed": False,
        "stability_claim_allowed": False,
        "status": "interface_ready_no_run",
        "n": N, "m": M, "p": P, "warm_n": WARM_N,
        "q": Q, "mu": MU, "bias": BIAS, "shift": list(SHIFT),
        "aperture_nodes": ORDER, "schedule": schedule,
        "response_grid": RESPONSE_GRID, "field_provenance_grid": FIELD_PROVENANCE_GRID,
        "target_residual": TARGET,
        "warm_sources": {
            "first": "Figure38-119/spatial_modes_387/first-387.npy",
            "neighbor": "Figure38-119/spatial_modes_387/neighbor-387.npy",
        },
        "corrected_field": "Figure38-120/spatial_423/m96-423.npy",
        "memory_estimate": {
            "field_bytes": field_bytes,
            "field_mib": field_bytes / 2**20,
            "arnoldi_columns_note": "12 double real Arnoldi columns alone are approximately 1.6 GB",
            "peak_bytes_conservative": 6_500_000_000,
            "peak_gib_conservative": 6_500_000_000 / 2**30,
            "basis": "N423 Krylov workspace, field, streamed checks, and temporaries; N387 exceeded 4 GB",
        },
        "cross_budget": {
            "status": "solver_only",
            "schema": "relative_rate_differences with solver residuals",
            "denominator": "finer_rate_magnitude",
            "integration_included": False,
        },
        "unresolved_limits": [
            "No N423 stationary field or mode result is implied until commands are run.",
            "This targets two modes, not a full spectral, stability, calibration, or continuum certificate.",
        ],
    }


def mode_contract(kind, field_name, warm_name):
    if kind not in ("first", "neighbor"):
        raise ValueError("kind must be first or neighbor")
    return {
        "format": FORMAT,
        "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001",
        "implementation_status": f"N423 M96 {kind} spatial mode refinement",
        "public_claim_level": "conditional numerical diagnostic",
        "rights_status": "generated summary metrics only",
        "calibration_claim_allowed": False,
        "stability_claim_allowed": False,
        "status": "interface_ready_no_run",
        "input": {"file": Path(field_name).name, "sha256": None, "shape": [N, N, M], "dtype": "float64"},
        "warm_start": {"file": Path(warm_name).name, "sha256": None, "shape": [WARM_N, WARM_N, M], "source_n": WARM_N},
        "n": N, "m": M, "p": P, "q": Q, "mu": MU, "bias": BIAS,
        "shift": list(SHIFT), "aperture_nodes": ORDER,
        "response_grid": RESPONSE_GRID, "field_provenance_grid": FIELD_PROVENANCE_GRID,
        "target_residual": TARGET, "eigenpair": None, "output_written": False,
        "cross_budget": preparation_contract()["cross_budget"],
        "reproducible_cli": f"python tools/bressloff_spatial_modes_423.py --{kind}",
    }


def _field_result(field_path, result_path=None):
    field_path = Path(field_path)
    if not field_path.is_file():
        raise ValueError("corrected N423 field is unavailable")
    result_path = field_path.parent / "result.json" if result_path is None else Path(result_path)
    if not result_path.is_file():
        raise ValueError("independent N423 field result.json is unavailable")
    result = _read(result_path)
    field_shift = result.get("shift", [0.0, 0.0])
    try:
        field_shift = np.asarray(field_shift, dtype=float)
    except (TypeError, ValueError):
        raise ValueError("N423 stationary field shift must be absent or zero") from None
    if field_shift.shape != (2,) or not np.isfinite(field_shift).all() or not np.array_equal(field_shift, [0.0, 0.0]):
        raise ValueError("N423 stationary field shift must be absent or zero")
    prior = _read(REPO_ROOT / "reports/bressloff-spatial-387.json")
    if (result.get("stationary_solve_performed") is not True
            or result.get("output_sha256") != sha256(field_path)
            or not isinstance(result.get("input_sha256"), str)
            or not isinstance(prior.get("output_sha256"), str)
            or result.get("input_sha256") != prior.get("output_sha256")
            or result.get("n") != N or result.get("m") != M or result.get("p") != P
            or result.get("q") != Q or result.get("mu") != MU or result.get("bias") != BIAS
            or result.get("fine_diagnostic_p") != 5 * N
            or result.get("aperture_nodes") != ORDER
            or result.get("schedule", {}).get("nodes") != ORDER):
        raise ValueError("N423 field result is incomplete, stale, or mismatched")
    fresh = result.get("fresh_map_validation", {})
    fine = result.get("fine_residual_diagnostic", {})
    residuals = [check.get("max", np.inf) for check in (fresh, fine)]
    if any(not _residual_ok(value, 1e-12, inclusive=True) for value in residuals):
        raise ValueError("N423 field independent 3N/5N residual exceeds target")
    return result


def validate_field(field_path):
    field_path = Path(field_path)
    field = np.load(field_path, allow_pickle=False)
    if field.shape != (N, N, M) or field.dtype != np.float64 or not np.isfinite(field).all():
        raise ValueError("field must be finite float64 N423 x N423 x M96")
    _field_result(field_path)
    return field


def validate_warm(warm_path, kind):
    warm_path = Path(warm_path)
    warm = np.load(warm_path, allow_pickle=False)
    if warm.shape != (WARM_N, WARM_N, M) or warm.dtype != np.float64 or not np.isfinite(warm).all():
        raise ValueError("warm start must be finite float64 N387 x N387 x M96")
    if sha256(warm_path) != expected_warm_hash(kind):
        raise ValueError("warm start does not match the verified N387 report")
    return warm


def _common(status, field_path, warm_path, row, kind, output_written):
    return {
        "format": FORMAT,
        "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001",
        "implementation_status": f"N423 M96 {kind} spatial mode refinement",
        "public_claim_level": "conditional numerical diagnostic",
        "rights_status": "generated summary metrics only",
        "calibration_claim_allowed": False,
        "stability_claim_allowed": False,
        "status": status,
        "input": {"file": Path(field_path).name, "sha256": sha256(field_path), "shape": [N, N, M], "dtype": "float64"},
        "warm_start": {"file": Path(warm_path).name, "sha256": sha256(warm_path), "shape": [WARM_N, WARM_N, M], "source_n": WARM_N},
        "n": N, "m": M, "p": P, "q": Q, "mu": MU, "bias": BIAS, "shift": list(SHIFT),
        "aperture_nodes": ORDER, "response_grid": RESPONSE_GRID, "field_provenance_grid": FIELD_PROVENANCE_GRID,
        "operator": "reused bressloff_spatial_modes_351 Krylov/deflation core; N423 schedule",
        "centered_zero_padding": True, "target_residual": TARGET, "eigenpair": row,
        "output_written": output_written,
        "evidence": [
            "The adjacent N423 field sidecar, output SHA, and independent 3N/5N checks are required.",
            "The isolated N351 Krylov core is configured with c.schedule(Q,423).",
            "Independent physical and response-slope-metric residuals are required before output.",
        ],
        "unresolved_limits": ["This resolves targeted warm-start modes, not the full spectrum.",
                               "No stability, continuum, or calibration claim follows."],
    }


@contextmanager
def _solver_configuration():
    names = ("N", "M", "P", "WARM_N", "TARGET", "MAX_SECONDS", "ORDER", "_warm_hash",
             "_common", "validate_field", "validate_warm")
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
    report["reproducible_cli"] = f"python tools/bressloff_spatial_modes_423.py --first --input Figure38-120/spatial_423/m96-423.npy --warm Figure38-119/spatial_modes_387/first-387.npy --out Figure38-120/spatial_modes_423/first-423.npy --report Figure38-120/spatial_modes_423/first-423.json --max-seconds {max_seconds:g}"
    return _write(report, report_path)


def run_neighbor(field_path, saved_path, warm_path, output_path, report_path, max_seconds=MAX_SECONDS):
    validate_field(field_path)
    validate_warm(warm_path, "neighbor")
    saved_path = Path(saved_path)
    first_report = saved_path.parent / "first-423.json"
    _verified_pair(saved_path.parent, "first")
    with _solver_configuration():
        report = solver.run_neighbor(field_path, saved_path, warm_path, output_path, report_path,
                                     max_seconds, first_report_path=first_report)
    report["reproducible_cli"] = f"python tools/bressloff_spatial_modes_423.py --neighbor --input Figure38-120/spatial_423/m96-423.npy --saved Figure38-120/spatial_modes_423/first-423.npy --warm Figure38-119/spatial_modes_387/neighbor-387.npy --out Figure38-120/spatial_modes_423/neighbor-423.npy --report Figure38-120/spatial_modes_423/neighbor-423.json --max-seconds {max_seconds:g}"
    return _write(report, report_path)


def _verified_pair(directory, kind):
    suffix = f"{kind}-423"
    report_path = Path(directory) / f"{suffix}.json"
    output = Path(directory) / f"{suffix}.npy"
    if not report_path.is_file():
        raise ValueError(f"missing {suffix} report")
    report = _read(report_path)
    pair = report.get("eigenpair") or {}
    if report.get("status") != "converged" or report.get("output_written") is not True or not output.is_file():
        raise ValueError(f"{suffix} has no verified output")
    if pair.get("vector_sha256") != sha256(output):
        raise ValueError(f"{suffix} vector hash mismatch")
    checks = pair.get("independent_check", {})
    if any(not _residual_ok(checks.get(key, np.inf), TARGET) for key in ("physical_residual", "metric_residual")):
        raise ValueError(f"{suffix} independent residual exceeds target")
    expected = expected_warm_hash(kind)
    if (report.get("input", {}).get("sha256") is None
            or report.get("warm_start", {}).get("sha256") != expected
            or report.get("n") != N or report.get("m") != M or report.get("p") != P
            or report.get("q") != Q or report.get("mu") != MU or report.get("bias") != BIAS
            or report.get("shift") != list(SHIFT) or report.get("response_grid") != RESPONSE_GRID
            or report.get("field_provenance_grid") != FIELD_PROVENANCE_GRID
            or report.get("aperture_nodes") != ORDER):
        raise ValueError(f"{suffix} provenance or parameter metadata mismatch")
    residuals = (("eigen_residual",) if kind == "first" else
                 ("projected_residual", "original_full_unprojected_residual"))
    if any(not _residual_ok(pair.get(key, np.inf), TARGET) for key in residuals):
        raise ValueError(f"{suffix} original/projected residual exceeds target")
    if kind == "neighbor" and not _residual_ok(pair.get("d_weighted_orthogonality", np.inf), 1e-8):
        raise ValueError(f"{suffix} D-weighted orthogonality exceeds target")
    return report


def validate_field_sidecar(sidecar_path, field_path):
    """Public alias used by tests and preflight tooling."""
    return _field_result(field_path, sidecar_path)


def validate_mode_sidecar(sidecar_path, kind, output_path, *, field_path=None, warm_path=None, first_sidecar=None):
    report = _verified_pair(Path(sidecar_path).parent, kind)
    output_path = Path(output_path)
    if not output_path.is_file() or report["eigenpair"]["vector_sha256"] != sha256(output_path):
        raise ValueError("mode output SHA does not match the supplied sidecar")
    if field_path is not None and report["input"]["sha256"] != sha256(field_path):
        raise ValueError("mode input SHA does not match corrected field")
    if warm_path is not None and report["warm_start"]["sha256"] != sha256(warm_path):
        raise ValueError("mode warm-start SHA does not match input")
    if kind == "neighbor":
        if first_sidecar is None:
            raise ValueError("neighbor requires the verified first sidecar")
        first = _read(first_sidecar)
        if report.get("saved_mode", {}).get("sha256") != (first.get("eigenpair") or {}).get("vector_sha256"):
            raise ValueError("neighbor saved-mode SHA does not match first sidecar")
    return report


def assemble(directory, report_path=None):
    directory = Path(directory)
    first, neighbor = _verified_pair(directory, "first"), _verified_pair(directory, "neighbor")
    if neighbor.get("saved_mode", {}).get("sha256") != first["eigenpair"]["vector_sha256"]:
        raise ValueError("neighbor projection used a different first mode")
    field_path = directory.parent / "spatial_423" / "m96-423.npy"
    field_result = _field_result(field_path)
    field_hash = sha256(field_path)
    for kind, report in (("first", first), ("neighbor", neighbor)):
        if report["input"]["sha256"] != field_hash:
            raise ValueError(f"{kind}-423 used a different field")
    if field_result["p"] != P or field_result["fine_diagnostic_p"] != 5 * N:
        raise ValueError("assembled field provenance does not match N423")
    old = _read(REPO_ROOT / "reports/bressloff-spatial-modes-387.json")
    relative = {}
    for kind, current in (("first", first), ("neighbor", neighbor)):
        relative[f"{kind}_387_to_423"] = rate_budget.differences(
            old[kind]["eigenpair"]["shifted_rate"], current["eigenpair"]["shifted_rate"],
            old[kind]["eigenpair"]["independent_check"]["metric_residual"],
            current["eigenpair"]["independent_check"]["metric_residual"])
    result = {
        "format": FORMAT, "model_family": first["model_family"], "source_key": first["source_key"],
        "implementation_status": "assembled verified N423 spatial modes",
        "public_claim_level": "conditional numerical diagnostic", "rights_status": "generated summary metrics only",
        "calibration_claim_allowed": False, "stability_claim_allowed": False, "status": "assembled",
        "n": N, "m": M, "p": P, "q": Q, "mu": MU, "bias": BIAS, "shift": list(SHIFT),
        "aperture_nodes": ORDER, "response_grid": RESPONSE_GRID, "field_provenance_grid": FIELD_PROVENANCE_GRID,
        "first": first, "neighbor": neighbor, "relative_rate_differences": relative,
        "cross_budget": {"status": "ready_for_spatial_step", "denominator": "finer_rate_magnitude",
                         "integration_included": False},
        "unresolved_limits": ["The observed modes are not a full spectral certificate.",
                               "No continuum, stability, calibration, or mode-transfer claim follows."],
        "reproducible_cli": "python tools/bressloff_spatial_modes_423.py --assemble Figure38-120/spatial_modes_423 --report reports/bressloff-spatial-modes-423.json",
    }
    return _write(result, report_path) if report_path else result


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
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
    return parser


def main():
    args = build_parser().parse_args()
    if args.first:
        result = run_first(args.input, args.warm, args.out, args.report, args.max_seconds)
    elif args.neighbor:
        result = run_neighbor(args.input, args.saved, args.warm, args.out, args.report, args.max_seconds)
    else:
        result = assemble(args.assemble, args.report)
    print(json.dumps({"status": result["status"]}, indent=2))


if __name__ == "__main__":
    main()
