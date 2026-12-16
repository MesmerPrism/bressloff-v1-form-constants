"""N459/M96 weak-shift mode adapter; importing this module never solves."""
import argparse
import hashlib
import importlib.util
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np
import bressloff_angular_krylov as angular_krylov
import bressloff_continuum as continuum
import bressloff_rate_budget as rate_budget
from bressloff_angular_rate import BIAS, MU, Q, SHIFT

N, M, P, WARM_N = 459, 96, 1377, 423
TARGET, MAX_SECONDS = 1e-11, 7200.0
ORDER = int(continuum.schedule(Q, N)["nodes"])
RESPONSE_GRID, FIELD_PROVENANCE_GRID = "3N", "5N"
FORMAT = "bressloff-spatial-modes-459-v1"
REPO_ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("_bressloff_spatial_modes_351_solver",
                                               Path(__file__).with_name("bressloff_spatial_modes_351.py"))
if _spec is None or _spec.loader is None:
    raise ImportError("unable to load N351 solver core")
solver = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(solver)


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


def validate_parameters(*, q=Q, mu=MU, bias=BIAS, shift=SHIFT,
                        target=TARGET):
    try:
        valid_shift = tuple(float(x) for x in shift)
    except (TypeError, ValueError):
        raise ValueError("N459 weak shift must be two finite values") from None
    if (q != Q or mu != MU or bias != BIAS or target != TARGET
            or valid_shift != tuple(SHIFT)
            or not np.isfinite(valid_shift).all() or valid_shift == (0.0, 0.0)):
        raise ValueError("N459 parameters must match the verified weak shift")
    schedule = continuum.schedule(q, N)
    if int(schedule["nodes"]) != ORDER:
        raise ValueError("N459 schedule(Q,459) node count changed")
    return schedule


def _residual_ok(value, upper, inclusive=False):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return False
    return bool(np.isfinite(value) and value >= 0 and
                (value <= upper if inclusive else value < upper))


def expected_warm_hash(kind):
    if kind not in ("first", "neighbor"):
        raise ValueError("kind must be first or neighbor")
    return _read(REPO_ROOT / "reports/bressloff-spatial-modes-423.json")[kind]["eigenpair"]["vector_sha256"]


def preparation_contract():
    schedule = validate_parameters()
    field_bytes = N * N * M * np.dtype(np.float64).itemsize
    return {
        "format": FORMAT, "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001", "implementation_status": "N459 M96 adapter",
        "public_claim_level": "conditional numerical diagnostic",
        "rights_status": "generated summary metrics only", "calibration_claim_allowed": False,
        "stability_claim_allowed": False, "status": "interface_ready_no_run",
        "n": N, "m": M, "p": P, "warm_n": WARM_N, "q": Q, "mu": MU, "bias": BIAS,
        "shift": list(SHIFT), "aperture_nodes": ORDER, "schedule": schedule,
        "response_grid": RESPONSE_GRID, "field_provenance_grid": FIELD_PROVENANCE_GRID,
        "target_residual": TARGET,
        "warm_sources": {"first": "Figure38-120/spatial_modes_423/first-423.npy",
                          "neighbor": "Figure38-120/spatial_modes_423/neighbor-423.npy"},
        "corrected_field": "Figure38-122/spatial_459/m96-459.npy",
        "memory_estimate": {"field_bytes": field_bytes, "field_mib": field_bytes / 2**20,
                             "arnoldi_columns_note": "12 double real Arnoldi columns alone are approximately 1.6 GB",
                             "peak_bytes_conservative": 6500000000, "peak_gib_conservative": 6500000000 / 2**30,
                             "basis": "N459 Krylov workspace, field, streamed checks, and temporaries; N387 exceeded 4 GB"},
        "cross_budget": {"status": "solver_only", "schema": "relative_rate_differences",
                         "denominator": "finer_rate_magnitude", "integration_included": False,
                         "solver_residuals_separate": True, "integration_uncertainty_separate": True},
        "unresolved_limits": ["No N459 field or mode result is implied until commands are run.",
                               "This is not a full spectral, stability, calibration, or continuum certificate."]}


def mode_contract(kind, field_name, warm_name):
    if kind not in ("first", "neighbor"):
        raise ValueError("kind must be first or neighbor")
    return {"format": FORMAT, "model_family": "bressloff_orientation_hypercolumn",
            "source_key": "bressloff-2001", "implementation_status": f"N459 M96 {kind} spatial mode refinement",
            "public_claim_level": "conditional numerical diagnostic", "rights_status": "generated summary metrics only",
            "calibration_claim_allowed": False, "stability_claim_allowed": False, "status": "interface_ready_no_run",
            "input": {"file": Path(field_name).name, "sha256": None, "shape": [N, N, M], "dtype": "float64"},
            "warm_start": {"file": Path(warm_name).name, "sha256": None, "shape": [WARM_N, WARM_N, M], "source_n": WARM_N},
            "n": N, "m": M, "p": P, "q": Q, "mu": MU, "bias": BIAS, "shift": list(SHIFT),
            "aperture_nodes": ORDER, "response_grid": RESPONSE_GRID, "field_provenance_grid": FIELD_PROVENANCE_GRID,
            "target_residual": TARGET, "eigenpair": None, "output_written": False,
            "cross_budget": preparation_contract()["cross_budget"],
            "reproducible_cli": f"python tools/bressloff_spatial_modes_459.py --{kind}"}


def _field_result(field_path, result_path=None):
    field_path, result_path = Path(field_path), (Path(result_path) if result_path else Path(field_path).parent / "result.json")
    if not field_path.is_file() or not result_path.is_file():
        raise ValueError("N459 stationary field and adjacent result.json are required")
    result = _read(result_path)
    try:
        field_shift = np.asarray(result.get("shift", [0.0, 0.0]), dtype=float)
    except (TypeError, ValueError):
        raise ValueError("N459 stationary field shift must be absent or zero") from None
    if field_shift.shape != (2,) or not np.isfinite(field_shift).all() or not np.array_equal(field_shift, [0.0, 0.0]):
        raise ValueError("N459 stationary field must be unshifted")
    prior = _read(REPO_ROOT / "reports/bressloff-spatial-423.json")
    valid = (result.get("stationary_solve_performed") is True and result.get("output_sha256") == sha256(field_path)
             and isinstance(result.get("input_sha256"), str) and result["input_sha256"] == prior.get("output_sha256")
             and result.get("n") == N and result.get("m") == M and result.get("p") == P
             and result.get("q") == Q and result.get("mu") == MU and result.get("bias") == BIAS
             and result.get("fine_diagnostic_p") == 5 * N and result.get("aperture_nodes") == ORDER
             and result.get("schedule", {}).get("nodes") == ORDER)
    if not valid:
        raise ValueError("N459 field result is incomplete, stale, or mismatched")
    if any(not _residual_ok(result.get(key, {}).get("max", np.inf), 1e-12, True)
           for key in ("fresh_map_validation", "fine_residual_diagnostic")):
        raise ValueError("N459 field independent 3N/5N residual exceeds target")
    return result


def validate_field(field_path):
    field = np.load(field_path, allow_pickle=False)
    if field.shape != (N, N, M) or field.dtype != np.float64 or not np.isfinite(field).all():
        raise ValueError("field must be finite float64 N459 x N459 x M96")
    _field_result(field_path)
    return field


def validate_field_sidecar(sidecar_path, field_path):
    return _field_result(field_path, sidecar_path)


def validate_warm(warm_path, kind):
    warm = np.load(warm_path, allow_pickle=False)
    if warm.shape != (WARM_N, WARM_N, M) or warm.dtype != np.float64 or not np.isfinite(warm).all():
        raise ValueError("warm start must be finite float64 N423 x N423 x M96")
    if sha256(warm_path) != expected_warm_hash(kind):
        raise ValueError("warm start does not match the verified N423 report")
    return warm


def _common(status, field_path, warm_path, row, kind, output_written):
    return {"format": FORMAT, "model_family": "bressloff_orientation_hypercolumn", "source_key": "bressloff-2001",
            "implementation_status": f"N459 M96 {kind} spatial mode refinement",
            "public_claim_level": "conditional numerical diagnostic", "rights_status": "generated summary metrics only",
            "calibration_claim_allowed": False, "stability_claim_allowed": False, "status": status,
            "input": {"file": Path(field_path).name, "sha256": sha256(field_path), "shape": [N, N, M], "dtype": "float64"},
            "warm_start": {"file": Path(warm_path).name, "sha256": sha256(warm_path), "shape": [WARM_N, WARM_N, M], "source_n": WARM_N},
            "n": N, "m": M, "p": P, "q": Q, "mu": MU, "bias": BIAS, "shift": list(SHIFT),
            "aperture_nodes": ORDER, "response_grid": RESPONSE_GRID, "field_provenance_grid": FIELD_PROVENANCE_GRID,
            "operator": "isolated bressloff_spatial_modes_351 Krylov/deflation core; N459 schedule",
            "target_residual": TARGET, "eigenpair": row, "output_written": output_written,
            "cross_budget": preparation_contract()["cross_budget"],
            "unresolved_limits": ["Targeted warm-start modes are not a full spectral certificate.", "No stability, continuum, or calibration claim follows."]}


@contextmanager
def _solver_configuration():
    names = ("N", "M", "P", "WARM_N", "TARGET", "MAX_SECONDS", "ORDER", "_warm_hash", "_common", "validate_field", "validate_warm")
    saved, orders = {name: getattr(solver, name) for name in names}, dict(angular_krylov.ORDERS)
    solver.N, solver.M, solver.P, solver.WARM_N = N, M, P, WARM_N
    solver.TARGET, solver.MAX_SECONDS, solver.ORDER = TARGET, MAX_SECONDS, ORDER
    solver._warm_hash, solver._common = expected_warm_hash, _common
    solver.validate_field, solver.validate_warm = validate_field, validate_warm
    angular_krylov.ORDERS[N] = ORDER
    try:
        yield
    finally:
        for name, value in saved.items():
            setattr(solver, name, value)
        angular_krylov.ORDERS.clear(); angular_krylov.ORDERS.update(orders)


def _write(document, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(document, indent=2, allow_nan=False) + "\n"); stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary): os.unlink(temporary)
    return document


def run_first(field_path, warm_path, output_path, report_path, max_seconds=MAX_SECONDS):
    validate_field(field_path); validate_warm(warm_path, "first")
    with _solver_configuration(): report = solver.run_first(field_path, warm_path, output_path, report_path, max_seconds)
    report["reproducible_cli"] = f"python tools/bressloff_spatial_modes_459.py --first --input Figure38-122/spatial_459/m96-459.npy --warm Figure38-120/spatial_modes_423/first-423.npy --out Figure38-122/spatial_modes_459/first-459.npy --report Figure38-122/spatial_modes_459/first-459.json --max-seconds {max_seconds:g}"
    return _write(report, report_path)


def _validate_mode_metadata(report, kind):
    if kind not in ("first", "neighbor"):
        raise ValueError("kind must be first or neighbor")
    rate = (report.get("eigenpair") or {}).get("shifted_rate")
    try:
        finite_rate = bool(np.isfinite(float(rate)))
    except (TypeError, ValueError):
        finite_rate = False
    if (report.get("q") != Q or report.get("mu") != MU
            or report.get("bias") != BIAS or report.get("target_residual") != TARGET
            or not finite_rate):
        raise ValueError("mode parameter or shifted-rate metadata mismatch")


def _validate_vector(output, kind):
    output = Path(output)
    if not output.is_file():
        raise ValueError("mode vector is missing")
    vector = np.load(output, allow_pickle=False)
    expected_shape = (N, N, M)
    if vector.shape != expected_shape or vector.dtype != np.float64 or not np.isfinite(vector).all():
        raise ValueError(f"{kind}-459 vector shape, dtype, or finiteness mismatch")
    return vector


def _validate_mode_report(report_path, kind, output_path):
    report_path, output_path = Path(report_path), Path(output_path)
    if not report_path.is_file():
        raise ValueError(f"missing specified {kind}-459 sidecar")
    report = _read(report_path)
    pair = report.get("eigenpair") or {}
    _validate_mode_metadata(report, kind)
    _validate_vector(output_path, kind)
    if (report.get("status") != "converged"
            or report.get("output_written") is not True
            or pair.get("vector_sha256") != sha256(output_path)):
        raise ValueError(f"{kind}-459 has no verified output")
    checks = pair.get("independent_check", {})
    if any(not _residual_ok(checks.get(key, np.inf), TARGET)
           for key in ("physical_residual", "metric_residual")):
        raise ValueError(f"{kind}-459 independent residual exceeds target")
    residuals = (("eigen_residual",) if kind == "first" else
                 ("projected_residual", "original_full_unprojected_residual"))
    if any(not _residual_ok(pair.get(key, np.inf), TARGET)
           for key in residuals):
        raise ValueError(f"{kind}-459 residual exceeds target")
    if (kind == "neighbor"
            and not _residual_ok(pair.get("d_weighted_orthogonality", np.inf), 1e-8)):
        raise ValueError("neighbor deflation check failed")
    provenance = (("n", N), ("m", M), ("p", P), ("aperture_nodes", ORDER))
    if (any(report.get(key) != value for key, value in provenance)
            or report.get("warm_start", {}).get("sha256") != expected_warm_hash(kind)):
        raise ValueError("mode provenance or warm-start hash mismatch")
    if (report.get("shift") != list(SHIFT)
            or report.get("response_grid") != RESPONSE_GRID
            or report.get("field_provenance_grid") != FIELD_PROVENANCE_GRID):
        raise ValueError("mode shift/grid metadata mismatch")
    return report


def _verified_pair(directory, kind):
    directory = Path(directory)
    report_path = directory / f"{kind}-459.json"
    output = directory / f"{kind}-459.npy"
    return _validate_mode_report(report_path, kind, output)


def _bind_verified_first(saved_path, field_path):
    saved_path, field_path = Path(saved_path), Path(field_path)
    first = _verified_pair(saved_path.parent, "first")
    if (not saved_path.is_file()
            or first["eigenpair"].get("vector_sha256") != sha256(saved_path)):
        raise ValueError("saved neighbor input is not the verified first vector")
    if first.get("input", {}).get("sha256") != sha256(field_path):
        raise ValueError("saved first mode was computed from a different field")
    return first


def run_neighbor(field_path, saved_path, warm_path, output_path, report_path, max_seconds=MAX_SECONDS):
    validate_field(field_path)
    validate_warm(warm_path, "neighbor")
    first_report = Path(saved_path).parent / "first-459.json"
    _bind_verified_first(saved_path, field_path)
    with _solver_configuration():
        report = solver.run_neighbor(
            field_path, saved_path, warm_path, output_path, report_path,
            max_seconds, first_report_path=first_report)
    report["reproducible_cli"] = (
        "python tools/bressloff_spatial_modes_459.py --neighbor "
        "--input Figure38-122/spatial_459/m96-459.npy "
        "--saved Figure38-122/spatial_modes_459/first-459.npy "
        "--warm Figure38-120/spatial_modes_423/neighbor-423.npy "
        "--out Figure38-122/spatial_modes_459/neighbor-459.npy "
        "--report Figure38-122/spatial_modes_459/neighbor-459.json "
        f"--max-seconds {max_seconds:g}")
    return _write(report, report_path)


def validate_mode_sidecar(sidecar_path, kind, output_path, *, field_path=None, warm_path=None, first_sidecar=None):
    report = _validate_mode_report(sidecar_path, kind, output_path)
    if field_path is not None and report["input"]["sha256"] != sha256(field_path):
        raise ValueError("mode input SHA mismatch")
    if warm_path is not None and report["warm_start"]["sha256"] != sha256(warm_path):
        raise ValueError("mode warm SHA mismatch")
    if kind == "neighbor":
        if first_sidecar is None:
            raise ValueError("neighbor requires the verified first sidecar")
        first = _read(first_sidecar)
        if report.get("saved_mode", {}).get("sha256") != (first.get("eigenpair") or {}).get("vector_sha256"):
            raise ValueError("neighbor saved-mode SHA mismatch")
    return report


def assemble(directory, report_path=None):
    directory = Path(directory); first, neighbor = _verified_pair(directory, "first"), _verified_pair(directory, "neighbor")
    if neighbor.get("saved_mode", {}).get("sha256") != first["eigenpair"]["vector_sha256"]: raise ValueError("neighbor used a different first mode")
    field = directory.parent / "spatial_459" / "m96-459.npy"; field_result = _field_result(field); field_hash = sha256(field)
    if field_result["fine_diagnostic_p"] != 5 * N or any(r["input"]["sha256"] != field_hash for r in (first, neighbor)): raise ValueError("field provenance mismatch")
    old = _read(REPO_ROOT / "reports/bressloff-spatial-modes-423.json")
    relative = {f"{kind}_423_to_459": rate_budget.differences(old[kind]["eigenpair"]["shifted_rate"], current["eigenpair"]["shifted_rate"], old[kind]["eigenpair"]["independent_check"]["metric_residual"], current["eigenpair"]["independent_check"]["metric_residual"]) for kind, current in (("first", first), ("neighbor", neighbor))}
    result = {"format": FORMAT, "model_family": first["model_family"], "source_key": first["source_key"], "implementation_status": "assembled verified N459 spatial modes", "public_claim_level": "conditional numerical diagnostic", "rights_status": "generated summary metrics only", "calibration_claim_allowed": False, "stability_claim_allowed": False, "status": "assembled", "n": N, "m": M, "p": P, "q": Q, "mu": MU, "bias": BIAS, "shift": list(SHIFT), "aperture_nodes": ORDER, "response_grid": RESPONSE_GRID, "field_provenance_grid": FIELD_PROVENANCE_GRID, "first": first, "neighbor": neighbor, "relative_rate_differences": relative, "cross_budget": preparation_contract()["cross_budget"], "unresolved_limits": ["Targeted modes are not a full spectral certificate.", "No integration, stability, continuum, or calibration claim follows."], "reproducible_cli": "python tools/bressloff_spatial_modes_459.py --assemble Figure38-122/spatial_modes_459 --report reports/bressloff-spatial-modes-459.json"}
    return _write(result, report_path) if report_path else result


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__); group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--first", action="store_true"); group.add_argument("--neighbor", action="store_true"); group.add_argument("--assemble", type=Path)
    parser.add_argument("--input", type=Path); parser.add_argument("--warm", type=Path); parser.add_argument("--saved", type=Path); parser.add_argument("--out", type=Path); parser.add_argument("--report", type=Path, required=True); parser.add_argument("--max-seconds", type=float, default=MAX_SECONDS)
    return parser


def main():
    args = build_parser().parse_args()
    if args.first: result = run_first(args.input, args.warm, args.out, args.report, args.max_seconds)
    elif args.neighbor: result = run_neighbor(args.input, args.saved, args.warm, args.out, args.report, args.max_seconds)
    else: result = assemble(args.assemble, args.report)
    print(json.dumps({"status": result["status"]}, indent=2))


if __name__ == "__main__": main()
