"""Callable, guarded Figure38-123 angular N459/M120 workflow.

The first mode supplies the direction removed in the neighbor solve.
Assembly verifies the input field, warm starts, vectors and both sidecars.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
import time
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
from scipy.signal import resample

N, SOURCE_M, M, P = 459, 96, 120, 1377
Q = 1.0036017573926368
MU = 0.9953930048807454
BIAS = 0.01
SHIFT = (0.009003755154396532, 0.004017676080134898)
EXPECTED_INPUT_SHA256 = "6dfe90ff6f97613deb3012dccc2f3e7c71f9770a9bc7082f0a1efa4d0de58e2a"
EXPECTED_APERTURE_NODES = 4349
TARGET = 1e-11
MAX_SECONDS = 9000.0
FORMAT = "bressloff-angular-modes-459-v1"
OUTPUT_DIR = Path("Figure38-123/angular_modes_459")
PAUSE_NAMES = (Path("Figure38-122/PAUSE"), Path("Figure38-123/PAUSE"))


def _repo_tools():
    value = os.environ.get("BRESSLOFF_TOOLS")
    if value and Path(value).is_dir():
        return Path(value).resolve()
    for entry in sys.path:
        path = Path(entry).resolve()
        if (path / "bressloff_angular_modes_279.py").is_file():
            return path
    raise ImportError("actual repo tools directory is not on PYTHONPATH")


def _isolated(name, filename):
    tools = _repo_tools()
    spec = importlib.util.spec_from_file_location(name, tools / filename)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot isolate {filename}")
    module = importlib.util.module_from_spec(spec)
    inserted = str(tools) not in sys.path
    if inserted:
        sys.path.insert(0, str(tools))
    try:
        spec.loader.exec_module(module)
    finally:
        if inserted:
            sys.path.remove(str(tools))
    return module


def source_modules():
    """Load, without copying or editing, the 1.19 and 1.22 implementations."""
    return (_isolated("_bressloff_angular_modes_279", "bressloff_angular_modes_279.py"),
            _isolated("_bressloff_spatial_modes_459", "bressloff_spatial_modes_459.py"))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check_pause(*markers):
    for marker in markers:
        if Path(marker).exists():
            raise RuntimeError(f"paused: {marker}")


def _finite_max(document, key):
    value = document.get(key, {}).get("max", np.inf)
    return bool(np.isfinite(value) and 0 <= float(value) <= TARGET)


def axial_interpolate(value, target_m=M):
    """Real periodic M96->M120 interpolation with explicit real Nyquist handling."""
    array = np.asarray(value)
    if array.ndim != 3 or array.shape[-1] != SOURCE_M or array.dtype != np.float64:
        raise ValueError("expected float64 N-by-N-by-96 warm vector")
    if not np.isfinite(array).all() or not np.any(array):
        raise ValueError("warm vector must be finite and nonzero")
    result = resample(array, target_m, axis=-1).astype(np.float64, copy=False)
    if not np.isfinite(result).all():
        raise ValueError("angular interpolation produced non-finite values")
    return result


def axial_projection_error(source, refined):
    source, refined = np.asarray(source, dtype=np.float64), np.asarray(refined, dtype=np.float64)
    back = resample(refined, SOURCE_M, axis=-1)
    scale = max(1.0, float(np.max(np.abs(source))))
    return {"max": float(np.max(np.abs(back - source)) / scale),
            "nyquist_convention": "real_rfft_even_length_split"}


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _reference_pair(report, kind):
    pair = report.get(kind, {}).get("eigenpair") if isinstance(report.get(kind), dict) else None
    if pair is None and isinstance(report.get("runs"), dict):
        pair = report["runs"].get(str(N), {}).get("eigenpair")
    if not isinstance(pair, dict) or not isinstance(pair.get("vector_sha256"), str):
        raise ValueError(f"reference report has no verified {kind} N459 eigenpair")
    return pair


def verify_warm_vector(path, kind, reference_report):
    if kind not in ("first", "neighbor"):
        raise ValueError("kind must be first or neighbor")
    vector = np.load(path, allow_pickle=False)
    if vector.shape != (N, N, SOURCE_M) or vector.dtype != np.float64 or not np.isfinite(vector).all():
        raise ValueError("warm vector must be finite float64 N459 x N459 x M96")
    expected = _reference_pair(_read(reference_report), kind)["vector_sha256"]
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"{kind} warm vector hash is not verified by the reference report")
    return {"file": Path(path).name, "sha256": actual,
            "shape": list(vector.shape), "source_n": N, "source_m": SOURCE_M}


def validate_input(field_path, result_path=None):
    """Validate the M120 stationary field and adjacent result.json."""
    field_path = Path(field_path)
    result_path = Path(result_path or field_path.with_name("result.json"))
    if not field_path.is_file() or not result_path.is_file():
        raise ValueError("M120 field and adjacent result.json are required")
    result = _read(result_path)
    actual = sha256(field_path)
    required = {"input_sha256", "output_sha256", "n", "m", "p", "q", "mu", "bias",
                "aperture_nodes", "fresh_map_validation", "fine_residual_diagnostic",
                "stationary_solve_performed", "metadata", "false_claims"}
    if (not required.issubset(result) or result.get("input_sha256") != EXPECTED_INPUT_SHA256
            or result.get("output_sha256") != actual or result.get("n") != N
            or result.get("m") != M or result.get("p") != P or result.get("q") != Q
            or result.get("mu") != MU or result.get("bias") != BIAS
            or result.get("aperture_nodes") != EXPECTED_APERTURE_NODES
            or result.get("output_written") is not True
            or result.get("fine_diagnostic_p") != 5 * N or result.get("source_m") != SOURCE_M
            or result.get("calibration_claim_allowed") is not False
            or result.get("stability_claim_allowed") is not False
            or result.get("shift", [0.0, 0.0]) != [0.0, 0.0]
            or result.get("stationary_solve_performed") is not True
            or not isinstance(result.get("false_claims"), list)
            or not _finite_max(result, "fresh_map_validation")
            or not _finite_max(result, "fine_residual_diagnostic")):
        raise ValueError("M120 input result.json is incomplete, stale, or mismatched")
    field = np.load(field_path, allow_pickle=False)
    if field.shape != (N, N, M) or field.dtype != np.float64 or not np.isfinite(field).all():
        raise ValueError("input must be finite float64 N459 x N459 x M120")
    return field, actual, result


def _atomic_bytes(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data); stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _atomic_json(path, document):
    _atomic_bytes(path, (json.dumps(document, indent=2, allow_nan=False) + "\n").encode())


def _atomic_npy(path, array):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".npy", dir=path.parent)
    os.close(fd)
    try:
        np.save(temporary, np.asarray(array, dtype=np.float64), allow_pickle=False)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _status(path, state, **extra):
    document = {"format": FORMAT, "state": state, "updated_unix": time.time(),
                "threads": 1, **extra}
    _atomic_json(path, document)
    return document


def _configured_solver():
    solver, _ = source_modules()
    saved = {name: getattr(solver, name) for name in
             ("N", "M", "P", "ORDER", "RESIDUAL_TARGET", "SOLVE_TIMEOUT_SECONDS")}
    solver.N, solver.M, solver.P, solver.ORDER = N, M, P, EXPECTED_APERTURE_NODES
    solver.RESIDUAL_TARGET, solver.SOLVE_TIMEOUT_SECONDS = TARGET, MAX_SECONDS
    return solver, saved


def _restore_solver(solver, saved):
    for name, value in saved.items():
        setattr(solver, name, value)


def _pause_operator(operator, pause_markers):
    original = operator.apply
    def checked(value):
        check_pause(*pause_markers)
        return original(value)
    operator.apply = checked
    return operator


def _validate_pair(kind, row, vector, input_hash, warm_hash):
    if not isinstance(row, dict) or vector is None:
        raise ValueError(f"{kind} solver returned no verified pair")
    checks = row.get("independent_check", {})
    needed = ["physical_residual", "metric_residual"]
    needed += ["eigen_residual"] if kind == "first" else ["projected_residual", "original_full_unprojected_residual", "d_weighted_orthogonality"]
    for key in needed:
        limit = 1e-10 if key == "d_weighted_orthogonality" else TARGET
        value = row.get(key, np.inf) if key in row else checks.get(key, np.inf)
        if not np.isfinite(value) or value < 0 or value >= limit:
            raise ValueError(f"{kind} residual/orthogonality exceeds target: {key}")
    vector = np.asarray(vector, dtype=np.float64)
    if vector.shape != (N, N, M) or not np.isfinite(vector).all():
        raise ValueError(f"{kind} output must be finite float64 N459 x N459 x M120")
    row["vector_norm"] = float(np.linalg.norm(vector))
    if not np.isfinite(row["vector_norm"]) or abs(row["vector_norm"] - 1.0) > 1e-8:
        raise ValueError(f"{kind} output vector is not unit normalized")
    rate = row.get("shifted_rate")
    try:
        rate_finite = np.isfinite(float(rate))
    except (TypeError, ValueError):
        rate_finite = False
    if not rate_finite:
        raise ValueError(f"{kind} shifted rate is non-finite")
    row["vector_sha256"] = None
    return vector, row


REFERENCE_REPORT = "reports/bressloff-spatial-modes-459.json"
LIMITS = ["Only two targeted modes were checked at a single nonzero shift.",
          "No spectral completeness, stability, calibration or continuum claim follows."]


def reproduction(kind):
    common = (f"python tools/bressloff_angular_modes_459.py --{kind}"
              " --input Figure38-123/angular_459/m120-459.npy"
              f" --reference-report {REFERENCE_REPORT}")
    if kind == "assemble":
        return common + " --report reports/bressloff-angular-modes-459.json"
    return common + f" --warm Figure38-122/spatial_modes_459/{kind}-459.npy"


def _sidecar(kind, status, input_hash, warm_meta, row=None, output_written=False):
    return {"format": FORMAT, "model_family": "bressloff_orientation_hypercolumn",
            "source_key": "bressloff-2001", "implementation_status": "N459 M120 weak-shift mode refinement",
            "public_claim_level": "conditional numerical diagnostic", "rights_status": "generated summary metrics only",
            "calibration_claim_allowed": False, "stability_claim_allowed": False,
            "status": status, "input": {"file": "m120-459.npy", "sha256": input_hash,
            "shape": [N, N, M], "dtype": "float64"}, "warm_start": warm_meta,
            "n": N, "m": M, "p": P, "q": Q, "mu": MU, "bias": BIAS,
            "shift": list(SHIFT), "aperture_nodes": EXPECTED_APERTURE_NODES,
            "response_grid": "3N", "field_provenance_grid": "5N",
            "operator": "isolated bressloff_angular_modes_279 configured N459/M120/P1377",
            "target_residual": TARGET, "eigenpair": row, "output_written": output_written,
            "phase": kind, "kind": kind,
            "false_claim_flags": {"calibration_claim_allowed": False,
                                   "stability_claim_allowed": False,
                                   "source_figure_claim_allowed": False},
            "reproducible_cli": reproduction(kind),
            "false_claims": LIMITS}


def _validate_vector_file(path, expected_shape=(N, N, M)):
    vector = np.load(path, allow_pickle=False)
    if vector.shape != expected_shape or vector.dtype != np.float64 or not np.isfinite(vector).all():
        raise ValueError("mode output has wrong shape, dtype, or non-finite values")
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or abs(norm - 1.0) > 1e-8:
        raise ValueError("mode output is not unit normalized")
    return vector


def _validate_row(kind, row):
    def finite(value):
        try:
            return bool(np.isfinite(float(value)))
        except (TypeError, ValueError):
            return False
    if not isinstance(row, dict) or not finite(row.get("shifted_rate", np.nan)):
        raise ValueError(f"{kind} sidecar has no finite shifted rate")
    eigenvalue = row.get("eigenvalue_two_I_plus_J")
    try:
        eigenvalue_finite = np.isfinite(np.asarray(eigenvalue, dtype=float)).all()
    except (TypeError, ValueError):
        eigenvalue_finite = False
    if (not isinstance(eigenvalue, list) or len(eigenvalue) != 2 or not eigenvalue_finite):
        raise ValueError(f"{kind} sidecar has no finite eigenvalue")
    if abs(float(eigenvalue[0]) - 2.0 - float(row["shifted_rate"])) > 1e-14 or abs(float(eigenvalue[1])) >= TARGET:
        raise ValueError(f"{kind} shifted rate disagrees with eigenvalue")
    checks = row.get("independent_check")
    if not isinstance(checks, dict):
        raise ValueError(f"{kind} independent checks are missing")
    required = ["physical_residual", "metric_residual"]
    required += ["eigen_residual"] if kind == "first" else ["projected_residual", "original_full_unprojected_residual", "d_weighted_orthogonality"]
    for key in required:
        value = (checks if key in ("physical_residual", "metric_residual") else row).get(key, np.nan)
        limit = 1e-10 if key == "d_weighted_orthogonality" else TARGET
        if not finite(value) or float(value) < 0 or float(value) >= limit:
            raise ValueError(f"{kind} check failed: {key}")
    if not finite(row.get("vector_norm", np.nan)) or abs(float(row["vector_norm"]) - 1.0) > 1e-8:
        raise ValueError(f"{kind} sidecar vector norm is invalid")


def validate_sidecar(sidecar_path, kind, output_path, *, input_hash=None, reference_report=None):
    """Validate complete sidecar/output linkage without constructing an operator."""
    document = _read(sidecar_path)
    if (document.get("status") != "converged" or document.get("output_written") is not True
            or document.get("stability_claim_allowed") is not False
            or document.get("calibration_claim_allowed") is not False
            or document.get("response_grid") != "3N" or document.get("field_provenance_grid") != "5N"
            or document.get("phase") != kind or document.get("kind") != kind
            or document.get("n") != N or document.get("m") != M or document.get("p") != P
            or document.get("q") != Q or document.get("mu") != MU or document.get("bias") != BIAS
            or document.get("shift") != list(SHIFT) or document.get("aperture_nodes") != EXPECTED_APERTURE_NODES
            or document.get("target_residual") != TARGET):
        raise ValueError(f"{kind} sidecar metadata mismatch")
    flags = document.get("false_claim_flags")
    if (not isinstance(flags, dict) or any(flags.get(key) is not False for key in
            ("calibration_claim_allowed", "stability_claim_allowed", "source_figure_claim_allowed"))):
        raise ValueError(f"{kind} false-claim flags are unsafe")
    input_document = document.get("input", {})
    warm_document = document.get("warm_start", {})
    pair = document.get("eigenpair")
    if (not isinstance(input_document.get("sha256"), str)
            or not isinstance(warm_document.get("sha256"), str)
            or input_document.get("shape") != [N, N, M]
            or input_document.get("dtype") != "float64"
            or warm_document.get("shape") != [N, N, SOURCE_M]
            or warm_document.get("source_n") != N
            or warm_document.get("source_m") != SOURCE_M
            or not isinstance(pair, dict) or not isinstance(pair.get("vector_sha256"), str)):
        raise ValueError(f"{kind} sidecar hashes are missing")
    if input_hash is not None and input_document["sha256"] != input_hash:
        raise ValueError(f"{kind} sidecar input hash mismatch")
    if reference_report is not None:
        expected = _reference_pair(_read(reference_report), kind)["vector_sha256"]
        if warm_document["sha256"] != expected:
            raise ValueError(f"{kind} warm hash is not linked to the reference report")
    output = _validate_vector_file(output_path)
    if sha256(output_path) != pair["vector_sha256"]:
        raise ValueError(f"{kind} output hash mismatch")
    if abs(float(pair.get("vector_norm", np.nan)) - 1.0) > 1e-8:
        raise ValueError(f"{kind} sidecar norm mismatch")
    _validate_row(kind, pair)
    return document


def run_first(field_path, warm_path, reference_report, output_dir, status_path,
              pause_markers=PAUSE_NAMES, max_seconds=MAX_SECONDS, solver=None):
    check_pause(*pause_markers)
    field, input_hash, field_result = validate_input(field_path)
    warm_meta = verify_warm_vector(warm_path, "first", reference_report)
    output_dir, status_path = Path(output_dir), Path(status_path)
    existing = output_dir / "first-459.json"
    if existing.is_file() and _read(existing).get("status") == "converged":
        raise ValueError("verified first solve already exists; refusing to rerun it")
    _status(status_path, "running", phase="first", input_sha256=input_hash)
    solver, saved = (solver, None) if solver is not None else _configured_solver()
    try:
        check_pause(*pause_markers)
        operator = _pause_operator(solver.AngularModes279(field, max_seconds=max_seconds), pause_markers)
        warm = solver.interpolate_axial_seed(np.load(warm_path, allow_pickle=False)).ravel()
        solve_status, row, vector = solver._solve_first(field, operator, warm, max_seconds)
        if solve_status != "converged":
            raise RuntimeError(f"first solver did not converge: {solve_status}")
        vector, row = _validate_pair("first", row, vector, input_hash, warm_meta["sha256"])
        output = output_dir / "first-459.npy"
        _atomic_npy(output, vector)
        row["vector_sha256"] = sha256(output)
        document = _sidecar("first", "converged", input_hash, warm_meta, row, True)
        _atomic_json(output_dir / "first-459.json", document)
        validate_sidecar(output_dir / "first-459.json", "first", output,
                         input_hash=input_hash, reference_report=reference_report)
        _status(status_path, "first_verified", phase="first", output_sha256=row["vector_sha256"])
        return document
    except Exception as exc:
        _status(status_path, "failed", phase="first", error=str(exc))
        raise
    finally:
        if saved is not None:
            _restore_solver(solver, saved)


def run_neighbor(field_path, warm_path, reference_report, output_dir, status_path,
                 pause_markers=PAUSE_NAMES, max_seconds=MAX_SECONDS, solver=None):
    check_pause(*pause_markers)
    field, input_hash, _ = validate_input(field_path)
    warm_meta = verify_warm_vector(warm_path, "neighbor", reference_report)
    output_dir, status_path = Path(output_dir), Path(status_path)
    first_path, first_report_path = output_dir / "first-459.npy", output_dir / "first-459.json"
    if not first_path.is_file() or not first_report_path.is_file():
        raise ValueError("neighbor requires the verified first-459.npy and first-459.json")
    first_report = validate_sidecar(first_report_path, "first", first_path,
                                    input_hash=input_hash, reference_report=reference_report)
    first = np.load(first_path, allow_pickle=False)
    _status(status_path, "running", phase="neighbor", input_sha256=input_hash)
    solver, saved = (solver, None) if solver is not None else _configured_solver()
    try:
        check_pause(*pause_markers)
        operator = _pause_operator(solver.AngularModes279(field, max_seconds=max_seconds), pause_markers)
        warm = np.load(warm_path, allow_pickle=False)
        solve_status, row, vector = solver._solve_neighbor(field, operator, first, warm, max_seconds)
        if solve_status != "converged":
            raise RuntimeError(f"neighbor solver did not converge: {solve_status}")
        vector, row = _validate_pair("neighbor", row, vector, input_hash, warm_meta["sha256"])
        output = output_dir / "neighbor-459.npy"
        _atomic_npy(output, vector)
        row["vector_sha256"] = sha256(output)
        document = _sidecar("neighbor", "converged", input_hash, warm_meta, row, True)
        document["saved_mode"] = {"file": first_path.name, "sha256": sha256(first_path)}
        _atomic_json(output_dir / "neighbor-459.json", document)
        validate_sidecar(output_dir / "neighbor-459.json", "neighbor", output,
                         input_hash=input_hash, reference_report=reference_report)
        _status(status_path, "neighbor_verified", phase="neighbor", output_sha256=row["vector_sha256"])
        return document
    except Exception as exc:
        _status(status_path, "failed", phase="neighbor", error=str(exc))
        raise
    finally:
        if saved is not None:
            _restore_solver(solver, saved)


def assemble(output_dir, report_path, status_path, *, input_path=None, reference_report=None):
    output_dir, report_path, status_path = Path(output_dir), Path(report_path), Path(status_path)
    if input_path is None:
        raise ValueError("aggregate requires the stationary field")
    _, input_hash, _ = validate_input(input_path)
    if reference_report is None:
        raise ValueError("aggregate requires --reference-report")
    first = validate_sidecar(output_dir / "first-459.json", "first", output_dir / "first-459.npy",
                             input_hash=input_hash, reference_report=reference_report)
    neighbor = validate_sidecar(output_dir / "neighbor-459.json", "neighbor", output_dir / "neighbor-459.npy",
                                input_hash=input_hash, reference_report=reference_report)
    if neighbor.get("saved_mode", {}).get("sha256") != first.get("eigenpair", {}).get("vector_sha256"):
        raise ValueError("neighbor did not use the verified first mode")
    if neighbor.get("saved_mode", {}).get("file") != "first-459.npy":
        raise ValueError("neighbor saved-mode filename mismatch")
    result = {"format": FORMAT, "model_family": "bressloff_orientation_hypercolumn",
              "source_key": "bressloff-2001", "implementation_status": "assembled verified N459 angular modes",
              "public_claim_level": "conditional numerical diagnostic", "rights_status": "generated summary metrics only",
              "calibration_claim_allowed": False, "stability_claim_allowed": False, "status": "assembled",
              "n": N, "m": M, "p": P, "q": Q, "mu": MU, "bias": BIAS,
              "shift": list(SHIFT), "aperture_nodes": EXPECTED_APERTURE_NODES,
              "response_grid": "3N", "field_provenance_grid": "5N", "first": first, "neighbor": neighbor,
              "cross_budget": {"status": "solver_only", "schema": "relative_rate_differences",
                               "denominator": "finer_rate_magnitude", "integration_included": False,
                               "solver_residuals_separate": True, "integration_uncertainty_separate": True},
              "phase": "assemble", "kind": "aggregate",
              "false_claim_flags": {"calibration_claim_allowed": False,
                                     "stability_claim_allowed": False,
                                     "source_figure_claim_allowed": False},
              "false_claims": LIMITS, "reproducible_cli": reproduction("assemble"),
              "input_sha256": input_hash, "reference_report": REFERENCE_REPORT}
    _atomic_json(report_path, result)
    _status(status_path, "assembled", phase="assemble", report=str(report_path))
    return result


def preparation_contract(input_path="Figure38-123/angular_459/m120-459.npy"):
    return {"format": FORMAT, "model_family": "bressloff_orientation_hypercolumn",
            "source_key": "bressloff-2001", "implementation_status": "1.23 callable preparation",
            "public_claim_level": "conditional numerical diagnostic", "rights_status": "generated summary metrics only",
            "stationary_solve_performed": False, "output_sha256": None, "input_sha256": EXPECTED_INPUT_SHA256,
            "n": N, "m": M, "p": P, "q": Q, "mu": MU, "bias": BIAS,
            "aperture_nodes": EXPECTED_APERTURE_NODES, "fresh_map_validation": {"max": None},
            "fine_residual_diagnostic": {"max": None}, "metadata": {"input": input_path,
            "warm_m": SOURCE_M, "interpolation": "real_rfft_even_length_split", "target_residual": TARGET,
            "max_seconds_per_solve": MAX_SECONDS, "solver_order": "first_then_neighbor", "threads": 1},
            "false_claims": ["No N459/M120 mode has been computed.",
                             "No spectral, stability, calibration, continuum, or source-figure claim follows.",
                             "Residual fields are null until a future verified run writes them."],
            "warm_reference": "reports/bressloff-spatial-modes-459.json",
            "destinations": {"first": "Figure38-123/angular_modes_459/first-459.npy",
                             "neighbor": "Figure38-123/angular_modes_459/neighbor-459.npy",
                             "sidecars": ["Figure38-123/angular_modes_459/first-459.json",
                                          "Figure38-123/angular_modes_459/neighbor-459.json"],
                             "aggregate": "reports/bressloff-angular-modes-459.json"},
            "memory_estimate": {"m120_field_gib": N * N * M * 8 / 2**30, "peak_ceiling_gib": 11.0,
                                "assessment": "conditional on bounded Krylov basis and streamed checks"}}


def mode_contract(kind):
    if kind not in ("first", "neighbor"):
        raise ValueError("kind must be first or neighbor")
    residuals = {"physical_residual": None, "metric_residual": None}
    residuals.update({"eigen_residual": None} if kind == "first" else
                     {"projected_residual": None, "original_full_unprojected_residual": None,
                      "d_weighted_orthogonality": None})
    return {"format": FORMAT, "status": "interface_ready_no_run", "kind": kind,
            "n": N, "m": M, "p": P, "aperture_nodes": EXPECTED_APERTURE_NODES,
            "target_residual": TARGET, "input_sha256": EXPECTED_INPUT_SHA256,
            "output_sha256": None, "residuals": residuals, "output_written": False,
            "stationary_solve_performed": False, "false_claims": preparation_contract()["false_claims"]}


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--contract", action="store_true")
    group.add_argument("--first", action="store_true")
    group.add_argument("--neighbor", action="store_true")
    group.add_argument("--assemble", action="store_true")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--result", type=Path)
    parser.add_argument("--warm", type=Path)
    parser.add_argument("--reference-report", type=Path)
    parser.add_argument("--out-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--report", type=Path, default=Path("reports/bressloff-angular-modes-459.json"))
    parser.add_argument("--status", type=Path, default=OUTPUT_DIR / "status.json")
    parser.add_argument("--pause-122", type=Path, default=PAUSE_NAMES[0])
    parser.add_argument("--pause-123", type=Path, default=PAUSE_NAMES[1])
    parser.add_argument("--max-seconds", type=float, default=MAX_SECONDS)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.contract:
        print(json.dumps(preparation_contract(), indent=2, allow_nan=False)); return 0
    pauses = (args.pause_122, args.pause_123)
    if args.max_seconds <= 0 or args.max_seconds > MAX_SECONDS:
        raise SystemExit("--max-seconds must be positive and no greater than 9000")
    if args.first:
        if args.input is None or args.warm is None or args.reference_report is None:
            raise SystemExit("--input, --warm, and --reference-report are required with --first")
        result = run_first(args.input, args.warm, args.reference_report, args.out_dir, args.status, pauses, args.max_seconds)
    elif args.neighbor:
        if args.input is None or args.warm is None or args.reference_report is None:
            raise SystemExit("--input, --warm, and --reference-report are required with --neighbor")
        result = run_neighbor(args.input, args.warm, args.reference_report, args.out_dir, args.status, pauses, args.max_seconds)
    else:
        if args.input is None or args.reference_report is None:
            raise SystemExit("--input and --reference-report are required with --assemble")
        result = assemble(args.out_dir, args.report, args.status,
                          input_path=args.input, reference_report=args.reference_report)
    print(json.dumps({"status": result.get("status"), "output_written": result.get("output_written")}, indent=2))
    return 0


if __name__ == "__main__":
    main()
