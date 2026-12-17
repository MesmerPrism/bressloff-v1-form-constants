"""Compact finite-grid translation-edge replay for Figure 38 study 1.25."""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh

WEAK_RADIUS = 0.009859479091980988
WEAK_SHIFT = (0.009003755154396532, 0.004017676080134898)
WEAK_SHIFT_ANGLE = 0.419707927114631
EDGE_RADII = (0.0105, 0.015)
RESIDUAL_TOL = 1e-9
ORTHOGONALITY_TOL = 1e-9
CONTROL_TOL = 1e-9
SOURCE = {
    21: {"field": "Figure38-120/schur_refinement/corrected-n21-5n.npy", "report": "reports/bressloff-translation-weighted.json", "format": "bressloff-translation-weighted-v1", "field_sha256": "6e07fe178c6fac89faf689cf6b87624a2e9a9a60b086a9d2b0a1847a77b66b63", "report_sha256": "5069d3a221f9c696dd0e8aff44f443ab661919e44f5808642462545473b68e97", "shape": (21, 21, 96)},
    33: {"field": "Figure38-121/gap_scan/corrected-n33-5n.npy", "report": "reports/bressloff-translation-33.json", "format": "bressloff-translation-weighted-33-v1", "field_sha256": "b669eca76121b7f040fb23489553a571900d0b25243d2ed6285930f1387a9b6a", "report_sha256": "e1caff7232c6d4d5535e324a8faf25503259f5ec4882de7f13a6ec83aea2f959", "shape": (33, 33, 96)},
}
AUTHORIZED_RAW_REPORT_HASHES = {
    21: "c7e78ddbd734e2041a5198bafe4a0705fbb6ce4401b9922873424c1d040f1560",
    33: "8a8e03689e442c777616109d133a27e4115aa78bd3f1e96f8d2b19020a2cd074",
}


class ValidationError(RuntimeError):
    pass


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def raw_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def lf_sha256(path):
    data = Path(path).read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return hashlib.sha256(data).hexdigest()


def accept_report_hash(stored, actual_raw, actual_lf, expected_lf, authorized_raw):
    if actual_lf != expected_lf:
        return False
    return stored == expected_lf or (stored == authorized_raw and actual_raw == authorized_raw)


def validate_compact_measurement(measurement, size):
    required = {"damping_eigenvalues", "eigsh_residuals", "max_eigsh_residual", "orthogonality_max_abs_off_diagonal", "eigenvector_norms", "sign_multipliers", "pivot_indices", "signed_pivot_values", "v0", "quantity"}
    if set(measurement) != required:
        raise ValidationError("measurement is not the compact schema")
    if any(key in measurement for key in ("eigenvectors", "corresponding_growth_rates")):
        raise ValidationError("forbidden raw or growth-rate measurement field")
    for key in ("damping_eigenvalues", "eigsh_residuals", "eigenvector_norms", "sign_multipliers", "pivot_indices", "signed_pivot_values"):
        if len(measurement[key]) != 4:
            raise ValidationError(f"measurement field {key} must have four entries")
    if not all(math.isfinite(float(x)) for key in ("damping_eigenvalues", "eigsh_residuals", "eigenvector_norms", "sign_multipliers", "signed_pivot_values") for x in measurement[key]):
        raise ValidationError("nonfinite compact measurement")
    if not math.isfinite(float(measurement["max_eigsh_residual"])) or float(measurement["max_eigsh_residual"]) > RESIDUAL_TOL:
        raise ValidationError("residual acceptance failed")
    if not math.isfinite(float(measurement["orthogonality_max_abs_off_diagonal"])) or float(measurement["orthogonality_max_abs_off_diagonal"]) > ORTHOGONALITY_TOL:
        raise ValidationError("orthogonality acceptance failed")
    if any(abs(float(x) - 1.0) > 1e-9 for x in measurement["eigenvector_norms"]):
        raise ValidationError("eigenvector norm acceptance failed")
    if any(float(x) not in (-1.0, 1.0) for x in measurement["sign_multipliers"]):
        raise ValidationError("invalid eigenvector sign")
    if any(int(x) != x or not 0 <= int(x) < size for x in measurement["pivot_indices"]):
        raise ValidationError("invalid eigenvector pivot")
    if any(float(x) < 0.0 for x in measurement["signed_pivot_values"]):
        raise ValidationError("invalid signed pivot")
    if measurement["v0"] != "deterministic normalized linspace(1,2,size)" or not measurement["quantity"].startswith("ordinary damping eigenvalue of H;"):
        raise ValidationError("measurement conventions mismatch")


def expected_cases(off_axis):
    expected = []
    for n in (21, 33):
        rows = [(WEAK_RADIUS, 0.0, "prior_control", "coordinate_axis"), (WEAK_RADIUS, float(off_axis[n]), "prior_control", "stored_off_axis")]
        rows += [(radius, 0.0, "edge", "coordinate_axis") for radius in EDGE_RADII]
        rows += [(radius, float(off_axis[n]), "edge", "stored_off_axis") for radius in EDGE_RADII]
        rows += [(radius, WEAK_SHIFT_ANGLE, "edge", "true_weak_shift") for radius in EDGE_RADII]
        expected.extend((n, 96, radius, kind, angle, direction) for radius, angle, kind, direction in rows)
    return expected


def validate_resume_candidate(candidate, off_axis):
    if candidate.get("format") != "bressloff-translation-edge-v1" or candidate.get("status") not in {"running", "memory_bounded_partial", "paused_partial"}:
        raise ValidationError("resume status or format is invalid")
    metadata = {"model_family": "bressloff_orientation_hypercolumn", "source_key": "bressloff-2001", "n_values": [21, 33], "m": 96, "weak_radius": WEAK_RADIUS, "true_weak_shift": list(WEAK_SHIFT), "true_weak_shift_angle": WEAK_SHIFT_ANGLE, "edge_radii": list(EDGE_RADII), "calibration_claim_allowed": False, "stability_claim_allowed": False}
    for key, expected in metadata.items():
        if candidate.get(key) != expected:
            raise ValidationError(f"resume metadata mismatch: {key}")
    cases = candidate.get("cases")
    if not isinstance(cases, list) or len(cases) > 16:
        raise ValidationError("resume cases are not a bounded list")
    expected = expected_cases(off_axis)
    for index, case in enumerate(cases):
        if tuple(case.get(key) for key in ("n", "m", "radius", "radius_kind", "angle", "direction_kind")) != expected[index]:
            raise ValidationError("resume cases are not the exact ordered prefix")
        validate_compact_measurement(case.get("measurement", {}), int(case["n"] * case["n"] * 96))
        control = case.get("positive_control")
        if case["radius_kind"] == "prior_control":
            if not isinstance(control, dict) or len(control.get("prior_damping_eigenvalues", [])) != 4 or len(control.get("difference_from_prior", [])) != 4:
                raise ValidationError("prior control is incomplete")
            if not all(math.isfinite(float(x)) for x in control["prior_damping_eigenvalues"] + control["difference_from_prior"]):
                raise ValidationError("prior control is nonfinite")
            if not np.allclose(np.asarray(case["measurement"]["damping_eigenvalues"], dtype=float) - np.asarray(control["prior_damping_eigenvalues"], dtype=float), np.asarray(control["difference_from_prior"], dtype=float), rtol=0.0, atol=CONTROL_TOL):
                raise ValidationError("prior control comparison is inconsistent")
            if float(control.get("max_abs_difference", math.inf)) > CONTROL_TOL:
                raise ValidationError("prior control proximity failed")
        elif control is not None:
            raise ValidationError("edge case contains an unexpected control")


def free_memory_bytes():
    if os.name == "nt":
        class Status(ctypes.Structure):
            _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32), ("total", ctypes.c_uint64), ("available", ctypes.c_uint64), ("page_total", ctypes.c_uint64), ("page_available", ctypes.c_uint64), ("virtual_total", ctypes.c_uint64), ("virtual_available", ctypes.c_uint64), ("extended", ctypes.c_uint64)]
        status = Status(); status.length = ctypes.sizeof(Status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return int(status.available)
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text(encoding="ascii").splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    return None


def pause_requested(pause):
    pause = Path(pause)
    root = pause.parent.parent
    return any((root / f"Figure38-{number}" / "PAUSE").exists() for number in (123, 124, 125))


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load generated repo module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def validate_source(repo_root, study_root, n):
    info = SOURCE[n]
    field_path = study_root / Path(info["field"])
    report_path = repo_root / Path(info["report"])
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("format") != info["format"] or report.get("n") != n or report.get("m") != 96:
        raise ValidationError(f"N{n} source report identity mismatch")
    actual_raw = raw_sha256(report_path)
    actual_lf = lf_sha256(report_path)
    if not accept_report_hash(info["report_sha256"], actual_raw, actual_lf, info["report_sha256"], AUTHORIZED_RAW_REPORT_HASHES[n]):
        raise ValidationError(f"N{n} source report hash mismatch")
    field = np.load(field_path, allow_pickle=False)
    digest = sha256(field_path)
    if tuple(field.shape) != info["shape"] or not np.isrealobj(field) or not np.isfinite(field).all() or digest != info["field_sha256"]:
        raise ValidationError(f"N{n} source field validation failed")
    stored = report.get("input", {}).get("sha256") or report.get("field", {}).get("sha256")
    if stored != digest:
        raise ValidationError(f"N{n} report-to-field provenance mismatch")
    prior = report.get("control", {}).get("direct_endpoint_checks", [])
    if not prior:
        raise ValidationError(f"N{n} source report has no direct spectra")
    return field.astype(float, copy=False), report, prior


def deterministic_v0(size):
    vector = np.linspace(1.0, 2.0, size, dtype=float)
    return vector / np.linalg.norm(vector)


def prior_row(prior, radius, angle):
    for row in prior:
        if math.isclose(float(row["radius"]), radius, rel_tol=0.0, abs_tol=1e-15) and math.isclose(float(row["angle"]), angle, rel_tol=0.0, abs_tol=1e-15):
            return row
    raise ValidationError("missing exact prior control spectrum")


def solve(operator, radius, angle, pause):
    if pause_requested(pause):
        raise InterruptedError("PAUSE marker present")
    shifted = operator(radius * math.cos(angle), radius * math.sin(angle))
    size = shifted.size * shifted.m
    linear = LinearOperator((size, size), matvec=lambda x: shifted.H(x.reshape(shifted.size, shifted.m)).ravel(), dtype=float)
    values, vectors = eigsh(linear, k=4, which="SA", v0=deterministic_v0(size), ncv=24, tol=1e-10, maxiter=1200)
    order = np.argsort(values)
    values = np.asarray(values[order], dtype=float)
    vectors = np.asarray(vectors[:, order], dtype=float)
    signs, pivots, signed_pivots, norms = [], [], [], []
    for column in range(4):
        pivot = int(np.argmax(np.abs(vectors[:, column])))
        sign = 1.0 if vectors[pivot, column] >= 0.0 else -1.0
        vectors[:, column] *= sign
        signs.append(sign); pivots.append(pivot); signed_pivots.append(float(vectors[pivot, column])); norms.append(float(np.linalg.norm(vectors[:, column])))
    residuals = [float(np.linalg.norm(linear @ vectors[:, q] - values[q] * vectors[:, q])) for q in range(4)]
    gram = vectors.T @ vectors
    orthogonality = float(np.max(np.abs(gram - np.eye(4)) * (1.0 - np.eye(4))))
    finite = np.isfinite(values).all() and np.isfinite(vectors).all() and np.isfinite(residuals).all() and math.isfinite(orthogonality)
    if not finite:
        raise ValidationError("nonfinite eigensolver diagnostics")
    if max(residuals) > RESIDUAL_TOL or orthogonality > ORTHOGONALITY_TOL:
        raise ValidationError(f"eigensolver acceptance failed: residual={max(residuals)} orthogonality={orthogonality}")
    return {"damping_eigenvalues": values.tolist(), "eigsh_residuals": residuals, "max_eigsh_residual": max(residuals), "orthogonality_max_abs_off_diagonal": orthogonality, "eigenvector_norms": norms, "sign_multipliers": signs, "pivot_indices": pivots, "signed_pivot_values": signed_pivots, "v0": "deterministic normalized linspace(1,2,size)", "quantity": "ordinary damping eigenvalue of H; no growth-rate conversion and no global-bound interpretation"}


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--study-root", type=Path, required=True)
    parser.add_argument("--pause", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if pause_requested(args.pause):
        raise RuntimeError("PAUSE marker present before run")
    try:
        sources = {n: validate_source(args.repo_root.resolve(), args.study_root.resolve(), n) for n in (21, 33)}
        tools = args.repo_root.resolve() / "tools"
        sys.path.insert(0, str(tools))
        n21 = load_module(tools / "bressloff_schur_spectrum.py", "_edge_repo_n21")
        n33 = load_module(tools / "bressloff_schur_33.py", "_edge_repo_n33")
        operators = {21: n21.FourierOperator, 33: n33.N33FourierOperator}
    except Exception as exc:
        if args.resume and args.out.exists():
            raise
        result = {"format": "bressloff-translation-edge-v1", "status": "validation_failed", "failure": {"error_type": type(exc).__name__, "message": str(exc), "no_retry": True}}
        write(args.out, result)
        return 0
    result = {"format": "bressloff-translation-edge-v1", "model_family": "bressloff_orientation_hypercolumn", "source_key": "bressloff-2001", "implementation_status": "compact finite N21/N33 M96 coupled-stability radius spot checks", "public_claim_level": "finite sampled-grid diagnostic only; no stability claim", "rights_status": "generated summary metrics only", "calibration_claim_allowed": False, "stability_claim_allowed": False, "n_values": [21, 33], "m": 96, "weak_radius": WEAK_RADIUS, "true_weak_shift": list(WEAK_SHIFT), "true_weak_shift_angle": WEAK_SHIFT_ANGLE, "edge_radii": list(EDGE_RADII), "direction_conventions": {"coordinate_axis": {"angle": 0.0, "meaning": "coordinate-axis spot check; not the physical weak shift"}, "stored_off_axis": "prior report off-axis coordinate angle, retained per N", "true_weak_shift": "physical SHIFT vector and angle; not identified with coordinate angle 0"}, "sources": {}, "cases": [], "status": "running", "reproducible_cli": "python tools/bressloff_translation_edge.py --repo-root . --study-root . --pause Figure38-124/PAUSE --out reports/bressloff-translation-edge.json", "false_claims": ["Ordinary H damping eigenvalues are not negatives of dynamical growth rates.", "No exact, continuum, all-angle, global stability, calibration, or sufficient-bound claim is made.", "Finite-grid coordinate angles are not physical angles under the hexagonal basis."]}
    for n, (_, report, _) in sources.items():
        info = SOURCE[n]
        result["sources"][str(n)] = {"field_path": info["field"], "report_path": info["report"], "field_sha256": info["field_sha256"], "report_sha256": info["report_sha256"], "shape": list(info["shape"]), "format": report["format"]}
    resume_count = 0
    if args.resume and args.out.exists():
        candidate = json.loads(args.out.read_text(encoding="utf-8"))
        off_axis = {}
        for n, (_, _, prior) in sources.items():
            off_axis[n] = max((row for row in prior if math.isclose(float(row["radius"]), WEAK_RADIUS, rel_tol=0.0, abs_tol=1e-15)), key=lambda row: float(row["angle"]))["angle"]
        validate_resume_candidate(candidate, off_axis)
        candidate_sources = candidate.get("sources", {})
        for n in (21, 33):
            stored_source = candidate_sources.get(str(n), {})
            info = SOURCE[n]
            if stored_source.get("field_path") != info["field"] or stored_source.get("report_path") != info["report"] or stored_source.get("field_sha256") != info["field_sha256"] or stored_source.get("shape") != list(info["shape"]) or stored_source.get("format") != info["format"]:
                raise ValidationError(f"N{n} resume field provenance mismatch")
            stored = stored_source.get("report_sha256")
            actual_report = args.repo_root.resolve() / SOURCE[n]["report"]
            if not accept_report_hash(stored, raw_sha256(actual_report), lf_sha256(actual_report), SOURCE[n]["report_sha256"], AUTHORIZED_RAW_REPORT_HASHES[n]):
                raise ValidationError(f"N{n} resume report provenance mismatch")
        resume_count = len(candidate.get("cases", []))
        result = candidate
        result.pop("failure", None)
        result.pop("pause_observed_after_cases", None)
        result["status"] = "running"
        for n in (21, 33):
            result["sources"][str(n)]["report_sha256"] = SOURCE[n]["report_sha256"]
    write(args.out, result)
    case_index = 0
    for n in (21, 33):
        field, report, prior = sources[n]
        off_axis = max((row for row in prior if math.isclose(float(row["radius"]), WEAK_RADIUS, rel_tol=0.0, abs_tol=1e-15)), key=lambda row: float(row["angle"]))["angle"]
        cases = [(WEAK_RADIUS, 0.0, "prior_control", "coordinate_axis"), (WEAK_RADIUS, float(off_axis), "prior_control", "stored_off_axis")]
        cases += [(radius, 0.0, "edge", "coordinate_axis") for radius in EDGE_RADII]
        cases += [(radius, float(off_axis), "edge", "stored_off_axis") for radius in EDGE_RADII]
        cases += [(radius, WEAK_SHIFT_ANGLE, "edge", "true_weak_shift") for radius in EDGE_RADII]
        for radius, angle, radius_kind, direction_kind in cases:
            if case_index < resume_count:
                case_index += 1
                continue
            if pause_requested(args.pause):
                result["status"] = "paused_partial"; result["pause_observed_after_cases"] = len(result["cases"]); write(args.out, result); return 0
            available = free_memory_bytes()
            if available is not None and available < 5 * 1024**3:
                result["status"] = "memory_bounded_partial"; result["failure"] = {"available_bytes": available, "threshold_bytes": 5 * 1024**3, "no_retry": True}; write(args.out, result); return 0
            try:
                def factory(x, y, op=operators[n], data=field): return op(data, (x, y))
                measurement = solve(factory, radius, angle, args.pause)
                control = None
                if radius_kind == "prior_control":
                    old = prior_row(prior, radius, angle)
                    old_values = np.asarray(old["eigenvalues_first_four"], dtype=float)
                    difference = np.asarray(measurement["damping_eigenvalues"]) - old_values
                    control = {"prior_damping_eigenvalues": old_values.tolist(), "difference_from_prior": difference.tolist(), "max_abs_difference": float(np.max(np.abs(difference))), "prior_max_eigsh_residual": float(old["max_eigsh_residual"])}
                    if control["max_abs_difference"] > CONTROL_TOL:
                        raise ValidationError(f"control proximity failed: {control['max_abs_difference']}")
                result["cases"].append({"n": n, "m": 96, "radius": radius, "radius_kind": radius_kind, "angle": angle, "direction_kind": direction_kind, "measurement": measurement, "positive_control": control})
                case_index += 1
                write(args.out, result)
            except InterruptedError as exc:
                result["status"] = "paused_partial"; result["failure"] = str(exc); write(args.out, result); return 0
            except MemoryError as exc:
                result["status"] = "memory_bounded_partial"; result["failure"] = str(exc); write(args.out, result); return 0
            except Exception as exc:
                result["status"] = "solver_bounded_partial" if not isinstance(exc, ValidationError) else "validation_bounded_partial"; result["failure"] = {"n": n, "radius": radius, "angle": angle, "error_type": type(exc).__name__, "message": str(exc), "no_retry": True}; write(args.out, result); return 0
    result["status"] = "complete"
    result["reproducible_cli"] = "python tools/bressloff_translation_edge.py --repo-root . --study-root . --pause Figure38-124/PAUSE --out reports/bressloff-translation-edge.json"
    write(args.out, result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
