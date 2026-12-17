"""Rank-three translation measurements with guarded, resumable execution."""

import argparse
import ctypes
import hashlib
import importlib
import json
import os
import sys
import threading
import time
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
from scipy.sparse.linalg import LinearOperator


STARTUP_RAM_GIB = 4.5
DURING_RAM_GIB = 3.0
DEFAULT_TIMEOUT_SECONDS = 300
TOTAL_TIMEOUT_SECONDS = 15 * 60
EIGSH_CONTROLS = {
    "k": 4,
    "which": "SA",
    "ncv": 48,
    "tol": "ref.EIGEN_TOL",
    "maxiter": 1200,
    "seed": "normalized np.linspace(1,2,size)",
    "matrix_kind": "ordinary real H",
    "generalized": False,
}
SOURCE = {
    21: ("Figure38-120/schur_refinement/corrected-n21-5n.npy", "reports/bressloff-translation-weighted.json", "6e07fe178c6fac89faf689cf6b87624a2e9a9a60b086a9d2b0a1847a77b66b63", "c7e78ddbd734e2041a5198bafe4a0705fbb6ce4401b9922873424c1d040f1560", [21, 21, 96], "bressloff-translation-weighted-v1"),
    27: ("Figure38-121/gap_scan/corrected-n27-5n.npy", "reports/bressloff-translation-27.json", "569ad5d6609f79449f643dd993d4419327634b4861c675e63600cfe0904f020d", "f96e22da5f774a7d0c72d4219816938e89c59852fd078d8c0a5bd75b095f8d04", [27, 27, 96], "bressloff-translation-weighted-27-v1"),
    33: ("Figure38-121/gap_scan/corrected-n33-5n.npy", "reports/bressloff-translation-33.json", "b669eca76121b7f040fb23489553a571900d0b25243d2ed6285930f1387a9b6a", "8a8e03689e442c777616109d133a27e4115aa78bd3f1e96f8d2b19020a2cd074", [33, 33, 96], "bressloff-translation-weighted-33-v1"),
}


class ValidationError(ValueError):
    """A source, control, basis, or report contract failed."""


class AbortRequested(RuntimeError):
    """The active solver guard observed PAUSE, RAM, or timeout."""


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def normalized_crlf_sha256(path):
    """Hash a text file after canonicalizing all line endings to CRLF."""
    data = Path(path).read_bytes()
    data = data.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    data = data.replace(b"\n", b"\r\n")
    return hashlib.sha256(data).hexdigest()


def text_hash_matches(path, expected):
    return sha256(path) == expected or normalized_crlf_sha256(path) == expected


def free_memory_bytes():
    if os.name == "nt":
        class Status(ctypes.Structure):
            _fields_ = [
                ("length", ctypes.c_uint32), ("load", ctypes.c_uint32),
                ("total", ctypes.c_uint64), ("available", ctypes.c_uint64),
                ("page_total", ctypes.c_uint64), ("page_available", ctypes.c_uint64),
                ("virtual_total", ctypes.c_uint64), ("virtual_available", ctypes.c_uint64),
                ("extended", ctypes.c_uint64),
            ]
        status = Status()
        status.length = ctypes.sizeof(Status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return int(status.available)
    return None


def pause_requested(pause):
    marker = Path(pause).resolve()
    roots = (marker.parent, *marker.parents)
    return marker.exists() or any(
        (root / f"Figure38-{number}" / "PAUSE").exists()
        for root in roots for number in (123, 124, 125)
    )


def require_resources(pause, minimum_gib):
    if pause_requested(pause):
        raise AbortRequested("PAUSE marker present")
    available = free_memory_bytes()
    if available is not None and available < minimum_gib * 1024**3:
        raise MemoryError(f"available RAM below {minimum_gib:.1f} GiB guard")


def form_rank_basis(vectors):
    values = np.asarray(vectors, dtype=float)
    if values.ndim != 2 or values.shape[1] < 3:
        raise ValidationError("three vectors are required")
    t = np.empty((values.shape[0], 2), dtype=float)
    for column in range(2):
        vector = values[:, column].copy()
        for previous in range(column):
            vector -= t[:, previous] * (t[:, previous] @ vector)
        norm = np.linalg.norm(vector)
        if not np.isfinite(norm) or norm <= 1e-12 * max(1.0, np.linalg.norm(values[:, column])):
            raise ValidationError("first two vectors are dependent")
        t[:, column] = vector / norm
    z = values[:, 2] - t @ (t.T @ values[:, 2])
    norm = np.linalg.norm(z)
    if not np.isfinite(norm) or norm <= 1e-12 * max(1.0, np.linalg.norm(values[:, 2])):
        raise ValidationError("third vector has no orthogonal component")
    return np.column_stack((t, z / norm))


def basis_metrics(h, basis):
    basis = np.asarray(basis, dtype=float)
    h_basis = np.column_stack([h @ basis[:, column] for column in range(3)])
    projected = (basis.T @ h_basis + h_basis.T @ basis) / 2.0
    t = basis[:, :2]
    h_t = h_basis[:, :2]
    t_block = (t.T @ h_t + h_t.T @ t) / 2.0
    t_residual = h_t - t @ (t.T @ h_t)
    v_residual = h_basis - basis @ projected
    return {
        "e0": float(np.linalg.norm(t_residual, 2)),
        "t_residual": float(np.linalg.norm(t_residual, 2)),
        "E": float(np.linalg.norm(v_residual, 2)),
        "ritz_max": float(np.linalg.eigvalsh(projected)[-1]),
        "projected_block": projected.tolist(),
        "two_mode_block": t_block.tolist(),
        "V_orthonormality_error": float(np.linalg.norm(basis.T @ basis - np.eye(3), 2)),
        "T_Z_cross_residual": float(np.linalg.norm(t.T @ basis[:, 2])),
        "V_star_H0_V_max_abs": float(np.max(np.abs(projected))),
        "T_star_H0_Z_max_abs": float(np.max(np.abs(projected[:2, 2]))),
    }


def _column_array(vector, size, m):
    values = np.asarray(vector, dtype=float)
    if values.ndim == 1:
        return values.reshape(size, m, 1)
    if values.ndim == 2 and values.shape == (size, m):
        return values[..., None]
    if values.ndim == 2 and values.shape[0] == size * m:
        return values.reshape(size, m, values.shape[1])
    if values.ndim == 3 and values.shape[:2] == (size, m):
        return values
    raise ValidationError("vector shape mismatch")


def apply_hd(s_matrix, diagonal, vector, mu):
    diagonal = np.asarray(diagonal, dtype=float)
    if diagonal.ndim == 2:
        diagonal = diagonal[None, ...]
    columns = _column_array(vector, diagonal.shape[-2], diagonal.shape[-1])
    s_matrix = np.asarray(s_matrix, dtype=float)
    output = np.empty((diagonal.shape[0], columns.shape[0] * columns.shape[1], columns.shape[2]))
    for axis in range(diagonal.shape[0]):
        for column in range(columns.shape[2]):
            weighted = s_matrix @ (columns[:, :, column] * diagonal[axis]).ravel()
            output[axis, :, column] = -float(mu) * (s_matrix @ weighted)
    return output


def apply_hd_streamed(s_matrix, diagonal, vector, mu, chunk_size=8):
    columns = _column_array(vector, np.asarray(diagonal).shape[-2], np.asarray(diagonal).shape[-1])
    output = np.empty((np.asarray(diagonal).shape[0], columns.shape[0] * columns.shape[1], columns.shape[2]))
    chunk_size = max(1, int(chunk_size))
    for start in range(0, columns.shape[2], chunk_size):
        stop = min(start + chunk_size, columns.shape[2])
        output[:, :, start:stop] = apply_hd(s_matrix, diagonal, columns[:, :, start:stop], mu)
    return output


def derivative_check(shifted_action, analytic_action, diagonal, vector, step):
    plus = np.asarray(shifted_action(step))
    minus = np.asarray(shifted_action(-step))
    centered = (plus - minus) / (2.0 * step)
    analytic = np.asarray(analytic_action(0.0))
    analytic_norm = float(np.linalg.norm(analytic))
    if not np.isfinite(analytic_norm) or analytic_norm <= 1e-14:
        raise ValidationError("aperture derivative vector is numerically zero")
    return {
        "relative_error": float(np.linalg.norm(centered - analytic) / analytic_norm),
        "analytic_norm": analytic_norm,
        "centered_norm": float(np.linalg.norm(centered)),
        "step": float(step),
        "projected_shape": list(np.asarray(vector).shape),
        "diagonal_shape": list(np.asarray(diagonal).shape),
    }


def load_case_modules(repo_tools, n):
    tools = str(Path(repo_tools).resolve())
    if tools not in sys.path:
        sys.path.insert(0, tools)
    if n == 21:
        ref = importlib.import_module("bressloff_translation_refinement")
        weighted = importlib.import_module("bressloff_translation_weighted")
        operator = ref.FourierOperator
    elif n == 27:
        adapter = importlib.import_module("bressloff_translation_27")
        weighted, ref = adapter.load_isolated_modules(tools)
        operator = importlib.import_module("bressloff_schur_27").N27FourierOperator
    elif n == 33:
        adapter = importlib.import_module("bressloff_translation_33")
        weighted, ref = adapter.load_isolated_modules(tools)
        operator = importlib.import_module("bressloff_schur_33").N33FourierOperator
    else:
        raise ValidationError(f"unsupported grid N{n}")
    return ref, weighted, operator


def verify_case_sources(study_root, repo_root, n):
    field_rel, report_rel, field_hash, report_hash, shape, report_format = SOURCE[n]
    field_path = Path(study_root) / field_rel
    report_path = Path(repo_root) / report_rel
    if not field_path.exists() or not report_path.exists():
        raise FileNotFoundError(f"missing generated source for N{n}")
    if sha256(field_path) != field_hash or not text_hash_matches(report_path, report_hash):
        raise ValidationError(f"hash mismatch for N{n}")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("format") != report_format or report.get("n") != n or report.get("m") != 96:
        raise ValidationError(f"report identity mismatch for N{n}")
    control = report.get("control", {})
    required = ("ordinary_eigenvalues_first_four", "ordinary_low_projected_block", "basis_defect")
    if any(key not in control for key in required):
        raise ValidationError(f"required Ritz control missing for N{n}")
    field = np.load(field_path, allow_pickle=False)
    if list(field.shape) != shape or not np.isrealobj(field) or not np.isfinite(field).all():
        raise ValidationError(f"field identity mismatch for N{n}")
    return field.astype(float, copy=False), report


class GuardedLinearOperator(LinearOperator):
    """A LinearOperator-compatible wrapper whose matvec aborts promptly."""

    def __init__(self, base, state):
        self.base = base
        self.state = state
        super().__init__(dtype=base.dtype, shape=base.shape)

    def _matvec(self, vector):
        if self.state.reason is not None:
            raise AbortRequested(self.state.reason)
        return self.base.matvec(vector)


class GuardState:
    def __init__(self, pause, deadline, minimum_gib):
        self.pause = pause
        self.deadline = deadline
        self.minimum_gib = minimum_gib
        self.reason = None

    def poll(self):
        if self.reason is not None:
            return
        if pause_requested(self.pause):
            self.reason = "PAUSE marker appeared during eigsh"
        elif time.monotonic() >= self.deadline:
            self.reason = "per-case timeout reached during eigsh"
        else:
            available = free_memory_bytes()
            if available is not None and available < self.minimum_gib * 1024**3:
                self.reason = "available RAM fell below during-eigsh guard"


def guarded_eigsh(operator, seed, ref, pause, timeout_seconds, minimum_gib):
    from scipy.sparse.linalg import eigsh

    base = LinearOperator(operator.shape, matvec=operator.matvec, dtype=float)
    state = GuardState(pause, time.monotonic() + timeout_seconds, minimum_gib)
    guarded = GuardedLinearOperator(base, state)
    stop = threading.Event()

    def watch():
        while not stop.wait(0.05):
            state.poll()

    monitor = threading.Thread(target=watch, name="rank-three-guard", daemon=True)
    monitor.start()
    try:
        values, vectors = eigsh(guarded, k=4, which="SA", v0=seed,
                                ncv=48, tol=ref.EIGEN_TOL, maxiter=1200)
    finally:
        stop.set()
        monitor.join(timeout=1.0)
    state.poll()
    if state.reason is not None:
        raise AbortRequested(state.reason)
    return values, vectors


def analyze_case(study_root, repo_root, n, pause, timeout_seconds=DEFAULT_TIMEOUT_SECONDS,
                 minimum_gib=DURING_RAM_GIB, fd_step=2e-5):
    require_resources(pause, minimum_gib)
    field, source_report = verify_case_sources(study_root, repo_root, n)
    ref, weighted, operator_class = load_case_modules(Path(repo_root) / "tools", n)
    operator = operator_class(field, (0.0, 0.0))
    size = operator.size * operator.m
    seed = np.linspace(1.0, 2.0, size)
    seed /= np.linalg.norm(seed)
    ordinary = LinearOperator((size, size), matvec=lambda x: operator.H(x.reshape(operator.size, operator.m)).ravel(), dtype=float)
    values, vectors = guarded_eigsh(ordinary, seed, ref, pause, timeout_seconds, minimum_gib)
    require_resources(pause, minimum_gib)
    order = np.argsort(values)
    values = np.asarray(values[order], dtype=float)
    vectors = np.asarray(vectors[:, order], dtype=float)
    basis = form_rank_basis(vectors[:, :3])
    metrics = basis_metrics(ordinary, basis)
    control = source_report["control"]
    expected_ritz = np.asarray(control["ordinary_eigenvalues_first_four"], dtype=float)
    if expected_ritz.shape != (4,) or np.max(np.abs(values - expected_ritz)) > 1e-9:
        raise ValidationError(f"ordinary Ritz agreement failed for N{n}")
    expected_block = np.asarray(control["ordinary_low_projected_block"], dtype=float)
    if expected_block.shape != (2, 2) or np.linalg.norm(metrics["two_mode_block"] - expected_block) > 1e-9:
        raise ValidationError(f"two-mode projected block agreement failed for N{n}")
    diagonal = weighted.diag_tensor(ref, 1)
    z = basis[:, 2]
    derivative_vectors = [weighted._hd(ref, operator, diagonal[index], z) for index in range(2)]
    projected_derivative = np.asarray([z @ value for value in derivative_vectors])
    def shifted_action(offset):
        shifted = operator_class(field, (offset, 0.0))
        return shifted.H(z.reshape(operator.size, operator.m)).ravel()
    aperture = derivative_check(shifted_action, lambda _offset: derivative_vectors[0], diagonal[0], z, fd_step)
    x = np.linspace(1.0, 2.0, size)
    y = np.linspace(2.0, 1.0, size)
    adjoint = abs(x @ (ordinary @ y) - (ordinary @ x) @ y) / (np.linalg.norm(x) * np.linalg.norm(y))
    return {
        "n": n,
        "m": 96,
        "status": "complete",
        "source": {
            "field": SOURCE[n][0],
            "report": SOURCE[n][1],
            "field_sha256": SOURCE[n][2],
            "report_sha256": SOURCE[n][3],
            "shape": SOURCE[n][4],
        },
        "ritz_values_first_four": values.tolist(),
        "metrics": metrics,
        "d": float(np.sqrt(np.sum(np.abs(projected_derivative) ** 2))),
        "projected_derivative_ZZ": projected_derivative.tolist(),
        "aperture_derivative_check": aperture,
        "adjoint_residual": float(adjoint),
        "source_report_control": {
            "ritz": expected_ritz.tolist(),
            "two_mode_block": expected_block.tolist(),
            "basis_defect": float(control["basis_defect"]),
        },
        "eigensolve": EIGSH_CONTROLS,
    }


def preparation_report(study_root=None, repo_root=None):
    del study_root, repo_root
    cases = []
    for ordinal, n in enumerate((21, 27, 33), 1):
        field, report, field_hash, report_hash, shape, _format = SOURCE[n]
        cases.append({
            "ordinal": ordinal, "n": n, "m": 96, "status": "unmeasured",
            "field": field, "report": report, "field_sha256": field_hash,
            "report_sha256": report_hash, "shape": shape,
        })
    result = {
        "format": "bressloff-translation-rank-three-125-v3",
        "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001",
        "implementation_status": "external-only guarded resumable rank measurements",
        "public_claim_level": "internal finite-grid measurement; no release claim",
        "rights_status": "generated summary metrics only",
        "calibration_claim_allowed": False, "stability_claim_allowed": False,
        "continuum_claim_allowed": False, "release_claim_allowed": False,
        "production_eigensolve_run": False, "generalized_eigensolve": False,
        "eigensolve": EIGSH_CONTROLS,
        "basis": "T=first two ordinary Ritz vectors; Z=normalized third projected off T; e0=T residual; E=V residual",
        "derivative": "weighted.diag_tensor(ref,1) and weighted._hd with centered smooth-aperture check",
        "resource_guards": {"startup_min_free_gib": STARTUP_RAM_GIB, "during_min_free_gib": DURING_RAM_GIB, "case_timeout_seconds": DEFAULT_TIMEOUT_SECONDS, "total_timeout_seconds": TOTAL_TIMEOUT_SECONDS},
        "cases": cases,
        "resume": {"ordered_prefix_only": True, "checkpoint_after_each_case": True, "next_case": 1},
        "false_flags": ["no parity shortcut", "no generalized eigensolve", "no release claim", "no stability claim", "no private sources"],
        "reproducible_cli": "python tools/bressloff_translation_rank.py --execute --study-root . --repo-root . --pause Figure38-124/PAUSE --out reports/bressloff-translation-rank-executed.json --timeout-seconds 300",
    }
    validate_report(result)
    return result


def validate_report(report):
    if report.get("format") != "bressloff-translation-rank-three-125-v3":
        raise ValidationError("unexpected report format")
    numbers = [case.get("n") for case in report.get("cases", [])]
    if numbers not in ([21, 27, 33], [21], [21, 27], []):
        raise ValidationError("cases are not ordered N21/N27/N33")
    if report.get("generalized_eigensolve"):
        raise ValidationError("forbidden generalized solve flag")
    if not report.get("resume", {}).get("ordered_prefix_only"):
        raise ValidationError("resume ordering contract missing")


def atomic_write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def validate_completed_case(case, study_root=None, repo_root=None):
    n = case.get("n")
    if n not in SOURCE or case.get("m") != 96 or case.get("status") != "complete":
        raise ValidationError("completed case identity or status is invalid")
    source = case.get("source", {})
    expected = SOURCE[n]
    if (source.get("field") != expected[0]
            or source.get("report") != expected[1]
            or source.get("field_sha256") != expected[2]
            or source.get("report_sha256") != expected[3]
            or source.get("shape") != expected[4]):
        raise ValidationError("resume source hash or path mismatch")
    metrics = case.get("metrics", {})
    required = ("e0", "t_residual", "E", "ritz_max",
                "V_orthonormality_error", "T_Z_cross_residual",
                "V_star_H0_V_max_abs", "T_star_H0_Z_max_abs")
    values = [case.get("d"), *[metrics.get(name) for name in required]]
    if any(value is None or not np.isfinite(value) or value < 0.0 for value in values):
        raise ValidationError("completed case has non-finite or negative metrics")
    if not np.isclose(metrics["e0"], metrics["t_residual"], rtol=0.0, atol=1e-12):
        raise ValidationError("e0 is not the T-only residual")
    for key in ("ritz_values_first_four", "projected_derivative_ZZ"):
        vector = np.asarray(case.get(key), dtype=float)
        if vector.ndim != 1 or vector.size != (4 if key.startswith("ritz") else 2) or not np.isfinite(vector).all():
            raise ValidationError(f"invalid completed case vector: {key}")
    for key, size in (("two_mode_block", 2), ("projected_block", 3)):
        block = np.asarray(metrics.get(key), dtype=float)
        if block.shape != (size, size) or not np.isfinite(block).all():
            raise ValidationError(f"invalid completed case block: {key}")
    expected_ritz_max = float(np.linalg.eigvalsh(
        (np.asarray(metrics["projected_block"]) + np.asarray(metrics["projected_block"]).T) / 2.0
    )[-1])
    if not np.isclose(metrics["ritz_max"], expected_ritz_max, rtol=0.0, atol=1e-12):
        raise ValidationError("Ritz maximum is inconsistent with the projected block")
    aperture = case.get("aperture_derivative_check", {})
    for key in ("relative_error", "analytic_norm", "centered_norm", "step"):
        if key not in aperture or not np.isfinite(aperture[key]):
            raise ValidationError("invalid aperture derivative evidence")
    if aperture["analytic_norm"] <= 0.0 or aperture["relative_error"] < 0.0 or aperture["step"] <= 0.0:
        raise ValidationError("invalid aperture derivative evidence")
    if study_root is not None and repo_root is not None:
        field_path = Path(study_root) / expected[0]
        report_path = Path(repo_root) / expected[1]
        if field_path.exists() != report_path.exists():
            raise ValidationError("only part of the resumable source pair is available")
        if field_path.exists():
            _field, source_report = verify_case_sources(study_root, repo_root, n)
            control = source_report["control"]
            if np.max(np.abs(np.asarray(case["ritz_values_first_four"]) -
                             np.asarray(control["ordinary_eigenvalues_first_four"]))) > 1e-9:
                raise ValidationError("resume Ritz values disagree with archived controls")
            if np.linalg.norm(np.asarray(metrics["two_mode_block"]) -
                              np.asarray(control["ordinary_low_projected_block"])) > 1e-9:
                raise ValidationError("resume two-mode block disagrees with archived controls")


def validate_resume(report, study_root=None, repo_root=None):
    validate_report(report)
    completed = report["cases"]
    if all(case.get("status") == "unmeasured" for case in completed):
        return
    for index, case in enumerate(completed):
        if case.get("ordinal") != index + 1 or case.get("n") != (21, 27, 33)[index]:
            raise ValidationError("resume is not an ordered completed prefix")
        if case.get("status") != "complete":
            raise ValidationError("resume prefix contains incomplete case")
        validate_completed_case(case, study_root, repo_root)
    if len(completed) > 3:
        raise ValidationError("resume has too many cases")


def execute_report(study_root, repo_root, out, pause, analyzer=analyze_case,
                   startup_min_gib=STARTUP_RAM_GIB, during_min_gib=DURING_RAM_GIB,
                   timeout_seconds=DEFAULT_TIMEOUT_SECONDS,
                   total_timeout_seconds=TOTAL_TIMEOUT_SECONDS):
    require_resources(pause, startup_min_gib)
    output = Path(out)
    if output.exists():
        try:
            report = json.loads(output.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValidationError("refusing --execute on corrupt existing JSON") from error
    else:
        report = preparation_report()
    validate_resume(report, study_root, repo_root)
    report["production_eigensolve_run"] = True
    report["implementation_status"] = "external-only completed guarded rank measurements"
    report["resource_guards"].pop("timeout_seconds", None)
    report["resource_guards"]["case_timeout_seconds"] = timeout_seconds
    report["resource_guards"]["total_timeout_seconds"] = total_timeout_seconds
    report["reproducible_cli"] = "python tools/bressloff_translation_rank.py --execute --study-root . --repo-root . --pause Figure38-124/PAUSE --out reports/bressloff-translation-rank-executed.json --timeout-seconds 300"
    started = time.monotonic()
    completed = len(report["cases"]) if all(case.get("status") == "complete" for case in report["cases"]) else 0
    if completed == 3:
        report["status"] = "complete"
        report.pop("failure", None)
        report.pop("abort", None)
        atomic_write_json(output, report)
        return report
    report["cases"] = report["cases"][:completed]
    report["resume"]["next_case"] = completed + 1
    atomic_write_json(output, report)
    for index, n in enumerate((21, 27, 33)[completed:], completed):
        try:
            remaining = total_timeout_seconds - (time.monotonic() - started)
            if remaining <= 0.0:
                raise AbortRequested("total execution timeout reached")
            require_resources(pause, during_min_gib)
            result = analyzer(study_root, repo_root, n, pause, min(timeout_seconds, remaining), during_min_gib)
            result["ordinal"] = index + 1
            report["cases"].append(result)
            report["resume"]["next_case"] = index + 2
            report["status"] = "running"
            atomic_write_json(output, report)
        except (AbortRequested, MemoryError) as error:
            report["status"] = "aborted_partial"
            report["abort"] = {"type": type(error).__name__, "message": str(error)}
            atomic_write_json(output, report)
            return report
        except Exception as error:
            report["status"] = "failed_partial"
            report["failure"] = {"type": type(error).__name__, "message": str(error)}
            atomic_write_json(output, report)
            raise
    report["status"] = "complete"
    report.pop("failure", None)
    report.pop("abort", None)
    atomic_write_json(output, report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-root", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--pause", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--timeout-seconds", type=float, default=DEFAULT_TIMEOUT_SECONDS)
    args = parser.parse_args(argv)
    require_resources(args.pause, STARTUP_RAM_GIB if args.execute else 0.0)
    if args.execute:
        execute_report(args.study_root, args.repo_root, args.out, args.pause, timeout_seconds=args.timeout_seconds)
    else:
        if args.out.exists():
            try:
                existing = json.loads(args.out.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as error:
                raise ValidationError("refusing preparation overwrite of corrupt JSON") from error
            if existing.get("status") == "complete":
                raise ValidationError("refusing preparation overwrite of complete report")
        atomic_write_json(args.out, preparation_report())


if __name__ == "__main__":
    main()
