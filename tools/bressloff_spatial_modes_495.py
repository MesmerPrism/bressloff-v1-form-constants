"""N495/M96 weak-shift mode adapter; importing this module never solves."""
import argparse
import hashlib
import importlib.util
import json
import os
import tempfile
import ctypes
from contextlib import contextmanager
from pathlib import Path

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np
from scipy.fft import fft2, next_fast_len, rfft2, irfft2
import bressloff_angular_krylov as angular_krylov
import bressloff_sectors as sectors
import bressloff_wider as wider
import bressloff_continuum as continuum
import bressloff_rate_budget as rate_budget
import bressloff_spatial_pair as accepted
from bressloff_angular_defect import spatial_lift
from bressloff_angular_rate import BIAS, MU, Q, SHIFT, physical_local, response

N, M, P, WARM_N = 495, 96, 1485, 459
TARGET, MAX_SECONDS = 1e-11, 7200.0
FULL_SOLVE_TARGET, INDEPENDENT_TARGET = 4e-12, 1e-11
ORDER = int(continuum.schedule(Q, N)["nodes"])
RESPONSE_GRID, FIELD_PROVENANCE_GRID = "3N", "5N"
FORMAT = "bressloff-spatial-modes-495-v1"
REPO_ROOT = Path(os.environ.get("BRESSLOFF_REPO_ROOT", Path(__file__).resolve().parents[1])).resolve()
_spec = importlib.util.spec_from_file_location("_bressloff_spatial_modes_351_solver",
                                               REPO_ROOT / "tools" / "bressloff_spatial_modes_351.py")
if _spec is None or _spec.loader is None:
    raise ImportError("unable to load N351 solver core")
solver = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(solver)
_ORIGINAL_OPERATOR = solver._operator
_ORIGINAL_INDEPENDENT = solver._independent


class _CompactAngularKrylov:
    """Parity-preserving operator with bounded orientation FFT batches."""

    identity_shift = 2.0

    def __init__(self, field, max_seconds=600.0, batch=4):
        n = field.shape[0]
        if field.shape != (n, n, M) or field.dtype != np.float64 or not np.isfinite(field).all():
            raise ValueError(f"expected finite float64 {(n, n, M)} field")
        if batch < 1:
            raise ValueError("compact batch must be positive")
        self.started = __import__("time").monotonic()
        self.max_seconds = max_seconds
        self.field = field
        self.batch = int(batch)
        inversion = sectors.b.even(field)
        self.inversion_defect = float(np.max(np.abs(field - inversion)))
        if self.inversion_defect > 1e-12:
            raise ArithmeticError(f"inversion defect {self.inversion_defect:.3e}")
        self.ix, self.iy = sectors.indices(n, SHIFT[0]), sectors.indices(n, SHIFT[1])
        self.shape = (len(self.ix), len(self.iy), M)
        self.size = tuple(next_fast_len(2 * length - 1, real=True) for length in self.shape[:2])
        x = np.arange(1 - self.shape[0], self.shape[0])
        y = np.arange(1 - self.shape[1], self.shape[1])
        self.toeplitz = np.empty((M, self.size[0], self.size[1] // 2 + 1), dtype=np.complex128)
        max_imag = 0.0
        for k in range(M):
            _pause_and_memory()
            lifted = spatial_lift(field[..., k], 3 * n)
            slope = response(lifted, BIAS)[1]
            z = fft2(slope, norm="forward")
            max_imag = max(max_imag, float(np.max(np.abs(z.imag))))
            if not np.all(slope > 0):
                raise ArithmeticError("non-positive response slope")
            plane = np.zeros(self.size, dtype=np.float64)
            plane[np.ix_(x, y)] = z.real[np.ix_(x, y)]
            self.toeplitz[k] = rfft2(plane)
            _pause_and_memory()
        self.slope_fft_imag_defect = max_imag
        if max_imag > 1e-12:
            raise ArithmeticError(f"slope FFT imaginary defect {max_imag:.3e}")
        h = __import__("types").SimpleNamespace(m=M, c=dict(angle=120, critical_q=Q, scale=1., cells=1))
        self.diagonal = wider.symbol(h, self.ix, self.iy, SHIFT, angular_krylov.ORDERS.get(n, ORDER))
        self.local = physical_local(M)
        self.mu = MU

    def multiply(self, value):
        value = np.asarray(value)
        if value.shape != self.shape:
            raise ValueError("operator vector has wrong shape")
        source = value.transpose(2, 0, 1)
        output = np.empty_like(source, dtype=np.float64)
        for start in range(0, M, self.batch):
            _pause_and_memory()
            stop = min(start + self.batch, M)
            z = rfft2(source[start:stop], s=self.size)
            z *= self.toeplitz[start:stop]
            w = irfft2(z, s=self.size, overwrite_x=True)
            output[start:stop] = w[:, :self.shape[0], :self.shape[1]]
            _pause_and_memory()
        return output.transpose(1, 2, 0).copy()

    def action(self, value):
        result = np.empty_like(value)
        multiplied = self.multiply(value)
        for start in range(0, self.shape[0], 8):
            sl = slice(start, min(start + 8, self.shape[0]))
            result[sl] = self.mu * (multiplied[sl] @ self.local + multiplied[sl] * self.diagonal[sl])
        return result

    def apply(self, vector):
        _pause_and_memory()
        if __import__("time").monotonic() - self.started > self.max_seconds:
            raise TimeoutError("Arnoldi time budget exhausted")
        value = np.asarray(vector).reshape(self.shape)
        return ((self.identity_shift - 1.0) * value + self.action(value)).ravel()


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
        raise ValueError("N495 weak shift must be two finite values") from None
    if (q != Q or mu != MU or bias != BIAS or target != TARGET
            or valid_shift != tuple(SHIFT)
            or not np.isfinite(valid_shift).all() or valid_shift == (0.0, 0.0)):
        raise ValueError("N495 parameters must match the verified weak shift")
    schedule = continuum.schedule(q, N)
    if int(schedule["nodes"]) != ORDER:
        raise ValueError("N495 schedule(Q,495) node count changed")
    return schedule


def _residual_ok(value, upper, inclusive=False):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return False
    return bool(np.isfinite(value) and value >= 0 and
                (value <= upper if inclusive else value < upper))


def _finite_or_none(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) else None


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (int, float, np.integer, np.floating)):
        return _finite_or_none(value)
    return value


def expected_warm_hash(kind):
    if kind not in ("first", "neighbor"):
        raise ValueError("kind must be first or neighbor")
    return _read(REPO_ROOT / "reports/bressloff-spatial-modes-459.json")[kind]["eigenpair"]["vector_sha256"]


def initial_decay_cap_from_warm(kind):
    """Return the positive decay from the matching verified N459 warm report."""
    if kind not in ("first", "neighbor"):
        raise ValueError("kind must be first or neighbor")
    report = _read(REPO_ROOT / "reports/bressloff-spatial-modes-459.json")
    pair = report.get(kind, {}).get("eigenpair", {})
    warm_path = (_study_root() / "Figure38-122" / "spatial_modes_459" /
                 f"{kind}-459.npy")
    if not warm_path.is_file() or pair.get("vector_sha256") != sha256(warm_path):
        raise ValueError("warm decay report is not bound to the verified warm vector")
    try:
        shifted_rate = float(pair["shifted_rate"])
    except (KeyError, TypeError, ValueError):
        raise ValueError("verified warm report has no finite shifted rate") from None
    cap = -shifted_rate
    if not np.isfinite(cap) or cap <= 0.0:
        raise ValueError("verified warm shifted rate does not define a positive decay cap")
    return cap


def preparation_contract():
    schedule = validate_parameters()
    field_bytes = N * N * M * np.dtype(np.float64).itemsize
    return {
        "format": FORMAT, "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001", "implementation_status": "N495 M96 adapter",
        "public_claim_level": "conditional numerical diagnostic",
        "rights_status": "generated summary metrics only", "calibration_claim_allowed": False,
        "stability_claim_allowed": False, "status": "interface_ready_no_run",
        "n": N, "m": M, "p": P, "warm_n": WARM_N, "q": Q, "mu": MU, "bias": BIAS,
        "shift": list(SHIFT), "aperture_nodes": ORDER, "schedule": schedule,
        "response_grid": RESPONSE_GRID, "field_provenance_grid": FIELD_PROVENANCE_GRID,
        "target_residual": TARGET,
        "warm_sources": {"first": "Figure38-122/spatial_modes_459/first-459.npy",
                          "neighbor": "Figure38-122/spatial_modes_459/neighbor-459.npy"},
        "corrected_field": "Figure38-124/spatial_495/m96-495.npy",
        "memory_estimate": {"field_bytes": field_bytes, "field_mib": field_bytes / 2**20,
                             "arnoldi_columns_note": "12 double real Arnoldi columns alone are approximately 2.0 GB",
                             "peak_bytes_conservative": 6500000000, "peak_gib_conservative": 6500000000 / 2**30,
                             "basis": "N495 Krylov workspace, field, streamed checks, and temporaries; stop below 3 GiB free"},
        "cross_budget": {"status": "solver_only", "schema": "relative_rate_differences",
                         "denominator": "finer_rate_magnitude", "integration_included": False,
                         "solver_residuals_separate": True, "integration_uncertainty_separate": True},
        "reproducible_cli": "python tools/bressloff_spatial_modes_495.py --first --input Figure38-124/spatial_495/m96-495.npy --warm Figure38-122/spatial_modes_459/first-459.npy --out Figure38-124/spatial_modes_495/first-495.npy --report Figure38-124/spatial_modes_495/first-495.json --max-seconds 7200",
        "unresolved_limits": ["No N495 field or mode result is implied until commands are run.",
                               "This is not a full spectral, stability, calibration, or continuum certificate."]}


def mode_contract(kind, field_name, warm_name):
    if kind not in ("first", "neighbor"):
        raise ValueError("kind must be first or neighbor")
    return {"format": FORMAT, "model_family": "bressloff_orientation_hypercolumn",
            "source_key": "bressloff-2001", "implementation_status": f"N495 M96 {kind} spatial mode refinement",
            "public_claim_level": "conditional numerical diagnostic", "rights_status": "generated summary metrics only",
            "calibration_claim_allowed": False, "stability_claim_allowed": False, "status": "interface_ready_no_run",
            "input": {"file": Path(field_name).name, "sha256": None, "shape": [N, N, M], "dtype": "float64"},
            "warm_start": {"file": Path(warm_name).name, "sha256": None, "shape": [WARM_N, WARM_N, M], "source_n": WARM_N},
            "n": N, "m": M, "p": P, "q": Q, "mu": MU, "bias": BIAS, "shift": list(SHIFT),
            "aperture_nodes": ORDER, "response_grid": RESPONSE_GRID, "field_provenance_grid": FIELD_PROVENANCE_GRID,
            "target_residual": TARGET, "eigenpair": None, "output_written": False,
            "cross_budget": preparation_contract()["cross_budget"],
            "reproducible_cli": f"python tools/bressloff_spatial_modes_495.py --{kind}"}


def _field_result(field_path, result_path=None):
    field_path, result_path = Path(field_path), (Path(result_path) if result_path else Path(field_path).parent / "result.json")
    if not field_path.is_file() or not result_path.is_file():
        raise ValueError("N495 stationary field and adjacent result.json are required")
    result = validate_stationary_metadata(result_path)
    if result.get("output_sha256") != sha256(field_path):
        raise ValueError("N495 field output SHA does not match result.json")
    return result


def validate_stationary_metadata(result_path, expected_output_sha=None):
    result = _read(result_path)
    try:
        field_shift = np.asarray(result.get("shift", [0.0, 0.0]), dtype=float)
    except (TypeError, ValueError):
        raise ValueError("N495 stationary field shift must be absent or zero") from None
    if field_shift.shape != (2,) or not np.isfinite(field_shift).all() or not np.array_equal(field_shift, [0.0, 0.0]):
        raise ValueError("N495 stationary field must be unshifted")
    prior = _read(REPO_ROOT / "reports/bressloff-spatial-459.json")
    output_sha = result.get("output_sha256")
    valid = (result.get("stationary_solve_performed") is True
             and isinstance(output_sha, str) and len(output_sha) == 64
             and all(character in "0123456789abcdef" for character in output_sha)
             and isinstance(result.get("input_sha256"), str)
             and result["input_sha256"] == prior.get("output_sha256")
             and result.get("n") == N and result.get("m") == M and result.get("p") == P
             and result.get("q") == Q and result.get("mu") == MU and result.get("bias") == BIAS
             and result.get("fine_diagnostic_p") == 5 * N and result.get("aperture_nodes") == ORDER
             and result.get("schedule", {}).get("nodes") == ORDER)
    if expected_output_sha is not None and output_sha != expected_output_sha:
        valid = False
    if not valid:
        raise ValueError("N495 field result is incomplete, stale, or mismatched")
    if any(not _residual_ok(result.get(key, {}).get("max", np.inf), 1e-12, True)
           for key in ("fresh_map_validation", "fine_residual_diagnostic", "inversion_validation")):
        raise ValueError("N495 field independent 3N/5N or inversion residual exceeds target")
    return result


def _study_root():
    override = os.environ.get("BRESSLOFF_STUDY_ROOT")
    if override:
        return Path(override).resolve()
    candidates = [Path.cwd(), *_study_file_parents()]
    for candidate in candidates:
        if (candidate / "Figure38-123").is_dir() and (candidate / "Figure38-124").is_dir():
            return candidate.resolve()
    return Path.cwd().resolve()


def _study_file_parents():
    path = Path(__file__).resolve()
    return list(path.parents)


def _pause_paths():
    root = _study_root()
    return tuple(root / name / "PAUSE" for name in ("Figure38-123", "Figure38-124", "Figure38-125"))


def _pause_and_memory():
    root = _study_root()
    for marker in (root / "Figure38-123" / "PAUSE", root / "Figure38-124" / "PAUSE", root / "Figure38-125" / "PAUSE"):
        if marker.exists():
            raise RuntimeError("PAUSE sentinel present")
    available = _free_physical_memory()
    if available < 3 * 1024**3:
        raise MemoryError("free physical memory below 3 GiB")


def _free_physical_memory():
    if os.name == "nt" and hasattr(ctypes, "windll"):
        class MemoryStatus(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
                        ("total", ctypes.c_ulonglong), ("available", ctypes.c_ulonglong),
                        ("page", ctypes.c_ulonglong), ("page_available", ctypes.c_ulonglong),
                        ("virtual", ctypes.c_ulonglong), ("virtual_available", ctypes.c_ulonglong),
                        ("extended", ctypes.c_ulonglong)]
        value = MemoryStatus(); value.length = ctypes.sizeof(value)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(value)):
            raise RuntimeError("unable to query free memory")
        return int(value.available)
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        for line in meminfo.read_text(encoding="ascii").splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    raise RuntimeError("unable to query free memory on this platform")


def _bounded_seconds(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise ValueError("max-seconds must be finite and positive") from None
    if not np.isfinite(value) or value <= 0 or value > MAX_SECONDS:
        raise ValueError("max-seconds must be in (0, 7200]")
    return value


class _GuardedOperator:
    def __init__(self, inner):
        object.__setattr__(self, "_inner", inner)

    @property
    def max_seconds(self):
        return self._inner.max_seconds

    @max_seconds.setter
    def max_seconds(self, value):
        self._inner.max_seconds = value

    def apply(self, value):
        _pause_and_memory()
        result = self._inner.apply(value)
        _pause_and_memory()
        return result

    def multiply(self, value):
        _pause_and_memory()
        result = self._inner.multiply(value)
        _pause_and_memory()
        return result

    def __getattr__(self, name):
        return getattr(self._inner, name)


def _guarded_operator(field, max_seconds):
    _pause_and_memory()
    return _GuardedOperator(_ORIGINAL_OPERATOR(field, max_seconds))


def _guarded_independent(field, vector, rate):
    _pause_and_memory()
    result = _ORIGINAL_INDEPENDENT(field, vector, rate)
    _pause_and_memory()
    return result


def _compact_operator_factory(batch):
    def factory(field, max_seconds):
        _pause_and_memory()
        return _CompactAngularKrylov(field, max_seconds, batch)
    return factory


def validate_field(field_path):
    try:
        field = np.load(field_path, allow_pickle=False)
    except (OSError, ValueError) as exc:
        raise ValueError("N495 stationary field is required and must be readable") from exc
    if field.shape != (N, N, M) or field.dtype != np.float64 or not np.isfinite(field).all():
        raise ValueError("field must be finite float64 N495 x N495 x M96")
    _field_result(field_path)
    return field


def validate_field_sidecar(sidecar_path, field_path):
    return _field_result(field_path, sidecar_path)


def validate_warm(warm_path, kind):
    try:
        warm = np.load(warm_path, allow_pickle=False)
    except (OSError, ValueError) as exc:
        raise ValueError("verified N459 warm vector is required and must be readable") from exc
    if warm.shape != (WARM_N, WARM_N, M) or warm.dtype != np.float64 or not np.isfinite(warm).all():
        raise ValueError("warm start must be finite float64 N459 x N459 x M96")
    if sha256(warm_path) != expected_warm_hash(kind):
        raise ValueError("warm start does not match the verified N459 report")
    return warm


def _common(status, field_path, warm_path, row, kind, output_written):
    mode = {"first": "first", "deflated neighbor": "neighbor", "neighbor": "neighbor"}[kind]
    return {"format": FORMAT, "aggregate_version": "bressloff-spatial-modes-495-aggregate-v1", "mode_schema": "step124-first-neighbor-v1", "model_family": "bressloff_orientation_hypercolumn", "source_key": "bressloff-2001",
            "phase": mode, "kind": mode,
            "false_claim_flags": {"calibration_claim_allowed": False, "stability_claim_allowed": False},
            "implementation_status": f"N495 M96 {kind} spatial mode refinement",
            "public_claim_level": "conditional numerical diagnostic", "rights_status": "generated summary metrics only",
            "calibration_claim_allowed": False, "stability_claim_allowed": False, "status": status,
            "input": {"file": Path(field_path).name, "sha256": sha256(field_path), "shape": [N, N, M], "dtype": "float64"},
            "warm_start": {"file": Path(warm_path).name, "sha256": sha256(warm_path), "shape": [WARM_N, WARM_N, M], "source_n": WARM_N},
            "n": N, "m": M, "p": P, "q": Q, "mu": MU, "bias": BIAS, "shift": list(SHIFT),
            "aperture_nodes": ORDER, "response_grid": RESPONSE_GRID, "field_provenance_grid": FIELD_PROVENANCE_GRID,
            "operator": "isolated bressloff_spatial_modes_351 Krylov/deflation core; N495 schedule",
            "target_residual": TARGET, "eigenpair": row, "output_written": output_written,
            "cross_budget": preparation_contract()["cross_budget"],
            "unresolved_limits": ["Targeted warm-start modes are not a full spectral certificate.", "No stability, continuum, or calibration claim follows."]}


@contextmanager
def _solver_configuration(*, compact=False, batch=4):
    names = ("N", "M", "P", "WARM_N", "TARGET", "MAX_SECONDS", "ORDER", "_warm_hash", "_common", "validate_field", "validate_warm", "_operator", "_independent")
    saved, orders = {name: getattr(solver, name) for name in names}, dict(angular_krylov.ORDERS)
    solver.N, solver.M, solver.P, solver.WARM_N = N, M, P, WARM_N
    solver.TARGET, solver.MAX_SECONDS, solver.ORDER = TARGET, MAX_SECONDS, ORDER
    solver._warm_hash, solver._common = expected_warm_hash, _common
    solver.validate_field, solver.validate_warm = validate_field, validate_warm
    solver._operator = (_compact_operator_factory(batch) if compact else _guarded_operator)
    solver._independent = _guarded_independent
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


def run_first(field_path, warm_path, output_path, report_path, max_seconds=MAX_SECONDS, *, compact=False, batch=4, newton=False, lean=False, initial_decay_cap_from_warm_flag=False, status_path=None, checkpoint_dir=None, checkpoint_every=32, resume=False):
    if newton:
        return _run_newton("first", field_path, warm_path, output_path, report_path, max_seconds, status_path=status_path, lean=lean, initial_decay_cap_from_warm_flag=initial_decay_cap_from_warm_flag, checkpoint_dir=checkpoint_dir, checkpoint_every=checkpoint_every, resume=resume)
    max_seconds = _bounded_seconds(max_seconds)
    _pause_and_memory()
    validate_field(field_path); validate_warm(warm_path, "first")
    with _solver_configuration(compact=compact, batch=batch):
        report = solver.run_first(field_path, warm_path, output_path, report_path, max_seconds)
    _pause_and_memory()
    report["reproducible_cli"] = f"python tools/bressloff_spatial_modes_495.py --first --input Figure38-124/spatial_495/m96-495.npy --warm Figure38-122/spatial_modes_459/first-459.npy --out Figure38-124/spatial_modes_495/first-495.npy --report Figure38-124/spatial_modes_495/first-495.json --max-seconds {max_seconds:g}"
    if compact:
        report["operator"] = f"compact bounded angular batches of {batch}; parity-equivalent Toeplitz symbol"
        report["reproducible_cli"] += f" --compact --batch {batch}"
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
        raise ValueError(f"{kind}-495 vector shape, dtype, or finiteness mismatch")
    norm = float(np.linalg.norm(vector.ravel()))
    if not np.isfinite(norm) or abs(norm - 1.0) > 1e-10:
        raise ValueError(f"{kind}-495 vector is not unit normalized")
    return vector


def _validate_mode_report(report_path, kind, output_path):
    report_path, output_path = Path(report_path), Path(output_path)
    if not report_path.is_file():
        raise ValueError(f"missing specified {kind}-495 sidecar")
    report = _read(report_path)
    pair = report.get("eigenpair") or {}
    _validate_mode_metadata(report, kind)
    _validate_vector(output_path, kind)
    if (report.get("status") != "converged"
            or report.get("output_written") is not True
            or pair.get("vector_sha256") != sha256(output_path)):
        raise ValueError(f"{kind}-495 has no verified output")
    try:
        norm_error = abs(float(pair.get("vector_norm")) - 1.0)
    except (TypeError, ValueError):
        norm_error = np.inf
    if not _residual_ok(norm_error, 1e-10, True):
        raise ValueError(f"{kind}-495 report does not certify unit norm")
    checks = pair.get("independent_check", {})
    if any(not _residual_ok(checks.get(key, np.inf), TARGET)
           for key in ("physical_residual", "metric_residual")):
        raise ValueError(f"{kind}-495 independent residual exceeds target")
    residuals = (("eigen_residual",) if kind == "first" else
                 ("projected_residual", "original_full_unprojected_residual"))
    if any(not _residual_ok(pair.get(key, np.inf), TARGET)
           for key in residuals):
        raise ValueError(f"{kind}-495 residual exceeds target")
    if (kind == "neighbor"
            and not _residual_ok(pair.get("d_weighted_orthogonality", np.inf), 1e-10)):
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
    report_path = directory / f"{kind}-495.json"
    output = directory / f"{kind}-495.npy"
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


def _newton_modules():
    """Load the sibling modules only when the opt-in Newton path is requested."""
    import importlib
    return importlib.import_module("bressloff_spatial_newton"), importlib.import_module("bressloff_spatial_stream")


def _independent_verify(field, vector, rate, guard, lean=False):
    guard()
    if lean:
        import importlib
        verifier = importlib.import_module("bressloff_spatial_verify")
        result = verifier.verify_vector(field, vector, rate, order=ORDER, guard=guard)
    else:
        with _solver_configuration():
            result = angular_krylov.verify_vector(field, vector, rate, order=ORDER)
    guard()
    return result


def _lean_required_free_bytes(neighbor=False):
    vector_bytes = N * N * M * np.dtype(np.float64).itemsize
    field_bytes = vector_bytes
    warm_bytes = WARM_N * WARM_N * M * np.dtype(np.float64).itemsize
    live_vectors = 8 if neighbor else 6
    import bressloff_spatial_stream as streamed
    operator_bytes = max(770 * 2**20, int(streamed.memory_estimate()))
    setup_peak = field_bytes + warm_bytes + (vector_bytes if neighbor else 0) + operator_bytes
    solve_peak = live_vectors * vector_bytes + operator_bytes
    # The stream remains live during the warm reload and neighbor projection.
    # Include the scratch vector for each scaled subtraction.
    overlap_peak = (8 if neighbor else 4) * vector_bytes + operator_bytes
    verify_peak = field_bytes + vector_bytes + int(1.65 * 2**30)
    margin = 160 * 2**20
    peak = max(setup_peak, solve_peak, overlap_peak, verify_peak) + margin
    return int(peak + 3 * 2**30), {"vector_bytes_each": vector_bytes, "operator_bytes": operator_bytes,
        "live_vector_slots": live_vectors, "setup_peak_bytes": setup_peak, "solve_peak_bytes": solve_peak,
        "overlap_projection_peak_bytes": overlap_peak, "verify_peak_bytes": verify_peak,
        "explicit_margin_bytes": margin, "estimated_peak_bytes": peak,
        "estimated_peak_gib": peak / 2**30, "free_floor_bytes": 3 * 2**30,
        "ownership": "take_ownership=True; seed may be overwritten",
        "phases": "max(solve, independent verification), excluding optional checkpoint I/O"}


def _newton_required_free_bytes(neighbor=False):
    vector_bytes = N * N * M * np.dtype(np.float64).itemsize
    size = next_fast_len(2 * N - 1, real=True)
    symbol_bytes = M * size * (size // 2 + 1) * np.dtype(np.float64).itemsize
    stream_diagonal = vector_bytes
    inputs = vector_bytes + (WARM_N * WARM_N * M * np.dtype(np.float64).itemsize)
    if neighbor:
        inputs += vector_bytes
    peak = 16 * vector_bytes + symbol_bytes + stream_diagonal + inputs
    return int(peak + 3 * 2**30), {"vector_bytes_each": vector_bytes, "symbol_bytes": symbol_bytes,
                                  "stream_diagonal_bytes": stream_diagonal,
                                  "live_vector_slots": 16, "estimated_peak_bytes": peak}


def _newton_pause_guard(status_path, started, max_seconds):
    state = {"actions": 0, "last_status": 0.0}

    def guard():
        _pause_and_memory()
        state["actions"] += 1
        elapsed = __import__("time").monotonic() - started
        if elapsed > max_seconds:
            raise TimeoutError("Newton time budget exhausted")
        if status_path is not None and elapsed - state["last_status"] >= 1.0:
            status_path.parent.mkdir(parents=True, exist_ok=True)
            status_path.write_text(json.dumps({"pid": os.getpid(), "elapsed_seconds": elapsed,
                                               "actions": state["actions"]}, allow_nan=False) + "\n", encoding="utf-8")
            state["last_status"] = elapsed
    return guard, state


def _checkpoint_identity(kind, field_path, warm_path, saved_path, effective_cap, lean):
    identity = {
        "schema": "bressloff-spatial-modes-495-newton-checkpoint-v1",
        "mode": kind, "n": N, "m": M, "p": P, "warm_n": WARM_N,
        "aperture_nodes": ORDER, "response_grid": RESPONSE_GRID,
        "field_provenance_grid": FIELD_PROVENANCE_GRID, "mu": float(MU),
        "bias": float(BIAS), "shift": [float(value) for value in SHIFT],
        "tol": FULL_SOLVE_TARGET, "max_newton": 20, "max_cg": 600,
        "cg_tol": 1e-11, "target_residual": TARGET,
        "full_solve_target": FULL_SOLVE_TARGET, "independent_target": INDEPENDENT_TARGET,
        "metric_target": INDEPENDENT_TARGET, "weighted_orthogonality_target": 1e-10,
        "operator": "StreamedKrylov kernel includes mu",
        "mu_argument": 1.0, "lean": bool(lean),
        "verifier": "bressloff_spatial_verify.verify_vector" if lean else "bressloff_angular_krylov.verify_vector",
        "field": {"name": "Figure38-124/spatial_495/m96-495.npy", "sha256": sha256(field_path)},
        "warm": {"name": f"Figure38-122/spatial_modes_459/{kind}-459.npy", "sha256": sha256(warm_path)},
        "first": None if saved_path is None else {
            "name": "Figure38-124/spatial_modes_495/first-495.npy", "sha256": sha256(saved_path)},
        "initial_decay_cap": _finite_or_none(effective_cap),
        "initial_decay_cap_source": (f"reports/bressloff-spatial-modes-459.json#/{kind}/eigenpair/shifted_rate"
                                      if effective_cap is not None else None),
    }
    return identity


def _run_newton(kind, field_path, warm_path, output_path, report_path, max_seconds=MAX_SECONDS,
                saved_path=None, status_path=None, lean=False, initial_decay_cap_from_warm_flag=False,
                checkpoint_dir=None, checkpoint_every=32, resume=False):
    import time
    newton, streamed = _newton_modules()
    field_path, warm_path, output_path, report_path = map(Path, (field_path, warm_path, output_path, report_path))
    max_seconds = _bounded_seconds(max_seconds)
    status_path = None if status_path is None else Path(status_path)
    checkpoint_dir = None if checkpoint_dir is None else Path(checkpoint_dir)
    if checkpoint_dir is not None and not lean:
        raise ValueError("checkpointing requires lean Newton mode")
    if resume and checkpoint_dir is None:
        raise ValueError("--resume requires --checkpoint-dir")
    if checkpoint_dir is not None and (isinstance(checkpoint_every, bool) or int(checkpoint_every) <= 0):
        raise ValueError("checkpoint_every must be a positive integer")
    checkpoint_every = int(checkpoint_every)
    required_free, estimate = (_lean_required_free_bytes(kind == "neighbor") if lean
                               else _newton_required_free_bytes(kind == "neighbor"))
    _pause_and_memory()
    if _free_physical_memory() < required_free:
        raise MemoryError("Newton startup gate: insufficient free memory for combined vectors and stream storage")
    field = validate_field(field_path)
    warm = validate_warm(warm_path, kind)
    saved = None
    if kind == "neighbor":
        if saved_path is None:
            raise ValueError("Newton neighbor requires a verified first mode")
        saved_path = Path(saved_path)
        _bind_verified_first(saved_path, field_path)
        saved = _validate_vector(saved_path, "first")
    started = time.monotonic()
    guard, state = _newton_pause_guard(status_path, started, max_seconds)
    stream = streamed.StreamedKrylov(field, order=ORDER, guard=guard)
    shape = stream.shape
    def multiply(value, out=None):
        result = stream.multiply(value.reshape(shape), None if out is None else out.reshape(shape))
        return out if out is not None else result.ravel()
    def kernel(value, out=None):
        result = stream.kernel(value.reshape(shape), None if out is None else out.reshape(shape))
        return out if out is not None else result.ravel()
    seed = solver.centered_fourier_pad(warm, N).reshape(-1)
    del warm, field
    solve_kwargs = dict(mu=1.0, verified_first=None if saved is None else saved.reshape(-1),
                        tol=FULL_SOLVE_TARGET, max_newton=20, max_cg=600, cg_tol=1e-11,
                        pause_paths=_pause_paths(), pause_check=lambda: False,
                        local=stream.local, diagonal=stream.diagonal)
    effective_cap = None
    if initial_decay_cap_from_warm_flag:
        effective_cap = initial_decay_cap_from_warm(kind)
        solve_kwargs["initial_decay_cap"] = effective_cap
    if lean:
        solve_kwargs["take_ownership"] = True
        solve_kwargs["lean"] = True
    checkpoint_identity = None
    if checkpoint_dir is not None:
        checkpoint_identity = _checkpoint_identity(kind, field_path, warm_path, saved_path,
                                                    effective_cap, lean)
        solve_kwargs.update(checkpoint_dir=checkpoint_dir,
                            checkpoint_identity=checkpoint_identity,
                            checkpoint_every=checkpoint_every, resume=bool(resume))
    result = newton.solve(seed, multiply, kernel, **solve_kwargs)
    del solve_kwargs
    vector = np.ascontiguousarray(result.x, dtype=np.float64)
    norm = float(np.linalg.norm(vector))
    if lean:
        del seed
        _pause_and_memory()
        warm_again = validate_warm(warm_path, kind)
        warm_seed = solver.centered_fourier_pad(warm_again, N).reshape(-1)
        warm_overlap = float(accepted.overlap(vector, warm_seed)) if np.isfinite(norm) and norm > 0 else np.nan
        del warm_again, warm_seed
    else:
        warm_overlap = float(accepted.overlap(vector, seed)) if np.isfinite(norm) and norm > 0 else np.nan
        del seed
    accepted_newton = (result.status == "converged" and np.isfinite(result.rate)
                       and np.isfinite(result.physical_residual) and np.isfinite(result.norm_error)
                       and np.isfinite(norm) and result.physical_residual < FULL_SOLVE_TARGET
                       and result.norm_error < 1e-10 and abs(norm - 1.0) < 1e-10)
    rate = _finite_or_none(result.rate)
    # Returning from solve with resume=True means the core accepted and
    # validated its journal; missing/invalid journals are core errors.
    restarted = bool(resume)
    row = {"eigenvalue_two_I_plus_J": [None if rate is None else rate + 2.0, 0.0],
           "shifted_rate": rate, "eigen_residual": _finite_or_none(result.physical_residual),
           "vector_norm": _finite_or_none(norm), "warm_overlap": _finite_or_none(warm_overlap),
           "newton": {"status": result.status, "tol": FULL_SOLVE_TARGET, "max_newton": 20,
                      "max_cg": 600, "cg_tol": 1e-11, "kernel_includes_mu": True,
                      "mu_argument": 1.0, "lean": lean,
                      "newton_iterations": _finite_or_none(getattr(result, "newton_iterations", None)),
                      "cg_iterations": _finite_or_none(getattr(result, "cg_iterations", None)),
                      "curvature_breakdowns": _finite_or_none(getattr(result, "curvature_breakdowns", None)),
                      "actions": _finite_or_none(getattr(result, "actions", None)),
                      "initial_decay_cap": effective_cap,
                      "initial_decay_cap_source": f"reports/bressloff-spatial-modes-459.json#/{kind}/eigenpair/shifted_rate" if effective_cap is not None else None,
                      "independent_verifier": "bressloff_spatial_verify.verify_vector" if lean else "bressloff_angular_krylov.verify_vector",
                      "startup_memory": estimate,
                      "checkpoint": None if checkpoint_dir is None else {
                          "schema": "bressloff-spatial-modes-495-newton-checkpoint-v1",
                          "every": checkpoint_every, "resume_requested": bool(resume), "restarted": restarted,
                          "state": "restarted" if restarted else ("resume_requested_fresh" if resume else "fresh")}}}
    saved_flat = saved_s = s_vector = j_vector = projected = original = None
    if kind == "neighbor":
        if accepted_newton:
            saved_flat = saved.reshape(-1); saved_s = np.empty_like(saved_flat)
            stream.multiply(saved, out=saved_s.reshape(shape))
            denom = float(np.dot(saved_flat, saved_s)); s_vector = np.empty_like(vector)
            stream.multiply(vector.reshape(shape), out=s_vector.reshape(shape))
            j_vector = np.empty_like(vector); stream.kernel(s_vector.reshape(shape), out=j_vector.reshape(shape)); j_vector -= vector
            coefficient = float(np.dot(saved_s, j_vector)) / denom
            projected = np.empty_like(j_vector); np.copyto(projected, j_vector)
            projected -= coefficient * saved_flat; projected -= result.rate * vector
            original = np.empty_like(j_vector); np.copyto(original, j_vector)
            original -= result.rate * vector
            orth = abs(float(np.dot(saved_s, vector))) / np.sqrt(denom * float(np.dot(vector, s_vector)))
        else:
            denom = np.nan; projected = original = np.full_like(vector, np.nan); orth = np.nan
        row.update(projected_residual=_finite_or_none(np.linalg.norm(projected)), deflation_residual=_finite_or_none(np.linalg.norm(projected)),
                   original_full_unprojected_residual=_finite_or_none(np.linalg.norm(original)), original_physical_residual=_finite_or_none(np.linalg.norm(original)),
                   d_weighted_orthogonality=_finite_or_none(orth), saved_mode_d_norm=_finite_or_none(denom))
        accepted_newton = (accepted_newton and np.linalg.norm(projected) < FULL_SOLVE_TARGET
                           and np.linalg.norm(original) < FULL_SOLVE_TARGET and orth < 1e-10)
    del saved_flat, saved_s, s_vector, j_vector, projected, original
    del stream
    del saved
    _pause_and_memory()
    if accepted_newton:
        field = validate_field(field_path)
        check = _independent_verify(field, vector.reshape(shape), result.rate, guard, lean=lean)
        row["independent_check"] = _json_safe(check)
        accepted_newton = (isinstance(check, dict) and
                           all(_residual_ok(check.get(key), INDEPENDENT_TARGET)
                               for key in ("physical_residual", "metric_residual")))
        del field
    if accepted_newton:
        output_path.parent.mkdir(parents=True, exist_ok=True); np.save(output_path, vector.reshape(shape), allow_pickle=False)
        row["vector_sha256"] = sha256(output_path)
    status = "converged" if accepted_newton else "failed_newton_validation"
    report = _common(status, field_path, warm_path, row, "deflated neighbor" if kind == "neighbor" else "first", accepted_newton)
    report["operator"] = "StreamedKrylov S.multiply/kernel; kernel includes mu; Newton called with mu=1.0"
    lean_flag = "--lean " if lean else ""
    cap_flag = "--initial-decay-cap-from-warm " if effective_cap is not None else ""
    checkpoint_flag = (f"--checkpoint-dir Figure38-124/spatial_modes_495/checkpoints/{kind} "
                       f"--checkpoint-every {checkpoint_every} ") if checkpoint_dir is not None else ""
    report["reproducible_cli"] = (f"python tools/bressloff_spatial_modes_495.py --{kind} --newton {lean_flag}{cap_flag}"
        f"{checkpoint_flag}"
        f"--input Figure38-124/spatial_495/m96-495.npy "
        + ("--saved Figure38-124/spatial_modes_495/first-495.npy " if kind == "neighbor" else "")
        + f"--warm Figure38-122/spatial_modes_459/{kind}-459.npy "
        f"--out Figure38-124/spatial_modes_495/{kind}-495.npy "
        f"--report Figure38-124/spatial_modes_495/{kind}-495.json --max-seconds {max_seconds:g}")
    if kind == "neighbor":
        report["saved_mode"] = {"file": saved_path.name, "sha256": sha256(saved_path)}
    return _write(report, report_path)


def run_neighbor(field_path, saved_path, warm_path, output_path, report_path, max_seconds=MAX_SECONDS, *, compact=False, batch=4, newton=False, lean=False, initial_decay_cap_from_warm_flag=False, status_path=None, checkpoint_dir=None, checkpoint_every=32, resume=False):
    if newton:
        return _run_newton("neighbor", field_path, warm_path, output_path, report_path, max_seconds, saved_path=saved_path, status_path=status_path, lean=lean, initial_decay_cap_from_warm_flag=initial_decay_cap_from_warm_flag, checkpoint_dir=checkpoint_dir, checkpoint_every=checkpoint_every, resume=resume)
    max_seconds = _bounded_seconds(max_seconds)
    _pause_and_memory()
    validate_field(field_path)
    validate_warm(warm_path, "neighbor")
    first_report = Path(saved_path).parent / "first-495.json"
    _bind_verified_first(saved_path, field_path)
    with _solver_configuration(compact=compact, batch=batch):
        report = solver.run_neighbor(
            field_path, saved_path, warm_path, output_path, report_path,
            max_seconds, first_report_path=first_report)
    _pause_and_memory()
    report["reproducible_cli"] = (
        "python tools/bressloff_spatial_modes_495.py --neighbor "
        "--input Figure38-124/spatial_495/m96-495.npy "
        "--saved Figure38-124/spatial_modes_495/first-495.npy "
        "--warm Figure38-122/spatial_modes_459/neighbor-459.npy "
        "--out Figure38-124/spatial_modes_495/neighbor-495.npy "
        "--report Figure38-124/spatial_modes_495/neighbor-495.json "
        f"--max-seconds {max_seconds:g}")
    if compact:
        report["operator"] = f"compact bounded angular batches of {batch}; parity-equivalent Toeplitz symbol"
        report["reproducible_cli"] += f" --compact --batch {batch}"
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
    field = directory.parent / "spatial_495" / "m96-495.npy"; field_result = _field_result(field); field_hash = sha256(field)
    if field_result["fine_diagnostic_p"] != 5 * N or any(r["input"]["sha256"] != field_hash for r in (first, neighbor)): raise ValueError("field provenance mismatch")
    old = _read(REPO_ROOT / "reports/bressloff-spatial-modes-459.json")
    relative = {f"{kind}_459_to_495": rate_budget.differences(old[kind]["eigenpair"]["shifted_rate"], current["eigenpair"]["shifted_rate"], old[kind]["eigenpair"]["independent_check"]["metric_residual"], current["eigenpair"]["independent_check"]["metric_residual"]) for kind, current in (("first", first), ("neighbor", neighbor))}
    result = {"format": FORMAT, "aggregate_version": "bressloff-spatial-modes-495-aggregate-v1", "model_family": first["model_family"], "source_key": first["source_key"], "implementation_status": "assembled verified N495 spatial modes", "public_claim_level": "conditional numerical diagnostic", "rights_status": "generated summary metrics only", "status": "assembled", "calibration_claim_allowed": False, "stability_claim_allowed": False, "n": N, "m": M, "p": P, "q": Q, "mu": MU, "bias": BIAS, "shift": list(SHIFT), "aperture_nodes": ORDER, "response_grid": RESPONSE_GRID, "field_provenance_grid": FIELD_PROVENANCE_GRID, "first": first, "neighbor": neighbor, "relative_rate_differences": relative, "cross_budget": preparation_contract()["cross_budget"], "unresolved_limits": ["Targeted modes are not a full spectral certificate.", "No integration, stability, continuum, or calibration claim follows."], "reproducible_cli": "python tools/bressloff_spatial_modes_495.py --assemble Figure38-124/spatial_modes_495 --report reports/bressloff-spatial-modes-495.json"}
    return _write(result, report_path) if report_path else result


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__); group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--first", action="store_true"); group.add_argument("--neighbor", action="store_true"); group.add_argument("--assemble", type=Path)
    parser.add_argument("--input", type=Path); parser.add_argument("--warm", type=Path); parser.add_argument("--saved", type=Path); parser.add_argument("--out", type=Path); parser.add_argument("--report", type=Path, required=True); parser.add_argument("--max-seconds", type=float, default=MAX_SECONDS); parser.add_argument("--compact", action="store_true"); parser.add_argument("--batch", type=int, default=4); parser.add_argument("--newton", action="store_true"); parser.add_argument("--lean", action="store_true"); parser.add_argument("--initial-decay-cap-from-warm", action="store_true"); parser.add_argument("--checkpoint-dir", type=Path); parser.add_argument("--checkpoint-every", type=int); parser.add_argument("--resume", action="store_true"); parser.add_argument("--status", type=Path)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.lean and not args.newton: parser.error("--lean requires --newton")
    if args.initial_decay_cap_from_warm and not args.newton: parser.error("--initial-decay-cap-from-warm requires --newton")
    checkpoint_requested = (args.checkpoint_dir is not None or args.resume or
                            args.checkpoint_every is not None)
    if args.assemble is not None and checkpoint_requested:
        parser.error("checkpointing is unavailable for --assemble")
    if checkpoint_requested:
        if not (args.newton and args.lean): parser.error("checkpointing requires --lean --newton")
        if args.checkpoint_dir is None and args.resume: parser.error("--resume requires --checkpoint-dir")
        if args.checkpoint_dir is None and args.checkpoint_every is not None: parser.error("--checkpoint-every requires --checkpoint-dir")
        if args.checkpoint_every is not None and args.checkpoint_every <= 0: parser.error("--checkpoint-every must be positive")
    args.checkpoint_every = 32 if args.checkpoint_every is None else args.checkpoint_every
    if args.first: result = run_first(args.input, args.warm, args.out, args.report, args.max_seconds, compact=args.compact, batch=args.batch, newton=args.newton, lean=args.lean, initial_decay_cap_from_warm_flag=args.initial_decay_cap_from_warm, status_path=args.status, checkpoint_dir=args.checkpoint_dir, checkpoint_every=args.checkpoint_every, resume=args.resume)
    elif args.neighbor: result = run_neighbor(args.input, args.saved, args.warm, args.out, args.report, args.max_seconds, compact=args.compact, batch=args.batch, newton=args.newton, lean=args.lean, initial_decay_cap_from_warm_flag=args.initial_decay_cap_from_warm, status_path=args.status, checkpoint_dir=args.checkpoint_dir, checkpoint_every=args.checkpoint_every, resume=args.resume)
    else: result = assemble(args.assemble, args.report)
    print(json.dumps({"status": result["status"]}, indent=2))


if __name__ == "__main__": main()
