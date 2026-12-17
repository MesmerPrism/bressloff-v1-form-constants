"""Portable N495 stationary refinement recovered from the verified N459 worker."""
import argparse
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
import time
from pathlib import Path

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np
from scipy.signal import resample

N, M = 495, 96
Q, MU, BIAS = 1.0036017573926368, 0.9953930048807454, 0.01
CONFIG = {"n": N, "m": M, "q": Q, "mu": MU, "bias": BIAS,
          "response_grid": 1485, "fine_diagnostic_p": 2475,
          "aperture_nodes": 4698, "tolerance": 1e-12}
CONFIG_SHA256 = hashlib.sha256(
    json.dumps(CONFIG, sort_keys=True, separators=(",", ":")).encode()
).hexdigest()
REPORT_KEYS = {"stationary_solve_performed", "rows", "schedule", "tolerance",
               "inversion_validation", "relative_l2_to_n459",
               "warm_interpolation_drift", "fresh_map_validation",
               "fine_residual_diagnostic"}
DEFAULT_TIMEOUT_SECONDS = 95 * 60
LOW_MEMORY_THRESHOLD = 8 * 1024**3
FORCED_LOW_MEMORY_START = int(6.5 * 1024**3)
MIN_AVAILABLE_MEMORY = 3 * 1024**3
PATH_CHUNK_ROWS = 8192
DEFAULT_MEMORY_WAIT_SECONDS = 0
MAX_MEMORY_WAIT_SECONDS = 240
RECOVERED_MEMORY = int(3.75 * 1024**3)


def load_core(repo_root):
    repo_tools = Path(repo_root) / "tools"
    if str(repo_tools) not in sys.path:
        sys.path.insert(0, str(repo_tools))
    path = repo_tools / "bressloff_spatial_423.py"
    spec = importlib.util.spec_from_file_location("_bressloff_spatial_423_core_495", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def validate_field(field):
    if field.shape != (N, N, M) or field.dtype != np.float64 or not np.isfinite(field).all():
        raise ValueError("expected validated float64 N495 M96 field")
    return field


def warm_interpolate(field):
    if field.shape != (459, 459, M) or field.dtype != np.float64:
        raise ValueError("expected validated float64 N459 M96 field")
    out = resample(resample(field, N, axis=0), N, axis=1).real
    return validate_field(np.asarray(out, dtype=np.float64))


def check_pause(markers):
    for marker in markers:
        if marker and Path(marker).exists():
            raise RuntimeError(f"PAUSE sentinel present: {marker}")


def _memory_available():
    try:
        import psutil
        return int(psutil.virtual_memory().available)
    except ImportError:
        pass
    if os.name == "nt":
        import ctypes

        class _MemoryStatus(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_uint32), ("dwMemoryLoad", ctypes.c_uint32),
                        ("ullTotalPhys", ctypes.c_uint64), ("ullAvailPhys", ctypes.c_uint64),
                        ("ullTotalPageFile", ctypes.c_uint64), ("ullAvailPageFile", ctypes.c_uint64),
                        ("ullTotalVirtual", ctypes.c_uint64), ("ullAvailVirtual", ctypes.c_uint64),
                        ("ullAvailExtendedVirtual", ctypes.c_uint64)]

        status = _MemoryStatus()
        status.dwLength = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return int(status.ullAvailPhys)
    try:
        pages = os.sysconf("SC_AVPHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        return int(pages * page_size)
    except (AttributeError, OSError, ValueError):
        return None


def memory_guard(minimum, label):
    available = _memory_available()
    if available is None:
        raise RuntimeError(f"available memory could not be measured for {label} guard")
    if available < minimum:
        raise RuntimeError(f"available memory below {label} guard")


def wait_for_memory(wait_seconds, markers, started, timeout_seconds=DEFAULT_TIMEOUT_SECONDS):
    """Wait at a clean boundary for memory recovery without retaining new arrays."""
    wait_seconds = max(0, min(int(wait_seconds), MAX_MEMORY_WAIT_SECONDS))
    check_pause(markers)
    available = _memory_available()
    if available is not None and available >= MIN_AVAILABLE_MEMORY:
        return True
    if wait_seconds == 0:
        return False
    deadline = min(time.monotonic() + wait_seconds, started + timeout_seconds)
    while time.monotonic() < deadline:
        check_pause(markers)
        if time.monotonic() - started >= timeout_seconds:
            return False
        available = _memory_available()
        if available is not None and available > RECOVERED_MEMORY:
            return True
        remaining = max(0.0, deadline - time.monotonic())
        if remaining == 0:
            break
        time.sleep(min(2, remaining))
    check_pause(markers)
    return False


def _finite_arrays(*arrays):
    return all(np.isfinite(array).all() for array in arrays)


def scaled_type2_candidate_chunked(x, d, history_x, history_d, memory=6, chunk_rows=None):
    """Memory-bounded equivalent of core.ac.scaled_type2_candidate.

    History entries may be ndarray-like objects or read-only memmaps. Only one
    chunk of each history difference is materialized at a time.
    """
    path_mode = any(isinstance(value, (str, Path)) for value in (*history_x, *history_d))
    if chunk_rows is None:
        chunk_rows = PATH_CHUNK_ROWS if path_mode else 128
    count = min(memory, len(history_d) - 1)
    if count == 0:
        return x + d, 0, 0.0
    flat_d = d.reshape(-1)
    size = flat_d.size
    def chunk(value, start, stop):
        if isinstance(value, (str, Path)):
            mapped = np.load(value, mmap_mode="r", allow_pickle=False)
            try:
                return np.array(mapped.reshape(-1)[start:stop], copy=True)
            finally:
                del mapped
        return value.reshape(-1)[start:stop]

    flat_history_d = [(history_d[-i], history_d[-i - 1]) for i in range(1, count + 1)]
    gram = np.zeros((count, count), dtype=np.float64)
    rhs_small = np.zeros(count, dtype=np.float64)
    for start in range(0, size, chunk_rows * d.shape[-1]):
        stop = min(start + chunk_rows * d.shape[-1], size)
        current = flat_d[start:stop]
        differences = [chunk(previous, start, stop) - chunk(older, start, stop)
                       for previous, older in flat_history_d]
        for i in range(count):
            rhs_small[i] += np.vdot(differences[i], current).real
            for j in range(i, count):
                value = np.vdot(differences[i], differences[j]).real
                gram[i, j] += value
                if j != i:
                    gram[j, i] += value
    diagonal_scale = float(np.max(np.abs(np.diag(gram))))
    regularizer = 1e-12 * diagonal_scale
    if regularizer:
        gamma = np.linalg.solve(gram + regularizer * np.eye(count), rhs_small)
    else:
        gamma = np.linalg.lstsq(gram, rhs_small, rcond=None)[0]
    candidate = np.ascontiguousarray(x + d, dtype=np.float64)
    flat_candidate = candidate.reshape(-1)
    if not np.shares_memory(flat_candidate, candidate):
        raise RuntimeError("candidate flattening must share C-order storage")
    flat_history_g = [(history_x[-i], history_d[-i], history_x[-i - 1], history_d[-i - 1])
                      for i in range(1, count + 1)]
    for start in range(0, size, chunk_rows * d.shape[-1]):
        stop = min(start + chunk_rows * d.shape[-1], size)
        for coefficient, (new_x, new_d, old_x, old_d) in zip(gamma, flat_history_g):
            delta_g = ((chunk(new_x, start, stop) + chunk(new_d, start, stop)) -
                       (chunk(old_x, start, stop) + chunk(old_d, start, stop)))
            flat_candidate[start:stop] -= coefficient * delta_g
    return candidate, count, regularizer


class DiskHistory:
    """Fresh, owned history backed by .npy files and read-only memmaps."""

    def __init__(self, directory, fresh=False):
        parent = Path(directory)
        self.directory = Path(tempfile.mkdtemp(prefix=".type2-history-", dir=parent)) if fresh else parent
        if not fresh:
            self.directory.mkdir(parents=True, exist_ok=False)
        self._owner_token = f"{os.getpid()}:{time.time_ns()}"
        self._owner_file = self.directory / ".owner"
        with self._owner_file.open("x", encoding="utf-8") as stream:
            stream.write(self._owner_token)
        self.x_paths, self.d_paths = [], []
        self._next_index = 0

    def append(self, x, d):
        index = self._next_index
        self._next_index += 1
        x_path = self.directory / f"x-{index:03d}.npy"
        d_path = self.directory / f"d-{index:03d}.npy"
        np.save(x_path, np.ascontiguousarray(np.asarray(x, dtype=np.float64)), allow_pickle=False)
        np.save(d_path, np.ascontiguousarray(np.asarray(d, dtype=np.float64)), allow_pickle=False)
        self.x_paths.append(x_path)
        self.d_paths.append(d_path)

    def _maps(self, paths):
        return [np.load(path, mmap_mode="r", allow_pickle=False) for path in paths]

    @property
    def x(self):
        return self._maps(self.x_paths)

    @property
    def d(self):
        return self._maps(self.d_paths)

    def trim(self, keep=7):
        while len(self.x_paths) > keep:
            for paths in (self.x_paths, self.d_paths):
                paths.pop(0).unlink(missing_ok=True)

    def cleanup(self):
        try:
            if self._owner_file.read_text(encoding="utf-8") != self._owner_token:
                raise RuntimeError("history ownership marker mismatch")
            for path in (*self.x_paths, *self.d_paths):
                path.unlink(missing_ok=True)
            self._owner_file.unlink(missing_ok=True)
            self.directory.rmdir()
        except (FileNotFoundError, OSError):
            pass


def _atomic_npz(path, **values):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".checkpoint-", suffix=".npz", dir=target.parent)
    os.close(fd)
    try:
        with open(temporary, "wb") as stream:
            np.savez(stream, **values)
            stream.flush()
            os.fsync(stream.fileno())
        replace_with_retry(temporary, target)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def replace_with_retry(source, destination, retries=8, delay=0.25):
    """Replace with bounded exponential retry for transient Windows locks."""
    for attempt in range(retries + 1):
        try:
            os.replace(source, destination)
            return
        except PermissionError:
            if attempt >= retries:
                raise
            time.sleep(delay * (2 ** attempt))


def _safe_status(path, **values):
    """Best-effort progress status; checkpoint durability remains authoritative."""
    target = Path(path)
    temporary = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(json.dumps(values, sort_keys=True) + "\n", encoding="utf-8")
        replace_with_retry(temporary, target)
    except (OSError, PermissionError):
        try:
            if temporary.exists():
                temporary.unlink()
        except OSError:
            pass


def write_checkpoint(path, field, residual, iteration, rows, input_sha256, config_sha256):
    _atomic_npz(path, field=field, residual=residual, iteration=np.array(iteration),
                rows=np.array(json.dumps(rows)), input_sha256=np.array(input_sha256),
                config_sha256=np.array(config_sha256))


def save_field(field, path):
    validate_field(field)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{target.stem}-", suffix=".npy", dir=target.parent)
    os.close(fd)
    try:
        with open(temporary, "wb") as stream:
            np.save(stream, field, allow_pickle=False)
            stream.flush()
            os.fsync(stream.fileno())
        loaded = np.load(temporary, allow_pickle=False)
        if loaded.dtype != np.float64 or not np.array_equal(loaded, field):
            raise ValueError("field export roundtrip failed")
        replace_with_retry(temporary, target)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def write_success_report(result, path):
    """Create the requested report only after all validations have succeeded."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(result, indent=2, allow_nan=False) + "\n").encode("utf-8")
    if target.exists():
        if target.read_bytes() != payload:
            raise FileExistsError(f"existing report differs: {target}")
        return
    with target.open("xb") as stream:
        stream.write(payload)


def load_checkpoint(path, input_sha256, config_sha256, max_calls):
    metadata = load_checkpoint_metadata(path, input_sha256, config_sha256, max_calls)
    with np.load(path, allow_pickle=False) as saved:
        field = np.asarray(saved["field"], dtype=np.float64)
        residual = np.asarray(saved["residual"], dtype=np.float64)
    calls, rows = metadata
    validate_field(field)
    if residual.shape != field.shape or not np.isfinite(residual).all():
        raise ValueError("invalid checkpoint residual")
    if calls < 0 or calls > max_calls or len(rows) != calls:
        raise ValueError("invalid checkpoint iteration rows")
    return field, residual, calls, rows


def load_checkpoint_metadata(path, input_sha256, config_sha256, max_calls):
    with np.load(path, allow_pickle=False) as saved:
        for key in ("field", "residual", "iteration", "rows", "input_sha256", "config_sha256"):
            if key not in saved or (key not in ("field", "residual") and saved[key].ndim != 0):
                raise ValueError("invalid checkpoint metadata")
        if str(saved["input_sha256"]) != input_sha256:
            raise ValueError("unverified checkpoint source")
        if str(saved["config_sha256"]) != config_sha256:
            raise ValueError("checkpoint config mismatch")
        calls = int(saved["iteration"])
        rows = json.loads(str(saved["rows"]))
    if calls < 0 or calls > max_calls or len(rows) != calls:
        raise ValueError("invalid checkpoint iteration rows")
    return calls, rows


def solve(repo_root, source, work, max_calls=100, tolerance=1e-12,
          pause_123=None, pause_124=None, timeout_seconds=DEFAULT_TIMEOUT_SECONDS,
          low_memory=False, memory_wait_seconds=DEFAULT_MEMORY_WAIT_SECONDS,
          pause_125=None, out=None):
    core = load_core(repo_root)
    source, work = Path(source), Path(work)
    work.mkdir(parents=True, exist_ok=True)
    if not source.exists():
        raise FileNotFoundError(source)
    markers = [pause_123, pause_124, pause_125]
    check_pause(markers)
    memory_guard(FORCED_LOW_MEMORY_START if low_memory else 9 * 1024**3, "start")
    started = time.monotonic()
    source_hash = core.sha256_file(source)
    prior = json.loads((Path(repo_root) / "reports/bressloff-spatial-459.json").read_bytes())
    if source_hash != prior["output_sha256"] or prior["n"] != 459 or prior["m"] != M:
        raise ValueError("N459 source/report provenance guard failed")
    if (prior["q"], prior["mu"], prior["bias"]) != (Q, MU, BIAS):
        raise ValueError("parameter provenance mismatch")
    core.N, core.M, core.Q, core.MU, core.BIAS = N, M, Q, MU, BIAS
    plan = core.c.schedule(Q, N)
    if plan["nodes"] != CONFIG["aperture_nodes"]:
        raise ValueError("schedule(Q,495) node guard failed")
    memory_guard(MIN_AVAILABLE_MEMORY, "operator setup")
    diagonal, local = core.ac.correction_operator(N, Q, MU, BIAS, plan["nodes"])
    checkpoint = work / "checkpoint.npz"
    status_path = work / "status.json"
    rows, calls = [], 0
    warm = None
    if checkpoint.exists():
        x, residual, calls, rows = load_checkpoint(checkpoint, source_hash, CONFIG_SHA256, max_calls)
    else:
        memory_guard(MIN_AVAILABLE_MEMORY, "source allocation")
        source_field = np.load(source, allow_pickle=False)
        try:
            warm = warm_interpolate(source_field)
            x = warm.copy()
        finally:
            del source_field
    _safe_status(status_path, state="running", pid=os.getpid(), calls=calls,
                 max_calls=max_calls, updated=time.time())
    residual, slope = core.ac.rhs(x, N, CONFIG["response_grid"], Q, MU, BIAS,
                                  diagonal, local, return_slope=True)
    current = core.ac.angular_rms(residual)
    if not np.isfinite(residual).all() or not np.isfinite(slope).all():
        raise RuntimeError("non-finite fresh 3N residual or slope")
    low_memory = low_memory or (_memory_available() or 0) < LOW_MEMORY_THRESHOLD
    history_store = DiskHistory(work, fresh=True) if low_memory else None
    history_x, history_d = [], []
    delta = candidate = candidate_residual = None
    try:
        while calls < max_calls and current["max"] > tolerance:
            check_pause(markers)
            if not wait_for_memory(memory_wait_seconds, markers, started, timeout_seconds):
                memory_guard(MIN_AVAILABLE_MEMORY, "stop")
            if time.monotonic() - started > timeout_seconds:
                raise TimeoutError("95 minute solve timeout")
            delta = 0.5 * core.ac.preconditioned_delta(residual, slope, local, MU)
            if history_store is not None:
                history_store.append(x, delta)
                history_store.trim(keep=7)
                candidate, history, regularizer = scaled_type2_candidate_chunked(
                    x, delta, history_store.x_paths, history_store.d_paths, memory=6)
            else:
                history_x.append(x.copy()); history_d.append(delta.copy())
                del history_x[:-7], history_d[:-7]
                candidate, history, regularizer = core.ac.scaled_type2_candidate(
                    x, delta, history_x, history_d, memory=6)
            candidate = core.inversion_even(candidate)
            candidate_residual, slope = core.ac.rhs(candidate, N, CONFIG["response_grid"], Q, MU, BIAS, diagonal, local, return_slope=True)
            metrics = core.ac.angular_rms(candidate_residual)
            accepted = metrics["rms"] < current["rms"]
            method = "type2"
            if not accepted:
                candidate = core.inversion_even(x + 0.5 * delta)
                candidate_residual, slope = core.ac.rhs(candidate, N, CONFIG["response_grid"], Q, MU, BIAS, diagonal, local, return_slope=True)
                metrics = core.ac.angular_rms(candidate_residual)
                method, accepted = "raw_half_backstop", metrics["rms"] < current["rms"]
            inversion = core.inversion_metrics(candidate)
            if (not np.isfinite(candidate).all() or not np.isfinite(candidate_residual).all()
                    or not np.isfinite(slope).all() or not np.isfinite(metrics["rms"])
                    or inversion["max"] > 1e-12):
                raise RuntimeError("interim candidate finiteness or inversion check failed")
            calls += 1
            row = dict(iteration=calls, method=method, history=history, regularizer=regularizer,
                       accepted=bool(accepted), **metrics, inversion=inversion)
            rows.append(row)
            write_checkpoint(checkpoint, candidate if accepted else x,
                             candidate_residual if accepted else residual, calls, rows,
                             source_hash, CONFIG_SHA256)
            _safe_status(status_path, state="checkpointed", pid=os.getpid(), calls=calls,
                         max_calls=max_calls, last_max=metrics["max"], updated=time.time())
            if not accepted:
                raise RuntimeError("stationary correction stalled")
            x, residual, current = candidate, candidate_residual, metrics
            _safe_status(status_path, state="running", pid=os.getpid(), calls=calls,
                         max_calls=max_calls, last_max=current["max"], updated=time.time())
    except BaseException:
        _safe_status(status_path, state="stopped", pid=os.getpid(), calls=calls,
                     max_calls=max_calls, updated=time.time())
        if history_store is not None:
            history_store.cleanup()
        raise
    if delta is not None:
        del delta
    if candidate is not None:
        del candidate
    if candidate_residual is not None:
        del candidate_residual
    del slope, residual
    if history_store is not None:
        history_store.cleanup()
    else:
        del history_x, history_d
    check_pause(markers)
    if time.monotonic() - started > timeout_seconds:
        raise TimeoutError("95 minute solve timeout")
    memory_guard(3 * 1024**3, "stop")
    residual, slope = core.ac.rhs(x, N, CONFIG["response_grid"], Q, MU, BIAS,
                                  diagonal, local, return_slope=True)
    fresh3 = core.ac.angular_rms(residual)
    inv = core.inversion_metrics(x)
    if inv["max"] > tolerance:
        x = core.inversion_even(x)
        fresh3 = core.ac.angular_rms(core.ac.rhs(x, N, CONFIG["response_grid"], Q, MU, BIAS, diagonal, local))
        inv = core.inversion_metrics(x)
    if not (0 <= fresh3["max"] <= tolerance and 0 <= inv["max"] <= tolerance):
        raise RuntimeError("fresh 3N residual or inversion validation failed")
    del residual, slope
    check_pause(markers)
    memory_guard(3 * 1024**3, "stop")
    if warm is None:
        memory_guard(MIN_AVAILABLE_MEMORY, "final warm allocation")
        source_field = np.load(source, allow_pickle=False)
        try:
            warm = warm_interpolate(source_field)
        finally:
            del source_field
    warm_drift = core.ac.mismatch(x, warm)
    relative_l2 = core.ac.relative_l2(warm, x)
    del warm
    memory_guard(MIN_AVAILABLE_MEMORY, "5N allocation")
    fine = core.ac.angular_rms(core.independent_rhs_5n(x, diagonal, local))
    if (not np.isfinite(fine["rms"]) or not np.isfinite(fine["max"])
            or fine["max"] > tolerance):
        raise RuntimeError("independent 5N residual validation failed")
    check_pause(markers)
    output = work / "m96-495.npy"
    save_field(x, output)
    result = dict(format="bressloff-spatial-field-v1", model_family="bressloff_orientation_hypercolumn",
                source_key="bressloff-2001", implementation_status="stationary M96 spatial refinement",
                public_claim_level="conditional numerical diagnostic", rights_status="generated summary metrics only",
                calibration_claim_allowed=False, stability_claim_allowed=False,
                stationary_solve_performed=True, n=N, m=M,
                p=CONFIG["response_grid"], fine_diagnostic_p=CONFIG["fine_diagnostic_p"], q=Q, mu=MU, bias=BIAS,
                parameter_provenance="Q, MU and BIAS match the verified N459 report; aperture nodes follow schedule(Q,495).",
                warm_field_provenance="verified unshifted N459 M96 real field; interpolated with scipy.signal.resample for final diagnostics",
                schedule_source="bressloff_continuum.schedule(Q, N)", aperture_nodes=plan["nodes"], schedule=plan,
                input_sha256=source_hash,
                input_file=source.name, output_file=output.name, output_sha256=core.sha256_file(output),
                nonlinear_calls=calls, tolerance=tolerance, rows=rows, fresh_map_validation=fresh3,
                inversion_validation=inv, warm_interpolation_drift=warm_drift,
                relative_l2_to_n459=relative_l2, fine_residual_diagnostic=fine,
                config_sha256=CONFIG_SHA256,
                reproducible_cli="python tools/bressloff_spatial_495.py --repo-root . --input Figure38-122/spatial_459/m96-459.npy --work Figure38-124/spatial_495 --max-calls 100 --low-memory --memory-wait-seconds 240 --pause-123 Figure38-123/PAUSE --pause-124 Figure38-124/PAUSE --pause-125 Figure38-125/PAUSE",
                unresolved_limits="Finite-grid stationary field only; no eigenvalue, stability, calibration, or continuum claim; no mode solve performed.",
                next_discriminating_step="Use this accepted field only for a separately authorized downstream refinement.")
    result_path = work / "result.json"
    result_payload = (json.dumps(result, indent=2, allow_nan=False) + "\n").encode("utf-8")
    result_path.write_bytes(result_payload)
    if out is not None:
        write_success_report(result, out)
    _safe_status(status_path, state="complete", pid=os.getpid(), calls=calls,
                 max_calls=max_calls, fresh_max=fresh3["max"], fine_max=fine["max"],
                 output=output.name, output_sha256=result["output_sha256"], updated=time.time())
    return result


def validate_output(repo_root, source, work, out=None, pause_123=None, pause_124=None,
                    tolerance=1e-12, pause_125=None):
    """Validate an existing successful output without solving or rewriting work."""
    core = load_core(repo_root)
    source, work = Path(source), Path(work)
    output = work / "m96-495.npy"
    sidecar = work / "result.json"
    if not output.exists() or not sidecar.exists():
        raise FileNotFoundError("validate-only requires existing output and result.json")
    markers = [pause_123, pause_124, pause_125]
    check_pause(markers)
    memory_guard(MIN_AVAILABLE_MEMORY, "validate-only start")
    source_hash = core.sha256_file(source)
    prior = json.loads((Path(repo_root) / "reports/bressloff-spatial-459.json").read_bytes())
    if source_hash != prior["output_sha256"] or prior["n"] != 459 or prior["m"] != M:
        raise ValueError("N459 source/report provenance guard failed")
    saved = json.loads(sidecar.read_bytes())
    if saved.get("input_sha256") != source_hash or saved.get("n") != N or saved.get("m") != M:
        raise ValueError("output sidecar provenance mismatch")
    if (saved.get("stationary_solve_performed") is not True
            or saved.get("stability_claim_allowed") is not False
            or saved.get("calibration_claim_allowed") is not False
            or saved.get("config_sha256") != CONFIG_SHA256
            or saved.get("p") != CONFIG["response_grid"]
            or saved.get("fine_diagnostic_p") != CONFIG["fine_diagnostic_p"]
            or saved.get("q") != Q or saved.get("mu") != MU or saved.get("bias") != BIAS
            or saved.get("aperture_nodes") != CONFIG["aperture_nodes"]
            or saved.get("tolerance") != tolerance):
        raise ValueError("output sidecar status fields are not safe")
    output_hash = core.sha256_file(output)
    if saved.get("output_sha256") != output_hash:
        raise ValueError("output hash mismatch")
    core.N, core.M, core.Q, core.MU, core.BIAS = N, M, Q, MU, BIAS
    plan = core.c.schedule(Q, N)
    if plan["nodes"] != CONFIG["aperture_nodes"] or saved.get("schedule") != plan:
        raise ValueError("output sidecar schedule mismatch")
    diagonal, local = core.ac.correction_operator(N, Q, MU, BIAS, plan["nodes"])
    field = np.load(output, allow_pickle=False)
    validate_field(field)
    fresh3 = core.ac.angular_rms(core.ac.rhs(field, N, CONFIG["response_grid"], Q, MU, BIAS, diagonal, local))
    inversion = core.inversion_metrics(field)
    if fresh3["max"] > tolerance or inversion["max"] > tolerance:
        raise ValueError("fresh 3N or inversion validation failed")
    check_pause(markers)
    memory_guard(MIN_AVAILABLE_MEMORY, "validate-only 5N")
    fine = core.ac.angular_rms(core.independent_rhs_5n(field, diagonal, local))
    if (fine["max"] > tolerance or not _finite_arrays(field)
            or not _finite_arrays(np.asarray([fresh3["rms"], fresh3["max"],
                                              inversion["rms"], inversion["max"],
                                              fine["rms"], fine["max"]]))):
        raise ValueError("independent 5N validation failed")
    check_pause(markers)
    verified = dict(saved, validation_only=True, validated_output_sha256=output_hash,
                    fresh_map_validation=fresh3, inversion_validation=inversion,
                    fine_residual_diagnostic=fine, schedule=plan,
                    aperture_nodes=plan["nodes"], tolerance=tolerance)
    if out is not None:
        target = Path(out)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("x", encoding="utf-8") as stream:
            json.dump(verified, stream, indent=2, allow_nan=False)
            stream.write("\n")
    return verified


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--max-calls", type=int, default=100)
    parser.add_argument("--low-memory", action="store_true")
    parser.add_argument("--memory-wait-seconds", type=int, default=DEFAULT_MEMORY_WAIT_SECONDS)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--pause-123", type=Path)
    parser.add_argument("--pause-124", type=Path)
    parser.add_argument("--pause-125", type=Path)
    args = parser.parse_args()
    if args.validate_only:
        validate_output(args.repo_root, args.input, args.work, out=args.out,
                        pause_123=args.pause_123, pause_124=args.pause_124,
                        pause_125=args.pause_125)
    else:
        solve(args.repo_root, args.input, args.work, args.max_calls,
              pause_123=args.pause_123, pause_124=args.pause_124,
              low_memory=args.low_memory, memory_wait_seconds=args.memory_wait_seconds,
              pause_125=args.pause_125, out=args.out)
