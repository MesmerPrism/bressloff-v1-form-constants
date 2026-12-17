"""Prepared production N33/M96 Schur reduction; full solve is opt-in."""
import argparse
import ctypes
import hashlib
import json
import os
import time
from pathlib import Path

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np
from scipy.linalg import eigh
from scipy.signal import resample
from scipy.sparse.linalg import LinearOperator, cg

import bressloff_angular_correct as ac
from bressloff_angular_defect import physical_local
from bressloff_angular_rate import BIAS, MU, Q, make_diagonal
from bressloff_continuum import schedule
from bressloff_exchange import response
from bressloff_schur_action import exceptional_angular_basis, sha256
from bressloff_schur_gap import coupling_sigma_from_gram, generalized_lower_bound, ritz_upper_bound

EXPECTED_SOURCE_SHA256 = "b669eca76121b7f040fb23489553a571900d0b25243d2ed6285930f1387a9b6a"
N, M, P = 33, 96, 165
FORMAT = "bressloff-schur-33-v1"
CONFIG_VERSION = "schur33-production-v1"
RETAINED = 2 * N * N
WIDTH = N * N * M
FIRST_FOUR_PROJECTED_NORMS = np.array([
    0.14089010212496683, 0.1466747723222474,
    0.08610236870216227, 0.09129358430886975])
FIRST_FOUR_DIAGONALS = np.array([
    0.12920128645000994, 0.1346777137485906,
    0.05957978474885971, 0.06375103152957012])


def append_control_measurement(norms, diagonals, column, projected_norm, diagonal):
    if column < 4:
        norms[column] = float(projected_norm)
        diagonals[column] = float(diagonal)


def production_column_order(resume, columns):
    return list(range(resume, columns)) + list(range(min(resume, columns)))


def global_progress_count(resume, column, digests):
    """Return durable global progress, independent of solve/replay order."""
    return max(int(resume), int(column) + 1, len(digests))


def free_memory_bytes():
    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_uint32), ("memory_load", ctypes.c_uint32),
                    ("total_phys", ctypes.c_uint64), ("avail_phys", ctypes.c_uint64),
                    ("total_page", ctypes.c_uint64), ("avail_page", ctypes.c_uint64),
                    ("total_virtual", ctypes.c_uint64), ("avail_virtual", ctypes.c_uint64),
                    ("avail_extended", ctypes.c_uint64)]
    windll = getattr(ctypes, "windll", None)
    if windll is not None:
        status = Status()
        status.length = ctypes.sizeof(Status)
        if windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return int(status.avail_phys)
    proc_meminfo = Path("/proc/meminfo")
    if proc_meminfo.exists():
        for line in proc_meminfo.read_text(encoding="ascii").splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    try:
        pages = os.sysconf("SC_AVPHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        return int(pages * page_size)
    except (AttributeError, OSError, ValueError):
        raise OSError("free-memory query unavailable")


def guard_thresholds(compact_columns=False):
    if compact_columns:
        return int(1.75 * 1024**3), int(2.25 * 1024**3)
    return int(3.0 * 1024**3), int(3.75 * 1024**3)


def guard_runtime(work, minimum_bytes=3 * 1024**3, recovery_bytes=None, wait_seconds=180):
    if recovery_bytes is None:
        recovery_bytes = minimum_bytes
    deadline = time.monotonic() + wait_seconds
    while True:
        check_pause(work)
        if free_memory_bytes() >= recovery_bytes:
            return
        if time.monotonic() >= deadline:
            raise RuntimeError("free RAM stayed below the 3 GiB safety floor")
        time.sleep(5.0)


def embed_signed_kernel(values, n):
    values = np.asarray(values)
    result = np.zeros((2 * n, 2 * n) + values.shape[2:], dtype=values.dtype)
    for i, di in enumerate(range(-(n - 1), n)):
        for j, dj in enumerate(range(-(n - 1), n)):
            result[di % (2 * n), dj % (2 * n)] = values[i, j]
    return result


class FourierSlopeOperator:
    def __init__(self, slope, n):
        self.n, self.m, self.p = int(n), int(slope.shape[2]), int(slope.shape[0])
        phi = np.fft.fft2(np.asarray(slope, float), axes=(0, 1), norm="forward")
        if np.max(np.abs(phi.imag)) > 1e-13:
            raise ValueError("slope Fourier coefficients are not negligibly real")
        self.phi = phi.real
        differences = np.arange(-(self.n - 1), self.n)
        self.kernel = embed_signed_kernel(
            self.phi[np.ix_(differences % self.p, differences % self.p)], self.n)
        self.fft_kernel = np.fft.rfft2(self.kernel, axes=(0, 1))
        self.k = np.rint(np.fft.fftfreq(self.n) * self.n).astype(int)

    def S(self, x):
        value = np.asarray(x, dtype=float)
        flat = value.ndim == 2
        if flat:
            value = value.reshape(self.n, self.n, self.m)
        indices = self.k % (2 * self.n)
        padded = np.zeros((2 * self.n, 2 * self.n, self.m))
        padded[np.ix_(indices, indices, np.arange(self.m))] = value
        result = np.fft.irfft2(
            self.fft_kernel * np.fft.rfft2(padded, axes=(0, 1)),
            s=(2 * self.n, 2 * self.n), axes=(0, 1))
        result = result[np.ix_(indices, indices, np.arange(self.m))]
        return result.reshape(self.n * self.n, self.m) if flat else result

    def direct_S(self, x):
        value = np.asarray(x, dtype=float)
        flat = value.ndim == 2
        if flat:
            value = value.reshape(self.n, self.n, self.m)
        coeff = value.reshape(self.n * self.n, self.m)
        rows, cols = np.meshgrid(self.k, self.k, indexing="ij")
        out = np.empty_like(coeff)
        for angle in range(self.m):
            block = self.phi[(rows.ravel()[:, None] - rows.ravel()[None, :]) % self.p,
                             (cols.ravel()[:, None] - cols.ravel()[None, :]) % self.p, angle]
            out[:, angle] = block @ coeff[:, angle]
        result = out.reshape(self.n, self.n, self.m)
        return result.reshape(self.n * self.n, self.m) if flat else result


def high_bound(op):
    a, b, delta = op.lower, op.upper, 0.33
    c = float(np.linalg.eigvalsh(op.local - delta * (op.basis @ op.basis.T))[-1])
    leak = min(1.0, (b - a) / (2 * a))
    upper = float(np.max(op.diagonal))
    margin = 1 / b - MU * (c + delta * leak * leak + upper)
    if margin <= 0:
        raise ArithmeticError("complementary lower bound inconclusive")
    d_norm = float(np.linalg.norm(op.local, ord=2) + abs(op.diagonal).max())
    return {"slope_range": [a, b], "low_leakage": leak, "local_bound": c,
            "delta": delta, "lateral_upper": upper, "coercivity": a * a * margin,
            "norm_bound": b + MU * b * b * d_norm}


def stationary_rows(field):
    diagonal, local = ac.correction_operator(N, Q, MU, BIAS,
                                             int(schedule(Q, N)["nodes"]))
    order = int(schedule(Q, N)["nodes"])
    rows = {}
    for factor in (5, 7):
        value = ac.rhs(field, N, factor * N, Q, MU, BIAS, diagonal, local)
        rows[str(factor)] = {"max": float(np.max(abs(value))),
                             "rms": float(np.sqrt(np.mean(value * value))),
                             "response_grid": factor * N, "spatial_band": N,
                             "aperture_nodes": order, "finite": bool(np.isfinite(value).all())}
    return rows


def check_relative_residual(residual, rhs_norm):
    residual = float(residual)
    rhs_norm = float(rhs_norm)
    relative = residual / max(rhs_norm, 1e-300)
    if not (np.isfinite(residual) and np.isfinite(relative) and 0.0 <= relative < 1e-11):
        raise ArithmeticError(f"nonfinite or excessive high residual: {relative}")
    return relative


class N33FourierOperator:
    def __init__(self, field, shift=(0.0, 0.0), allow_synthetic=False):
        field = np.asarray(field, dtype=float)
        if allow_synthetic:
            if field.ndim != 3 or field.shape[0] != field.shape[1] or field.shape[2] < 2:
                raise ValueError("synthetic field must be square with at least two angles")
            n, m = field.shape[0], field.shape[2]
            self.field, self.n, self.m, self.size = field, n, m, n * n
            self.shift = tuple(float(x) for x in shift)
            self.order = int(schedule(Q, n)["nodes"])
            self.diagonal = make_diagonal(n, m, Q, self.shift, self.order).reshape(self.size, m)
            self.local = physical_local(m)
            self.basis = exceptional_angular_basis(m)
            slope = np.ones((3 * n, 3 * n, m), dtype=float)
        else:
            if field.shape != (N, N, M) or not np.isfinite(field).all() or not np.any(field):
                raise ValueError("expected finite nonzero N33/M96 field")
            n, m = N, M
            self.field, self.n, self.m, self.size = field, n, m, n * n
            self.shift = tuple(float(x) for x in shift)
            self.order = int(schedule(Q, n)["nodes"])
            self.diagonal = make_diagonal(n, m, Q, self.shift, self.order).reshape(self.size, m)
            self.local = physical_local(m)
            self.basis = exceptional_angular_basis(m)
            lifted = resample(resample(field, P, axis=0), P, axis=1)
            from bressloff_exchange import response
            slope = response(lifted, BIAS)[1]
        self.lower, self.upper = float(np.min(slope)), float(np.max(slope))
        if self.lower <= 0.0:
            raise ValueError("non-positive response slope")
        self.slope = FourierSlopeOperator(slope, self.n)

    def S(self, x):
        return self.slope.S(x)

    def direct_S(self, x):
        value = np.asarray(x, dtype=float)
        flat = value.ndim == 2
        if flat:
            value = value.reshape(self.n, self.n, self.m)
        coeff = value.reshape(self.size, self.m)
        k = self.slope.k
        rows, cols = np.meshgrid(k, k, indexing="ij")
        out = np.empty_like(coeff)
        for angle in range(self.m):
            block = self.slope.phi[(rows.ravel()[:, None] - rows.ravel()[None, :]) % self.slope.p,
                                   (cols.ravel()[:, None] - cols.ravel()[None, :]) % self.slope.p, angle]
            out[:, angle] = block @ coeff[:, angle]
        result = out.reshape(self.n, self.n, self.m)
        return result.reshape(self.size, self.m) if flat else result

    def H(self, x):
        sx = self.S(x)
        return self.S(x - MU * (sx * self.diagonal + sx @ self.local))

    def direct_H(self, x):
        sx = self.direct_S(x)
        return self.direct_S(x - MU * (sx * self.diagonal + sx @ self.local))

    def high(self, x):
        return x - (x @ self.basis) @ self.basis.T


def _column_digest(array):
    return hashlib.sha256(np.asarray(array, dtype=np.float64).tobytes()).hexdigest()


def create_memmap(path, shape):
    path.parent.mkdir(parents=True, exist_ok=True)
    return np.memmap(path, mode="w+", dtype=np.float64, shape=shape, order="F")


def _metadata(path):
    return path.with_suffix(path.suffix + ".json")


def create_stream_file(path, shape):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        stream.seek(int(np.prod(shape)) * 8 - 1)
        stream.write(b"\0")


def read_column(path, column, width):
    with path.open("rb") as stream:
        stream.seek(int(column) * int(width) * 8)
        value = np.fromfile(stream, dtype=np.float64, count=int(width))
    if value.size != width:
        raise ValueError("short reconstruction column")
    return value


def write_column(path, column, value):
    value = np.asarray(value, dtype=np.float64).reshape(-1)
    with path.open("r+b") as stream:
        stream.seek(int(column) * value.size * 8)
        value.tofile(stream)
        stream.flush()


def create_stream_checkpoint(path, field_path, shape, config):
    if not path.exists():
        create_stream_file(path, shape)
        return 0, []
    expected = int(np.prod(shape)) * 8
    if path.stat().st_size != expected or not _metadata(path).exists():
        raise ValueError("checkpoint shape or metadata mismatch")
    data = json.loads(_metadata(path).read_text(encoding="utf-8"))
    if data.get("format") != FORMAT or data.get("field_sha256") != sha256(field_path):
        raise ValueError("checkpoint provenance mismatch")
    if data.get("shape") != list(shape) or data.get("config") != config:
        raise ValueError("checkpoint configuration mismatch")
    columns = int(data.get("columns", 0)); history = data.get("history", [])
    digests = data.get("chunk_digests", [])
    if history != list(range(columns)) or len(digests) != columns:
        raise ValueError("checkpoint history is not a contiguous prefix")
    for column in range(columns):
        value = read_column(path, column, shape[0])
        if not np.isfinite(value).all() or _column_digest(value) != digests[column]:
            raise ValueError("checkpoint column validation failed")
    return columns, digests


class StreamingReconstruction:
    def __init__(self, path, shape, block_columns=64):
        self.path, self.shape, self.block_columns = Path(path), tuple(shape), int(block_columns)

    def __matmul__(self, vectors):
        vectors = np.asarray(vectors, dtype=float)
        was_vector = vectors.ndim == 1
        if was_vector:
            vectors = vectors[:, None]
        if vectors.ndim != 2 or vectors.shape[0] != self.shape[1]:
            raise ValueError("streaming reconstruction vector shape mismatch")
        result = np.zeros((self.shape[0], vectors.shape[1]), dtype=float)
        for start in range(0, self.shape[1], self.block_columns):
            stop = min(start + self.block_columns, self.shape[1])
            block = np.column_stack([read_column(self.path, col, self.shape[0])
                                     for col in range(start, stop)])
            result += block @ vectors[start:stop]
        return result[:, 0] if was_vector else result


def stream_gram(path, shape, block_columns=64, guard=None):
    gram = np.zeros((shape[1], shape[1]), dtype=float)
    for start in range(0, shape[1], block_columns):
        if guard is not None:
            guard()
        stop = min(start + block_columns, shape[1])
        left = np.column_stack([read_column(path, col, shape[0])
                                for col in range(start, stop)])
        for other in range(start, shape[1], block_columns):
            if guard is not None:
                guard()
            end = min(other + block_columns, shape[1])
            right = np.column_stack([read_column(path, col, shape[0])
                                     for col in range(other, end)])
            cross = left.T @ right
            gram[start:stop, other:end] = cross
            gram[other:end, start:stop] = cross.T
    return (gram + gram.T) / 2.0


def save_stream_progress(path, field_path, columns, config, digests):
    data = {"format": FORMAT, "config": config, "field_sha256": sha256(field_path),
            "shape": list(config["shape"]), "columns": int(columns),
            "history": list(range(columns)), "chunk_digests": list(digests[:columns])}
    temporary = _metadata(path).with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    atomic_replace(temporary, _metadata(path))


def atomic_replace(source, destination, retries=4, delay=0.05):
    last = None
    for attempt in range(retries + 1):
        try:
            os.replace(source, destination)
            return
        except PermissionError as error:
            last = error
            if attempt == retries:
                raise
            time.sleep(delay)
    raise last


def save_progress(path, field_path, columns, config, digests=None):
    mm = np.memmap(path, mode="r", dtype=np.float64, shape=tuple(config["shape"]), order="F")
    if digests is None:
        digests = [_column_digest(mm[:, i]) for i in range(columns)]
    data = {"format": FORMAT, "config": config, "field_sha256": sha256(field_path),
            "shape": list(config["shape"]), "columns": int(columns),
            "history": list(range(columns)), "chunk_digests": list(digests[:columns])}
    temporary = _metadata(path).with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    atomic_replace(temporary, _metadata(path))


def open_memmap(path, field_path, shape, config):
    expected = int(np.prod(shape)) * 8
    if not path.exists():
        return create_memmap(path, shape), 0, []
    if path.stat().st_size != expected or not _metadata(path).exists():
        raise ValueError("checkpoint shape or metadata mismatch")
    data = json.loads(_metadata(path).read_text(encoding="utf-8"))
    if data.get("format") != FORMAT or data.get("field_sha256") != sha256(field_path):
        raise ValueError("checkpoint provenance mismatch")
    if data.get("shape") != list(shape) or data.get("config") != config:
        raise ValueError("checkpoint configuration mismatch")
    columns = int(data.get("columns", 0)); history = data.get("history", [])
    digests = data.get("chunk_digests", [])
    if history != list(range(columns)) or len(digests) != columns:
        raise ValueError("checkpoint history is not a contiguous prefix")
    mm = np.memmap(path, mode="r+", dtype=np.float64, shape=shape, order="F")
    for column in range(columns):
        if not np.isfinite(mm[:, column]).all():
            raise ValueError("checkpoint column is non-finite")
        if _column_digest(mm[:, column]) != digests[column]:
            raise ValueError("checkpoint column digest mismatch")
    return mm, columns, digests


def pause_paths(work):
    return (work.parent / "PAUSE", work.parent.parent / "Figure38-123" / "PAUSE")


def check_pause(work):
    for marker in pause_paths(work):
        if marker.exists():
            raise RuntimeError(f"PAUSE marker appeared: {marker}")


def final_diagnostics(schur, metric, reconstruction, absolute, bound, coupling_sigma,
                      slope_upper, ritz=None, gram=None):
    schur = (np.asarray(schur) + np.asarray(schur).T) / 2.0
    metric = (np.asarray(metric) + np.asarray(metric).T) / 2.0
    values, vectors = np.linalg.eigh(schur)
    generalized = eigh(schur, metric, check_finite=True, driver="gvd")[0]
    ordinary_third, generalized_third = float(values[2]), float(generalized[2])
    diagonalization = float(np.linalg.norm(schur @ vectors - vectors * values))
    if gram is None:
        gram = np.asarray(reconstruction.T @ reconstruction)
    action_error = float(np.linalg.norm(absolute) * bound["norm_bound"] / bound["coercivity"])
    uncertainty = action_error + diagonalization
    sigma_uncertainty = float(np.sqrt(schur.shape[0]) * max(absolute) / bound["coercivity"])
    sigma_upper = float(coupling_sigma + sigma_uncertainty)
    lower = generalized_lower_bound(ordinary_third, uncertainty, bound["coercivity"], slope_upper,
                                   (1.0 + sigma_upper) ** 2)
    return {
        "schur_eigenvalues": values.tolist(),
        "generalized_H_vs_S_eigenvalues": generalized.tolist(),
        "ordinary_third_schur_eigenvalue_after_two": ordinary_third,
        "third_generalized_eigenvalue_after_two": generalized_third,
        "ordinary_schur_excluded_modes": 2,
        "gram_trace": float(np.trace(gram)),
        "coupling_sigma_max_CinvB": float(coupling_sigma),
        "coupling_sigma_residual_uncertainty": sigma_uncertainty,
        "coupling_sigma_upper": sigma_upper,
        "three_mode_ritz_values": values[:3].tolist() if ritz is None else ritz[1],
        "three_mode_ritz_upper_bound_full_minus_J": None if ritz is None else ritz[0],
        "three_mode_ritz_metric_min": None if ritz is None else ritz[2],
        "three_mode_ritz_rank": None if ritz is None else ritz[3],
        "ritz_lift": {"available": ritz is not None},
        "error_budget": {"action_error": action_error,
                          "diagonalization_residual": diagonalization,
                          "combined": uncertainty,
                          "metric_min": float(np.min(np.linalg.eigvalsh(metric))),
                          "metric_max": float(np.max(np.linalg.eigvalsh(metric)))},
        "generalized_decay_bounds": {"lower": lower, "upper": None if ritz is None else float(ritz[0]),
                                     "uncertainty": uncertainty},
        "conditional_full_minus_J_lower_bound_after_two": lower,
    }


def cg_timing(op, columns=4, rtol=5e-12, require_convergence=True):
    width = op.size * op.m
    linear = LinearOperator(
        (width, width),
        matvec=lambda value: op.high(op.H(op.high(value.reshape(op.size, op.m)))).ravel(),
        dtype=float)
    residuals = []
    started = time.perf_counter()
    for column in range(columns):
        lifted = np.zeros((op.size, op.m))
        lifted[column // 2] = op.basis[:, column % 2]
        rhs_high = op.high(op.H(lifted))
        solution, info = cg(linear, rhs_high.ravel(), rtol=rtol, atol=0.0, maxiter=200)
        if info != 0 and require_convergence:
            raise ArithmeticError(f"preflight CG failed at {column}: {info}")
        z = op.high(solution.reshape(op.size, op.m))
        residual = float(np.linalg.norm(op.high(op.H(z)) - rhs_high))
        if require_convergence:
            residuals.append(check_relative_residual(residual, np.linalg.norm(rhs_high)))
        else:
            residuals.append(residual / max(float(np.linalg.norm(rhs_high)), 1e-300))
    elapsed = time.perf_counter() - started
    return {"columns": columns, "wall_seconds": elapsed,
            "seconds_per_column": elapsed / max(columns, 1),
            "relative_residuals": residuals, "rtol": rtol, "converged": info == 0}


def run_production(source, work, columns=RETAINED, rtol=5e-12, compact_columns=False):
    """Full production path; caller must explicitly request all 2,178 columns."""
    check_pause(work); work.mkdir(parents=True, exist_ok=True)
    column_floor, column_recovery = guard_thresholds(compact_columns)
    guard_runtime(work, minimum_bytes=column_floor, recovery_bytes=column_recovery)
    source_hash = sha256(source)
    if source_hash != EXPECTED_SOURCE_SHA256:
        raise ValueError(f"source hash mismatch: {source_hash}")
    field = np.load(source, allow_pickle=False)
    stationary = stationary_rows(field)
    if (not all(row["finite"] for row in stationary.values()) or
            max(row["max"] for row in stationary.values()) > 1e-12):
        raise ValueError("stationary 5N/7N validation failed")
    op = N33FourierOperator(field, shift=(0.0, 0.0))
    if op.order != int(schedule(Q, N)["nodes"]):
        raise ValueError("quadrature order validation failed")
    if columns < 1 or columns > RETAINED:
        raise ValueError("columns must be in 1..2178")
    config = {"version": CONFIG_VERSION, "shape": [WIDTH, RETAINED], "n": N, "m": M,
              "shift": [0.0, 0.0], "rtol": rtol, "order": op.order}
    reconstruction_path = work / "N33-high-reconstruction.dat"
    resume, digests = create_stream_checkpoint(reconstruction_path, source,
                                               (WIDTH, RETAINED), config)
    bound = high_bound(op)
    linear = LinearOperator((WIDTH, WIDTH), matvec=lambda v: op.high(op.H(op.high(v.reshape(op.size, M)))).ravel(), dtype=float)
    schur = np.empty((RETAINED, RETAINED)); absolute = []; relative = []
    measured_norms, measured_diagonals = [None] * 4, [None] * 4
    for column in production_column_order(resume, columns):
        guard_runtime(work, minimum_bytes=column_floor, recovery_bytes=column_recovery)
        phase = "solve" if column >= resume else "replay"
        (work / "pid.txt").write_text(str(os.getpid()) + "\n", encoding="utf-8")
        lifted = np.zeros((op.size, M)); lifted[column // 2] = op.basis[:, column % 2]
        rhs_high = op.high(op.H(lifted))
        if column < resume:
            z = read_column(reconstruction_path, column, WIDTH).reshape(op.size, M)
        else:
            solution, info = cg(linear, rhs_high.ravel(), rtol=rtol, atol=0.0, maxiter=200)
            if info != 0 or not np.isfinite(solution).all():
                raise ArithmeticError(f"high reconstruction CG failed or was nonfinite at {column}: {info}")
            z = op.high(solution.reshape(op.size, M)); write_column(reconstruction_path, column, z.ravel())
        residual = float(np.linalg.norm(op.high(op.H(z)) - rhs_high))
        rel = check_relative_residual(residual, np.linalg.norm(rhs_high))
        absolute.append(residual); relative.append(rel)
        projected = op.H(lifted - z) @ op.basis
        schur[:, column] = projected.ravel()
        projected_norm = float(np.linalg.norm(projected))
        diagonal = float(schur[column, column])
        if column < 4:
            if abs(projected_norm - FIRST_FOUR_PROJECTED_NORMS[column]) > 1e-10:
                raise ArithmeticError(f"first-four projected control mismatch at {column}")
            if abs(diagonal - FIRST_FOUR_DIAGONALS[column]) > 1e-10:
                raise ArithmeticError(f"first-four diagonal control mismatch at {column}")
        append_control_measurement(measured_norms, measured_diagonals, column,
                                   projected_norm, diagonal)
        if column >= len(digests): digests.append(_column_digest(read_column(reconstruction_path, column, WIDTH)))
        if column >= resume:
            save_stream_progress(reconstruction_path, source, column + 1, config, digests)
        global_count = global_progress_count(resume, column, digests)
        (work / "status.txt").write_text(
            f"running; pid={os.getpid()}; completed={global_count}/{RETAINED}; "
            f"phase={phase}; index={column}; results=production\n", encoding="utf-8")
    if columns != RETAINED:
        return {"columns": columns, "max_relative_residual": max(relative), "status": "partial preflight"}
    analysis_floor = int(3.75 * 1024**3)
    guard_runtime(work, minimum_bytes=analysis_floor, recovery_bytes=analysis_floor)
    gram = stream_gram(reconstruction_path, (WIDTH, RETAINED), block_columns=64,
                       guard=lambda: guard_runtime(work, minimum_bytes=analysis_floor,
                                                   recovery_bytes=analysis_floor))
    metric = np.empty_like(schur)
    for column in range(RETAINED):
        if column % 16 == 0:
            guard_runtime(work, minimum_bytes=analysis_floor, recovery_bytes=analysis_floor)
        lifted = np.zeros((op.size, M)); lifted[column // 2] = op.basis[:, column % 2]
        metric[:, column] = (op.S(lifted) @ op.basis).ravel()
    guard_runtime(work, minimum_bytes=analysis_floor, recovery_bytes=analysis_floor)
    values, vectors = np.linalg.eigh((schur + schur.T) / 2.0)
    reconstruction = StreamingReconstruction(reconstruction_path, (WIDTH, RETAINED), block_columns=64)
    ritz = ritz_upper_bound(op, reconstruction, vectors[:, :3])
    result = final_diagnostics(schur, metric, reconstruction, absolute, bound,
                               coupling_sigma_from_gram(gram), op.upper, ritz, gram=gram)
    result.update({"label": "N33", "n": N, "m": M, "response_grid": P,
                   "aperture_nodes": op.order, "slope_range": [op.lower, op.upper],
                   "max_relative_residual": max(relative), "max_absolute_residual": max(absolute),
                   "high_coercivity_bound": bound, "stationary_5n_7n": stationary,
                   "high_reconstruction": {
                       "max_relative_residual": max(relative),
                       "max_absolute_residual": max(absolute),
                       "coupling_sigma_max_CinvB": result["coupling_sigma_max_CinvB"],
                       "coupling_sigma_residual_uncertainty": result["coupling_sigma_residual_uncertainty"],
                       "coupling_sigma_upper": result["coupling_sigma_upper"],
                       "coupling_factor_(1+sigma)^2": (1.0 + result["coupling_sigma_upper"]) ** 2,
                       "gram_trace": result["gram_trace"],
                       "reconstruction_path": "N33-high-reconstruction.dat"},
                   "first_four_projected_schur_norms": [float(x) for x in measured_norms],
                   "first_four_schur_diagonals": [float(x) for x in measured_diagonals]})
    guard_runtime(work, minimum_bytes=analysis_floor, recovery_bytes=analysis_floor)
    (work / "status.txt").write_text(f"finished; pid={os.getpid()}; columns={RETAINED}/{RETAINED}; results=production\n", encoding="utf-8")
    return result


def build_report(source, row):
    field = np.load(source, allow_pickle=False)
    return {"format": FORMAT,
            "model_family": "bressloff_orientation_hypercolumn",
            "source_key": "bressloff-2001",
            "implementation_status": "complete finite N33 zero-shift physical Schur reduction",
            "public_claim_level": "finite conditional numerical diagnostic",
            "rights_status": "generated summary metrics only",
            "calibration_claim_allowed": False,
            "stability_claim_allowed": False,
            "q": Q, "mu": MU, "bias": BIAS,
            "source": {"path": "Figure38-121/gap_scan/corrected-n33-5n.npy",
                       "shape": list(field.shape), "sha256": sha256(source)},
            "row": row,
            "limits": ["N33/M96 and zero shift only; no global or continuum stability claim.",
                       "The conditional lower bound uses the finite sampled Schur/coercivity logic.",
                       "The three-vector Ritz value is an upper bound for the finite full generalized pair."],
            "reproducible_cli": "python tools/bressloff_schur_33.py --source Figure38-121/gap_scan/corrected-n33-5n.npy --work Figure38-124/schur_33 --columns 2178 --compact-columns --out reports/bressloff-schur-33.json"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--columns", type=int, default=RETAINED)
    parser.add_argument("--compact-columns", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.columns == RETAINED:
        if args.out is None:
            raise SystemExit("production CLI requires --out")
        row = run_production(args.source, args.work, args.columns,
                             compact_columns=args.compact_columns)
        guard_runtime(args.work, minimum_bytes=int(3.75 * 1024**3),
                      recovery_bytes=int(3.75 * 1024**3))
        report = build_report(args.source, row)
        guard_runtime(args.work, minimum_bytes=int(3.75 * 1024**3),
                      recovery_bytes=int(3.75 * 1024**3))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    else:
        raise SystemExit("preflight only: production CLI requires --columns 2178")
