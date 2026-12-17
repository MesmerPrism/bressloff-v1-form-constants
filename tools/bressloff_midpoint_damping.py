"""Bounded full-real-space damping check for three Figure 38 fields."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import sys
import time
from ctypes import wintypes
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh

GAIN = 0.01032
N = 45
M = 72
P = 135
MIDPOINT_SHA256 = "013ccb60008f768dbb519749cfd1f6fd279e258b45177514ff0f3a51bebb66c3"
FIELD_HASHES = {
    "positive": "a98fb159a22591288b98139cf540cd4364cc6975355ea4273308c42bb25517c7",
    "switched": "1678ded4b88a53b60676e31d940c7535ef3857f99057fa0b0eb9e74989baf66e",
    "midpoint": MIDPOINT_SHA256,
}
CASE_ORDER = ("positive", "switched", "midpoint")
CACHED_PREFIX_LF_SHA256 = "ddf1e3ea61ee2da0220fc411c5e3fd0b3321c3225ea3eb78faf455fdf6009e6b"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def memory_snapshot() -> tuple[int, int]:
    """Return (available bytes, peak process working set); fail closed."""
    class MemoryStatus(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("memory_load", ctypes.c_ulong),
                    ("total", ctypes.c_ulonglong), ("available", ctypes.c_ulonglong),
                    ("page_total", ctypes.c_ulonglong), ("page_available", ctypes.c_ulonglong),
                    ("virtual_total", ctypes.c_ulonglong), ("virtual_available", ctypes.c_ulonglong),
                    ("extended", ctypes.c_ulonglong)]

    if os.name == "nt":
        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("page_fault", wintypes.DWORD),
                        ("peak_working_set", ctypes.c_size_t), ("working_set", ctypes.c_size_t),
                        ("quota_peak_paged", ctypes.c_size_t), ("quota_paged", ctypes.c_size_t),
                        ("quota_peak_nonpaged", ctypes.c_size_t), ("quota_nonpaged", ctypes.c_size_t),
                        ("pagefile", ctypes.c_size_t), ("peak_pagefile", ctypes.c_size_t),
                        ("private_usage", ctypes.c_size_t)]
        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        if not kernel.GlobalMemoryStatusEx(ctypes.byref(status)) or not psapi.GetProcessMemoryInfo(
                kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            raise RuntimeError("Windows memory API unavailable")
        return int(status.available), int(counters.peak_working_set)
    if sys.platform.startswith("linux"):
        available = None
        peak = None
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                available = int(line.split()[1]) * 1024
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                peak = int(line.split()[1]) * 1024
        if available is None or peak is None:
            raise RuntimeError("Linux memory API unavailable")
        return available, peak
    raise RuntimeError("unsupported platform: no fail-safe memory API")


def memory_guard(minimum: int, maximum_working_set: int | None = None,
                 markers: tuple[Path, ...] = ()) -> None:
    pause_guard(markers)
    free, peak = memory_snapshot()
    if free < minimum:
        raise MemoryError(f"available memory below guard: {free / 2**30:.2f} GiB")
    if maximum_working_set is not None and peak > maximum_working_set:
        raise MemoryError(f"peak working set above guard: {peak / 2**20:.1f} MiB")


class PauseRequested(RuntimeError):
    pass


def pause_guard(markers: tuple[Path, ...]) -> None:
    present = [str(path) for path in markers if path.exists()]
    if present:
        raise PauseRequested("pause marker present: " + ", ".join(present))


class DampingOperator:
    """H=S-mu*S*K*S, using exactly the generated Padded operations."""

    def __init__(self, padded, slope, markers: tuple[Path, ...], minimum_memory: int = 3 * 1024**3,
                 maximum_working_set: int | None = None):
        self.padded = padded
        self.slope = slope
        self.markers = markers
        self.minimum_memory = minimum_memory
        self.maximum_working_set = maximum_working_set
        self.shape = (padded.h.n, padded.h.n, padded.h.m)
        self.size = int(np.prod(self.shape))

    def S(self, value: np.ndarray) -> np.ndarray:
        return self.padded.project(self.slope * self.padded.lift(value))

    def K(self, value: np.ndarray) -> np.ndarray:
        return self.padded.native(value)

    def J(self, value: np.ndarray) -> np.ndarray:
        return self.padded.derivative(value, self.slope)

    def H(self, value: np.ndarray) -> np.ndarray:
        response_slope = self.S(value)
        return response_slope - self.padded.mu * self.S(self.K(response_slope))

    def linear(self, started: float, limit: float) -> LinearOperator:
        def action(vector):
            pause_guard(self.markers)
            memory_guard(self.minimum_memory, self.maximum_working_set, self.markers)
            if time.monotonic() - started > limit:
                raise TimeoutError("ARPACK time limit reached")
            result = self.H(vector.reshape(self.shape)).ravel()
            memory_guard(self.minimum_memory, self.maximum_working_set, self.markers)
            return result

        return LinearOperator((self.size, self.size), dtype=np.float64, matvec=action)


def verify_stationary(padded, field) -> float:
    residual = float(np.max(np.abs(padded.rhs(field))))
    if not np.isfinite(residual) or residual >= 1e-12:
        raise ArithmeticError(f"stationary residual guard failed: {residual:.3e}")
    return residual


def case_path(case: str, branch_dir: Path, midpoint: Path) -> Path:
    if case == "midpoint":
        return midpoint
    return branch_dir / f"{case}-gain_0_01032-n45-m72.npy"


def load_case(case: str, path: Path) -> tuple[np.ndarray, str]:
    actual = sha256(path)
    if actual != FIELD_HASHES[case]:
        raise ValueError(f"{case} SHA-256 mismatch before load")
    field = np.load(path, allow_pickle=False)
    if field.shape != (N, N, M) or field.dtype != np.float64 or not np.isfinite(field).all():
        raise ValueError(f"{case} has invalid shape/dtype/finite values")
    return field, actual


def normalized_lf_sha256(path: Path) -> str:
    data = path.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return hashlib.sha256(data).hexdigest()


def validate_resume_prefix(report, report_path: Path, bounded: bool) -> None:
    rows = report.get("cases")
    if not isinstance(rows, list) or [row.get("case") for row in rows] != ["positive", "switched"]:
        raise ValueError("bounded resume requires the exact two-case prefix")
    if bounded and normalized_lf_sha256(report_path) != CACHED_PREFIX_LF_SHA256:
        raise ValueError("bounded resume prefix digest mismatch")
    for row in rows:
        case = row.get("case")
        if row.get("input", {}).get("sha256") != FIELD_HASHES.get(case):
            raise ValueError("resume prefix contains an invalid input hash")
        if len(row.get("eigenpairs", [])) != 5 or not np.isfinite(
                np.asarray([pair.get("value", np.nan) for pair in row["eigenpairs"]])).all():
            raise ValueError("resume prefix contains malformed eigenpair data")


def complete_report(report):
    report.pop("failure", None)
    report["status"] = "completed"
    report["reproducible_cli"] = (
        "python tools/bressloff_midpoint_damping.py --branch-tools tools "
        "--branch-dir Figure38-119/branch_angular "
        "--midpoint Figure38-125/midpoint_extension/unaligned-24.npy "
        "--report reports/bressloff-midpoint-damping.json "
        "--pause Figure38-123/PAUSE --pause Figure38-124/PAUSE "
        "--pause Figure38-125/PAUSE --k 5 --ncv 36 --max-seconds 280 --seed 125"
    )
    return report


def analyze_case(case, field, digest, source_name, branch_tools, markers, k, ncv, max_seconds,
                 seed, minimum_memory=3 * 1024**3, maximum_working_set=None):
    sys.path.insert(0, str(branch_tools.resolve()))
    from bressloff_branch_angular import angular_hexagon
    from bressloff_oversample import Padded, b

    h = angular_hexagon(N, M)
    padded = Padded(h, P, GAIN)
    residual = verify_stationary(padded, field)
    _, slope = b.response(padded.lift(field), h.bias)
    slope_min = float(np.min(slope))
    if not np.isfinite(slope_min) or slope_min <= 0:
        raise ArithmeticError(f"{case} non-positive slope: {slope_min}")
    operator = DampingOperator(padded, slope, markers, minimum_memory, maximum_working_set)
    memory_guard(minimum_memory, maximum_working_set, markers)
    check_rng = np.random.default_rng(seed + 10000)
    check_x = check_rng.standard_normal((N, N, M))
    check_y = check_rng.standard_normal((N, N, M))
    independent_scale = max(np.linalg.norm(operator.H(check_x)), 1.0)
    independent_identity = np.linalg.norm(
        operator.H(check_x) + operator.S(operator.J(check_x))) / independent_scale
    if not np.isfinite(independent_identity) or independent_identity > 1e-12:
        raise ArithmeticError(f"{case} independent H+SJ guard failed: {independent_identity:.3e}")
    bilinear_scale = max(np.linalg.norm(operator.H(check_x)) * np.linalg.norm(check_y), 1.0)
    bilinear_adjoint = abs(np.vdot(operator.H(check_x), check_y)
                           - np.vdot(check_x, operator.H(check_y))) / bilinear_scale
    if not np.isfinite(bilinear_adjoint) or bilinear_adjoint > 1e-10:
        raise ArithmeticError(f"{case} bilinear adjoint guard failed: {bilinear_adjoint:.3e}")
    tangent = [padded.derivative(field, slope) * 0.0 for _ in range(2)]
    # Padded.derivative is Jv; translation tangents are the generated Padded
    # derivative of the field with respect to the two periodic spatial axes.
    from scipy.fft import fftn, ifftn
    for axis in (0, 1):
        freq = np.rint(np.fft.fftfreq(N) * N)
        shape = [1, 1, 1]
        shape[axis] = N
        spectrum = fftn(field, axes=(0, 1), norm="forward")
        tangent[axis] = ifftn(1j * freq.reshape(shape) * spectrum,
                               axes=(0, 1), norm="forward").real
    tangent_matrix = np.stack([value.ravel() for value in tangent], axis=1)
    tangent_q, _ = np.linalg.qr(tangent_matrix)
    tangent_residuals = [float(np.linalg.norm(operator.H(value)) / np.linalg.norm(value))
                         for value in tangent]
    started = time.monotonic()
    linear = operator.linear(started, max_seconds)
    rng = np.random.default_rng(seed)
    v0 = rng.standard_normal(operator.size)
    v0 /= np.linalg.norm(v0)
    if ncv < max(24, k + 2):
        raise ValueError("ncv must be at least 24 and greater than k")
    values, vectors = eigsh(linear, k=k, which="SA", ncv=ncv, tol=1e-10,
                            maxiter=150, v0=v0)
    order = np.argsort(values)
    pairs = []
    for index in order:
        vector = vectors[:, index]
        residual_eigen = float(np.linalg.norm(linear @ vector - values[index] * vector))
        independent_residual = float(np.linalg.norm(
            operator.H(vector.reshape(operator.shape))
            + operator.S(operator.J(vector.reshape(operator.shape)))))
        independent_residual /= max(np.linalg.norm(vector), 1.0)
        if (not np.isfinite(residual_eigen) or residual_eigen > 1e-10
                or not np.isfinite(independent_residual) or independent_residual > 1e-10):
            raise ArithmeticError(f"{case} excessive eigenpair residual: {residual_eigen:.3e}")
        pairs.append({"value": float(values[index]), "residual": residual_eigen,
                      "independent_h_plus_sj_residual": independent_residual,
                      "translation_overlap": [float(x) for x in tangent_q.T @ vector],
                      "near_zero": bool(abs(values[index]) <= 1e-8)})
    memory_guard(minimum_memory, maximum_working_set, markers)
    return {
        "case": case,
        "input": {"file": source_name, "sha256": digest, "shape": [N, N, M]},
        "stationary_residual": residual,
        "slope_min": slope_min,
        "bilinear_adjoint_relative": float(bilinear_adjoint),
        "independent_h_plus_sj_relative": float(independent_identity),
        "translation_tangent_residuals": tangent_residuals,
        "near_zero_modes": [pair for pair in pairs if pair["near_zero"]],
        "eigenpairs": pairs,
        "most_negative_witness": min(pairs, key=lambda row: row["value"]),
        "translation_basis_rank": int(np.linalg.matrix_rank(tangent_matrix)),
    }


def run(args):
    markers = tuple(Path(value) for value in args.pause)
    pause_guard(markers)
    if (args.k, args.ncv, args.max_seconds, args.seed) != (5, 36, 280.0, 125):
        raise ValueError("use the published release settings for the three-case comparison")
    cases = [args.case] if args.case else list(CASE_ORDER)
    if args.resume and args.case:
        raise ValueError("--resume cannot be combined with --case")
    if args.bounded_resume and args.resume != "switched":
        raise ValueError("--bounded-resume is valid only with --resume switched")
    report_path = Path(args.report)
    existing = None
    if report_path.exists():
        existing = json.loads(report_path.read_text(encoding="utf-8"))
    if args.case and existing and existing.get("cases"):
        raise ValueError("--case refuses to overwrite a cumulative report; use --resume")
    expected_parameters = {"gain": GAIN, "n": N, "m": M, "response_grid": P,
                           "bias": 0.01, "critical_q": 1.0036017573926368,
                           "mu": 0.9142413279010134, "kernel": "finite angular_hexagon",
                           "bloch_shift": [0.0, 0.0], "k": args.k, "ncv": args.ncv,
                           "tol": 1e-10, "maxiter": 150, "case_seconds": args.max_seconds,
                           "startup_memory_guard_gib": 4.6,
                           "case_memory_guard_gib": 4.5,
                           "matvec_memory_guard_gib": 3.0}
    if args.resume:
        if existing is None:
            raise ValueError("--resume requires an existing cumulative report")
        rows = existing.get("cases")
        if args.bounded_resume:
            validate_resume_prefix(existing, report_path, True)
        elif not isinstance(rows, list) or [row.get("case") for row in rows] != list(CASE_ORDER[:CASE_ORDER.index(args.resume) + 1]):
            raise ValueError("resume report is not an exact contiguous saved prefix")
        if existing.get("parameters") != expected_parameters:
            raise ValueError("resume settings differ from the saved report")
        for row in rows:
            if row.get("input", {}).get("sha256") != FIELD_HASHES.get(row.get("case")):
                raise ValueError("resume report contains an invalid input hash")
        report = existing
        start = CASE_ORDER.index(args.resume) + 1
    else:
        if existing and existing.get("cases"):
            raise ValueError("existing cumulative report requires --resume")
        start = 0
        report = {"format": "bressloff-midpoint-damping-v2", "status": "running",
              "model_family": "bressloff_orientation_hypercolumn",
              "source_key": "bressloff-2001", "implementation_status": "bounded sampled damping diagnostic",
              "public_claim_level": "finite sampled diagnostic; no stability claim",
              "rights_status": "generated summary metrics only", "calibration_claim_allowed": False,
              "stability_claim_allowed": False, "parameters": {"gain": GAIN, "n": N, "m": M,
              "response_grid": P, "bias": 0.01, "critical_q": 1.0036017573926368,
              "mu": 0.9142413279010134, "kernel": "finite angular_hexagon",
              "bloch_shift": [0.0, 0.0], "k": args.k, "ncv": args.ncv, "tol": 1e-10,
              "maxiter": 150, "case_seconds": args.max_seconds,
              "startup_memory_guard_gib": 4.6, "case_memory_guard_gib": 4.5,
              "matvec_memory_guard_gib": 3.0}, "cases": [],
              "reproducible_cli": "python tools/bressloff_midpoint_damping.py --branch-tools tools --branch-dir Figure38-119/branch_angular --midpoint Figure38-125/midpoint_extension/unaligned-24.npy --report reports/bressloff-midpoint-damping.json --pause Figure38-123/PAUSE --pause Figure38-124/PAUSE --pause Figure38-125/PAUSE --k 5 --ncv 36 --max-seconds 280 --seed 125"}
    startup_guard = int(4.125 * 1024**3) if args.bounded_resume else int(4.6 * 1024**3)
    case_guard = int(4.125 * 1024**3) if args.bounded_resume else int(4.5 * 1024**3)
    working_guard = 512 * 1024**2 if args.bounded_resume else None
    memory_guard(startup_guard, working_guard, markers)
    for case in cases[start:]:
        pause_guard(markers)
        memory_guard(case_guard, working_guard, markers)
        field_path = case_path(case, Path(args.branch_dir), Path(args.midpoint))
        field, digest = load_case(case, field_path)
        row = analyze_case(case, field, digest, field_path.name, Path(args.branch_tools), markers,
                           args.k, args.ncv, args.max_seconds, args.seed + len(report["cases"]),
                           3 * 1024**3 if not args.bounded_resume else int(3.25 * 1024**3),
                           working_guard)
        report["cases"].append(row)
        report["completed_through"] = case
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.bounded_resume:
        report["effective_guards"] = {"startup_gib": 4.125, "case_gib": 4.125,
                                       "matvec_gib": 3.25, "peak_working_set_mib": 512}
    report = complete_report(report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--branch-tools", required=True)
    parser.add_argument("--branch-dir", required=True)
    parser.add_argument("--midpoint", required=True)
    parser.add_argument("--report", default="reports/bressloff-midpoint-damping.json")
    parser.add_argument("--pause", action="append", default=[])
    parser.add_argument("--case", choices=("positive", "switched", "midpoint"))
    parser.add_argument("--resume", choices=("positive", "switched", "midpoint"))
    parser.add_argument("--bounded-resume", action="store_true")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--ncv", type=int, default=36)
    parser.add_argument("--max-seconds", type=float, default=280.0)
    parser.add_argument("--seed", type=int, default=125)
    args = parser.parse_args()
    try:
        print(json.dumps(run(args), indent=2))
    except PauseRequested as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(75)


if __name__ == "__main__":
    main()
