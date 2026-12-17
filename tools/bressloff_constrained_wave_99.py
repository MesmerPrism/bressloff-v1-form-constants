"""N99 Figure 38-125 constrained first-wave diagnostic."""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import shutil
import time
from io import BytesIO
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np

# Reuse the sibling's verified portable helpers without changing its globals.
import bressloff_constrained_wave as base  # noqa: E402

N, M, GAIN = 99, 48, 0.06
FIELD_SHAPE = (N, N, M)
SOURCE_REL = Path("Figure38-connection/forward-99-8.npy")
SEED_REL = Path("Figure38-125/constrained_response/projected-99.npy")
CANONICAL_REL = Path("Figure38-125/constrained_wave/absent-99.npy")
SOURCE_SHA256 = "aa102bb0cfc09daa56da4249d367b0e9d48675a66ad5e050e9b4f68e949804b2"
SEED_SHA256 = "0b3a2576d5482f2791e23b5f1f0462374e9989d973f797c584bf3c21da1aa93f"
PAUSE_DIRS = ("Figure38-123", "Figure38-124", "Figure38-125")
MIN_AVAILABLE = int(4.0 * 1024**3)
LAUNCH_AVAILABLE = int(6.25 * 1024**3)
MIN_DISK = 2 * 1024**3
PEAK_TARGET = int(1.8 * 1024**3)


def require_no_pause(root: Path) -> None:
    base.require_no_pause(root)


def available_memory_bytes() -> int:
    return base.available_memory_bytes()


def working_set_bytes() -> tuple[int, int]:
    if os.name != "nt":
        return 0, 0
    from ctypes import wintypes
    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
    counters = Counters()
    counters.cb = ctypes.sizeof(Counters)
    psapi = ctypes.WinDLL("psapi")
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    if not psapi.GetProcessMemoryInfo(ctypes.windll.kernel32.GetCurrentProcess(),
                                      ctypes.byref(counters), counters.cb):
        raise RuntimeError("GetProcessMemoryInfo failed")
    return int(counters.WorkingSetSize), int(counters.PeakWorkingSetSize)


def memory_guard(root: Path, launch: bool = False) -> None:
    required = LAUNCH_AVAILABLE if launch else MIN_AVAILABLE
    available = available_memory_bytes()
    if available < required:
        raise MemoryError(f"available RAM {available} below {required}")
    if shutil.disk_usage(root).free < MIN_DISK:
        raise OSError("less than 2 GiB free disk")
    current, peak = working_set_bytes()
    if peak and peak >= PEAK_TARGET:
        raise MemoryError(f"process peak working set {peak} exceeds 1.8 GiB")
    if current and current >= PEAK_TARGET:
        raise MemoryError(f"process working set {current} exceeds 1.8 GiB")


def launch_guard(root: Path) -> None:
    require_no_pause(root)
    memory_guard(root, launch=True)
    time.sleep(20)
    require_no_pause(root)
    memory_guard(root, launch=True)


def input_paths(root: Path, data_root: Path) -> tuple[Path, Path, Path]:
    return root / SOURCE_REL, root / SEED_REL, data_root / CANONICAL_REL


def load_field(path: Path, expected_sha: str) -> np.ndarray:
    if base.digest(path).lower() != expected_sha.lower():
        raise ValueError(f"digest mismatch: {path}")
    field = np.load(path, allow_pickle=False)
    if field.shape != FIELD_SHAPE or field.dtype != np.dtype("float64"):
        raise ValueError(f"expected float64 field of shape {FIELD_SHAPE}")
    if not np.isfinite(field).all():
        raise ValueError("non-finite field")
    return field


def project(value: np.ndarray, ov) -> np.ndarray:
    even = ov.b.even(np.asarray(value).reshape(FIELD_SHAPE))
    z = np.fft.fft2(even, axes=(0, 1))
    z[1, 0, :] = 0.0
    z[-1, 0, :] = 0.0
    return np.fft.ifft2(z, axes=(0, 1)).real


def projected_action(vector, field, ov, slope, root: Path, operator):
    require_no_pause(root)
    memory_guard(root)
    value = vector.reshape(field.shape)
    p_value = project(value, ov)
    jac = operator.derivative(p_value, slope)
    return (project(jac, ov) + (value - p_value)).ravel()


def projected_preconditioner(vector, field, ov, root: Path, preconditioner):
    require_no_pause(root)
    memory_guard(root)
    value = vector.reshape(field.shape)
    p_value = project(value, ov)
    return (project(preconditioner.matvec(p_value.ravel()), ov) + (value - p_value)).ravel()


def solve_x0(ov, hexagon, seed, root: Path):
    from scipy.sparse.linalg import LinearOperator, gmres

    operator = ov.Padded(hexagon, 5 * hexagon.n, GAIN)
    field = project(seed, ov)
    for _ in range(16):
        require_no_pause(root)
        memory_guard(root)
        residual = operator.rhs(field)
        projected = project(residual, ov)
        if np.max(np.abs(projected)) < 2e-13:
            return field
        _values, slope = ov.b.response(operator.lift(field), hexagon.bias)
        pre = ov.b.Solver(hexagon).preconditioner(operator.mu, slope)
        shape = (field.size, field.size)
        action = lambda v: projected_action(v, field, ov, slope, root, operator)
        pre_action = lambda v: projected_preconditioner(v, field, ov, root, pre)
        jacobian = LinearOperator(shape, matvec=action, dtype=float)
        preconditioner = LinearOperator(shape, matvec=pre_action, dtype=float)
        delta, status = gmres(jacobian, -projected.ravel(), M=preconditioner,
                              rtol=2e-8, atol=1e-13, restart=80, maxiter=10)
        if status:
            raise RuntimeError(f"projected GMRES failed: {status}")
        field = project(field + delta.reshape(field.shape), ov)
    raise RuntimeError("projected Newton did not converge")


def amplitudes(hexagon, field) -> np.ndarray:
    return np.asarray(hexagon.waves.real @ field.ravel() / field.size, dtype=float)


def metrics(ov, hexagon, field, baseline, root: Path) -> dict:
    require_no_pause(root)
    memory_guard(root)
    operator5 = ov.Padded(hexagon, 5 * hexagon.n, GAIN)
    operator7 = ov.Padded(hexagon, 7 * hexagon.n, GAIN)
    f5 = operator5.rhs(field)
    require_no_pause(root)
    memory_guard(root)
    f7 = ov.independent_rhs(operator7, field)
    g = base.cosine_forcing(f5)
    amp = amplitudes(hexagon, field)
    inversion = field - ov.b.even(field)
    return {
        "gain": GAIN,
        "amplitudes": [float(v) for v in amp],
        "Y": float(amp[1]), "Z": float(amp[2]),
        "critical_signed_projection": float(hexagon.waves.real[0] @ g.ravel() / g.size),
        "forcing_max_abs": float(np.max(np.abs(g))),
        "forcing_rms": float(np.sqrt(np.mean(g * g))),
        "angular_power_spectrum": base.angular_power(g),
        "inversion_rms": float(np.sqrt(np.mean(inversion * inversion))),
        "inversion_max_abs": float(np.max(np.abs(inversion))),
        "wave_rms": float(ov.b.mode_rms(field)),
        "f5_minus_g_max_abs": float(np.max(np.abs(f5 - g))),
        "f7_minus_g_max_abs": float(np.max(np.abs(f7 - g))),
        "motion_relative_to_unforced_baseline": float(np.linalg.norm(field - baseline) / np.linalg.norm(baseline)),
        "signs": {"F": "model residual F(u)", "external_compensation": "-F(u)"},
        "thresholds": {"forcing_match": 1e-12, "wave_and_inversion": 1e-12,
                        "motion": 0.025, "Y_Z_lower": 0.15},
    }


def make_report(ov, hexagon, field, baseline, root, source_rel, seed_rel, field_sha):
    row = metrics(ov, hexagon, field, baseline, root)
    values = [field, row]
    if not all(np.isfinite(np.asarray(v)).all() for v in values if not isinstance(v, dict)):
        raise ValueError("non-finite field")
    if not base.finite_value(row):
        raise ValueError("non-finite diagnostic")
    if row["motion_relative_to_unforced_baseline"] >= 0.025:
        raise ValueError("motion limit exceeded")
    if row["Y"] <= 0.15 or row["Z"] <= 0.15:
        raise ValueError("Y/Z lower bound failed")
    if row["wave_rms"] > 1e-12 or row["inversion_max_abs"] > 1e-12:
        raise ValueError("wave/inversion guard failed")
    if row["f5_minus_g_max_abs"] > 1e-12 or row["f7_minus_g_max_abs"] > 1e-12:
        raise ValueError("common compensated residual failed")
    return {
        "format": "bressloff-constrained-wave-99-v1",
        "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001",
        "implementation_status": "N99 projected first-wave diagnostic",
        "public_claim_level": "diagnostic only",
        "rights_status": "generated data and code only",
        "stability_claim_allowed": False, "branch_claim_allowed": False,
        "calibration_claim_allowed": False,
        "N": N, "M": M, "gain": GAIN,
        "source_file": source_rel, "source_sha256": SOURCE_SHA256,
        "seed_file": seed_rel, "seed_sha256": SEED_SHA256,
        "canonical_field": CANONICAL_REL.as_posix(), "field_sha256": field_sha,
        "data_paths": {
            "source": source_rel, "seed": seed_rel,
            "canonical_field": CANONICAL_REL.as_posix(),
        },
        "constraint": "ov.b.even spatial inversion; only z[1,0,:] and z[-1,0,:] zeroed",
        "response_grids": ["5N via ov.Padded.rhs", "7N via ov.independent_rhs"],
        "forcing_convention": "F is model residual; compensating external forcing is -F",
        "reproducible_cli": {
            "solve": "python tools/bressloff_constrained_wave_99.py --root <bundle-root> --data-root <run-data-root> --output <solve.json> --solve",
            "replay": "python tools/bressloff_constrained_wave_99.py --root <bundle-root> --data-root <run-data-root> --output <replay.json> --replay",
        },
        "row": row,
        "limits": ["no global branch inference", "no stability inference", "resolution comparison only"],
    }


def run(args):
    root, data_root = Path(args.root), Path(args.data_root)
    require_no_pause(root)
    source, seed_path, canonical = input_paths(root, data_root)
    source_field = load_field(source, SOURCE_SHA256)
    seed = load_field(seed_path, SEED_SHA256)
    ov = base.backend()
    hexagon = ov.b.Hexagon("even", N, M)
    memory_guard(root)
    if args.replay:
        field = load_field(canonical, base.digest(canonical))
    else:
        launch_guard(root)
        field = solve_x0(ov, hexagon, seed, root)
    require_no_pause(root)
    with BytesIO() as handle:
        np.save(handle, field, allow_pickle=False)
        field_sha = hashlib.sha256(handle.getvalue()).hexdigest()
    report = make_report(ov, hexagon, field, source_field, root,
                        SOURCE_REL.as_posix(), SEED_REL.as_posix(), field_sha)
    if not args.replay:
        if canonical.exists():
            raise FileExistsError(f"refusing to overwrite {canonical}")
        canonical.parent.mkdir(parents=True, exist_ok=True)
        with canonical.open("xb") as handle:
            np.save(handle, field, allow_pickle=False)
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False, sort_keys=True) + "\n",
                           encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--solve", action="store_true")
    group.add_argument("--replay", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
