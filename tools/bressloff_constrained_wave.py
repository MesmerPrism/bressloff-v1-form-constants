"""Figure 38-125 constrained first-wave diagnostic using the repo backend."""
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

import numpy as np

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

N, M = 45, 48
FIELD_SHAPE = (N, N, M)
SOURCE_REL = Path("Figure38-connection/forward-45-8.npy")
SEED_REL = Path("Figure38-125/constrained_path/small-x-step-04.npy")
CANONICAL_REL = Path("Figure38-125/constrained_wave/absent-45.npy")
SOURCE_SHA256 = "af71a8148a555bd56afdac284a2f36f3aa0d949ea7c5a30f9fa699d7629ceb17"
SEED_SHA256 = "d3e31cbf20a81f36bbf7f42f6e033179fdbce7ab97beb8a08293e69d6bf70135"
PAUSE_DIRS = ("Figure38-123", "Figure38-124", "Figure38-125")
MIN_AVAILABLE_BYTES = int(3.4 * 1024**3)
LAUNCH_AVAILABLE_BYTES = int(5.0 * 1024**3)
MIN_DISK_BYTES = 2 * 1024**3


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            value.update(block)
    return value.hexdigest()


def require_no_pause(root: Path) -> None:
    present = [str(root / name / "PAUSE") for name in PAUSE_DIRS
               if (root / name / "PAUSE").exists()]
    if present:
        raise RuntimeError("PAUSE present: " + ", ".join(present))


def available_memory_bytes() -> int:
    if os.name == "nt":
        class Status(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("memory_load", ctypes.c_ulong),
                        ("total_phys", ctypes.c_ulonglong), ("avail_phys", ctypes.c_ulonglong),
                        ("total_page", ctypes.c_ulonglong), ("avail_page", ctypes.c_ulonglong),
                        ("total_virtual", ctypes.c_ulonglong), ("avail_virtual", ctypes.c_ulonglong),
                        ("avail_extended", ctypes.c_ulonglong)]
        status = Status()
        status.length = ctypes.sizeof(Status)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise RuntimeError("GlobalMemoryStatusEx failed")
        return int(status.avail_phys)
    if hasattr(os, "sysconf"):
        return int(os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    raise RuntimeError("cannot measure available memory")


def memory_guard(root: Path, launch: bool = False) -> None:
    available = available_memory_bytes()
    required = LAUNCH_AVAILABLE_BYTES if launch else MIN_AVAILABLE_BYTES
    if available < required:
        raise MemoryError(f"only {available} bytes available; need {required}")
    if shutil.disk_usage(root).free < MIN_DISK_BYTES:
        raise OSError("less than 2 GiB free on the root volume")


def launch_guard(root: Path) -> None:
    require_no_pause(root)
    memory_guard(root, launch=True)
    time.sleep(20)
    require_no_pause(root)
    memory_guard(root, launch=True)


def load_field(path: Path, expected_sha: str) -> np.ndarray:
    if digest(path).lower() != expected_sha.lower():
        raise ValueError(f"digest mismatch: {path}")
    field = np.load(path, allow_pickle=False)
    if field.shape != FIELD_SHAPE or field.dtype != np.dtype("float64"):
        raise ValueError("expected float64 field of shape (45,45,48)")
    if not np.isfinite(field).all():
        raise ValueError("field contains non-finite values")
    return field


def input_paths(root: Path, data_root: Path) -> tuple[Path, Path, Path]:
    return root / SOURCE_REL, root / SEED_REL, data_root / CANONICAL_REL


def finite_value(value) -> bool:
    if isinstance(value, dict):
        return all(finite_value(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return all(finite_value(v) for v in value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        return bool(np.isfinite(value))
    return True


def backend():
    import bressloff_oversample as ov
    return ov


def project(value: np.ndarray, ov) -> np.ndarray:
    """P = spatial inversion-even projection, then only ±(1,0) removal."""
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


def solve_x0(ov, hexagon, seed, gain, root: Path):
    from scipy.sparse.linalg import LinearOperator, gmres

    operator = ov.Padded(hexagon, 5 * hexagon.n, gain)
    field = project(seed, ov)
    for _ in range(16):
        require_no_pause(root)
        memory_guard(root)
        residual = operator.rhs(field)
        projected = project(residual, ov)
        if np.max(np.abs(projected)) < 2e-13:
            return field
        _values, slope = ov.b.response(operator.lift(field), hexagon.bias)
        solver = ov.b.Solver(hexagon)
        pre = solver.preconditioner(operator.mu, slope)
        size = field.size
        action = lambda v: projected_action(v, field, ov, slope, root, operator)
        pre_action = lambda v: projected_preconditioner(v, field, ov, root, pre)
        jacobian = LinearOperator((size, size), matvec=action, dtype=float)
        preconditioner = LinearOperator((size, size), matvec=pre_action, dtype=float)
        delta, status = gmres(jacobian, -projected.ravel(), M=preconditioner,
                              rtol=2e-8, atol=1e-13, restart=80, maxiter=10)
        if status:
            raise RuntimeError(f"projected GMRES failed: {status}")
        field = project(field + delta.reshape(field.shape), ov)
    raise RuntimeError("projected Newton did not converge")


def amplitudes(hexagon, field) -> np.ndarray:
    return np.asarray(hexagon.waves.real @ field.ravel() / field.size, dtype=float)


def cosine_forcing(field: np.ndarray) -> np.ndarray:
    coefficient = np.fft.fft2(field, axes=(0, 1), norm="forward")[1, 0, :].real
    x = 2.0 * np.pi * np.arange(field.shape[0]) / field.shape[0]
    return np.broadcast_to(2.0 * np.cos(x)[:, None, None] * coefficient[None, None, :],
                           field.shape).copy()


def angular_power(field: np.ndarray) -> dict:
    c = np.fft.fft2(field, axes=(0, 1), norm="forward")[1, 0, :].real
    raw = np.abs(np.fft.rfft(c, norm="forward")) ** 2
    power = raw.copy()
    if power.size > 2:
        power[1:-1] *= 2.0
    total = float(np.mean(c ** 2))
    fractions = (power / total).tolist() if total > 0 else [0.0] * power.size
    return {"power": [float(v) for v in power], "fractions": [float(v) for v in fractions],
            "sum_power": float(power.sum()), "mean_c_squared": total}


def metrics(ov, hexagon, field, baseline, gain, data_root: Path) -> dict:
    require_no_pause(data_root)
    memory_guard(data_root)
    operator5 = ov.Padded(hexagon, 5 * hexagon.n, gain)
    operator7 = ov.Padded(hexagon, 7 * hexagon.n, gain)
    f5 = operator5.rhs(field)
    f7 = ov.independent_rhs(operator7, field)
    g = cosine_forcing(f5)
    amp = amplitudes(hexagon, field)
    inversion = float(np.max(np.abs(field - ov.b.even(field))))
    wave_rms = float(ov.b.mode_rms(field))
    return {
        "gain": gain,
        "amplitudes": [float(v) for v in amp],
        "Y": float(amp[1]), "Z": float(amp[2]),
        "critical_signed_projection": float(hexagon.waves.real[0] @ g.ravel() / g.size),
        "forcing_max_abs": float(np.max(np.abs(g))),
        "forcing_rms": float(np.sqrt(np.mean(g * g))),
        "angular_power_spectrum": angular_power(g),
        "inversion_rms": float(np.sqrt(np.mean((field - ov.b.even(field)) ** 2))),
        "inversion_max_abs": inversion,
        "wave_rms": wave_rms,
        "f5_minus_g_max_abs": float(np.max(np.abs(f5 - g))),
        "f7_minus_g_max_abs": float(np.max(np.abs(f7 - g))),
        "motion_relative_to_unforced_baseline": float(
            np.linalg.norm(field - baseline) / np.linalg.norm(baseline)
        ),
        "signs": {"F": "model residual F(u)", "external_compensation": "-F(u)"},
        "thresholds": {"forcing_match": 1e-12, "motion": 0.025, "Y_Z_lower": 0.15},
    }


def report(ov, hexagon, field, baseline, gain, source_rel, seed_rel, seed_sha, field_sha, data_root):
    row = metrics(ov, hexagon, field, baseline, gain, data_root)
    if not np.isfinite(np.asarray(field)).all() or not finite_value(row):
        raise ValueError("non-finite field or diagnostic")
    if row["motion_relative_to_unforced_baseline"] >= 0.025:
        raise ValueError("motion limit exceeded")
    if row["Y"] <= 0.15 or row["Z"] <= 0.15:
        raise ValueError("Y/Z amplitude lower bound failed")
    if row["f5_minus_g_max_abs"] > 1e-12 or row["f7_minus_g_max_abs"] > 1e-12:
        raise ValueError("forcing is not a pure first-wave cosine at 1e-12")
    if row["wave_rms"] > 1e-12 or row["inversion_max_abs"] > 1e-12:
        raise ValueError("mode or inversion guard failed")
    return {
        "format": "bressloff-constrained-wave-v2",
        "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001",
        "implementation_status": "projected first-wave diagnostic",
        "public_claim_level": "diagnostic only",
        "rights_status": "generated data and code only",
        "stability_claim_allowed": False,
        "branch_claim_allowed": False,
        "calibration_claim_allowed": False,
        "N": N, "M": M, "gain": gain,
        "source_file": source_rel, "source_sha256": SOURCE_SHA256,
        "seed_file": seed_rel,
        "seed_sha256": seed_sha, "field_sha256": field_sha,
        "data_paths": {
            "source": source_rel,
            "seed": seed_rel,
            "canonical_field": CANONICAL_REL.as_posix(),
        },
        "reproducible_cli": {
            "solve": "python tools/bressloff_constrained_wave.py --root <bundle-root> --data-root <run-data-root> --output <solve.json> --solve",
            "replay": "python tools/bressloff_constrained_wave.py --root <bundle-root> --data-root <run-data-root> --output <replay.json> --replay",
        },
        "constraint": "ov.b.even spatial inversion; zero only z[1,0,:] and z[-1,0,:]",
        "response_grids": ["5N via ov.Padded.rhs", "7N via ov.independent_rhs"],
        "forcing_convention": "F is model residual; compensating external forcing is -F",
        "row": row,
        "limits": ["no global connectivity inference", "no stability inference", "no hidden inversion defect"],
    }


def run(args):
    root = Path(args.root)
    data_root = Path(args.data_root)
    require_no_pause(root)
    source, seed_path, canonical = input_paths(root, data_root)
    if digest(source).lower() != SOURCE_SHA256.lower():
        raise ValueError("source digest mismatch")
    source_field = load_field(source, SOURCE_SHA256)
    seed = load_field(seed_path, SEED_SHA256)
    ov = backend()
    hexagon = ov.b.Hexagon("even", N, M)
    memory_guard(root)
    if args.replay:
        field = load_field(canonical, digest(canonical))
    else:
        launch_guard(root)
        field = solve_x0(ov, hexagon, seed, 0.06, root)
    require_no_pause(root)
    with BytesIO() as handle:
        np.save(handle, field, allow_pickle=False)
        field_sha = hashlib.sha256(handle.getvalue()).hexdigest()
    result = report(ov, hexagon, field, source_field, 0.06,
                    SOURCE_REL.as_posix(), SEED_REL.as_posix(), SEED_SHA256, field_sha, root)
    if not args.replay:
        if canonical.exists():
            raise FileExistsError(f"refusing to overwrite {canonical}")
        canonical.parent.mkdir(parents=True, exist_ok=True)
        with canonical.open("xb") as handle:
            np.save(handle, field, allow_pickle=False)
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False, sort_keys=True) + "\n",
                            encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--solve", action="store_true")
    group.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
