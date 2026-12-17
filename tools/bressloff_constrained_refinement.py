"""Portable +10% Figure 38 constrained-response refinement.

This module deliberately separates production from replay.  Solve mode
reads the generated restart, corrects one N=99 baseline and one X=0 projected
state, and stores exactly two fields.  Replay validates those fields before any
numerical operation and recomputes the report; it never calls a corrector.
"""
import argparse
import ctypes
import hashlib
import json
import os
import sys
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres

FORMAT = "bressloff-constrained-refinement-v2"
N, M, EXCESS = 99, 48, .10
PAUSES = ("Figure38-123/PAUSE", "Figure38-124/PAUSE", "Figure38-125/PAUSE")
PACKAGE = Path("Figure38-125") / "constrained_refinement"
BASELINE_NAME = "corrected-baseline-99.npy"
FORCED_NAME = "projected-99.npy"
RAW_SHA256 = "d053f4dca93106bced4147c067e7eb957d590ace1651301b6fe463cafb104431"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def pause_check(root):
    found = [name for name in PAUSES if (Path(root) / name).exists()]
    if found:
        raise RuntimeError("PAUSE sentinel present: " + ", ".join(found))


def free_memory_gib():
    """Return Windows available physical memory without a third-party package."""
    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_uint32), ("memory_load", ctypes.c_uint32),
                    ("total", ctypes.c_uint64), ("available", ctypes.c_uint64),
                    ("page_total", ctypes.c_uint64), ("page_available", ctypes.c_uint64),
                    ("virtual_total", ctypes.c_uint64), ("virtual_available", ctypes.c_uint64),
                    ("extended", ctypes.c_uint64), ("virtual_extended", ctypes.c_uint64)]
    try:
        value = Status(); value.length = ctypes.sizeof(Status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(value)):
            return value.available / 1024**3
    except (AttributeError, OSError):
        pass
    return float("inf")


def production_guard(root, minimum_gib=4.0):
    pause_check(root)
    available = free_memory_gib()
    if available < minimum_gib:
        raise MemoryError(f"available memory {available:.2f} GiB is below {minimum_gib:.2f} GiB")


def array_record(path, root):
    """Read and fully describe an array; callers validate this record first."""
    path, root = Path(path), Path(root)
    array = np.load(path, allow_pickle=False, mmap_mode="r")
    return {"path": path.relative_to(root).as_posix(), "sha256": sha256(path),
            "shape": list(array.shape), "dtype": str(array.dtype),
            "finite": bool(np.isfinite(array).all())}


def validated_array(path, root, shape):
    record = array_record(path, root)
    if record["shape"] != list(shape) or record["dtype"] != "float64" or not record["finite"]:
        raise ValueError("array metadata rejected before reshape or numerical use: " + record["path"])
    return np.asarray(np.load(path, allow_pickle=False), dtype=np.float64)


def xq(n=N):
    return 1.0 / np.sqrt(2.0 * n * n * M)


def even(value):
    return .5 * (value + np.roll(value[::-1, ::-1], (1, 1), axis=(0, 1)))


def finite_field(value, label):
    value = np.asarray(value)
    if not np.all(np.isfinite(value)):
        raise FloatingPointError(label + " became non-finite")
    return value


def verify_raw_record(record):
    if (record["sha256"] != RAW_SHA256 or record["shape"] != [N, N, M] or
            record["dtype"] != "float64" or not record["finite"]):
        raise ValueError("raw +10% restart metadata rejected")


def linear_output(image, original):
    return even(np.asarray(image)).ravel() - np.asarray(original).ravel()


def linear_input(original):
    return even(np.asarray(original))


def forced_residual_max(value, q, lambda_reference):
    return float(np.max(np.abs(np.asarray(value).ravel() - lambda_reference * np.asarray(q).ravel())))


def validate_corrected_amplitudes(amplitudes):
    amplitudes = finite_field(amplitudes, "corrected amplitudes")
    if amplitudes[0] <= 0 or amplitudes[1] <= .15 or amplitudes[2] <= .15:
        raise ValueError("corrected anchor is not on the positive branch")


def validate_motion(registration_motion, forced_motion):
    if not registration_motion < 1e-5:
        raise ValueError("registered-to-corrected relative change failed")
    if not forced_motion > registration_motion:
        raise ValueError("forced-to-corrected change is not distinct from registration change")


def inversion_error(value):
    value = np.asarray(value)
    denominator = np.linalg.norm(value)
    if denominator == 0:
        return float("inf")
    return float(np.linalg.norm(value - even(value)) / denominator)


def validate_registration_amplitudes(raw_amp, registered_amp):
    raw_amp, registered_amp = np.asarray(raw_amp), np.asarray(registered_amp)
    if not (raw_amp[1] < 0 and raw_amp[2] < 0):
        raise ValueError("raw restart is expected to have negative Y,Z")
    if not (registered_amp[0] > 0 and registered_amp[1] > 0 and registered_amp[2] > 0):
        raise ValueError("registered restart is not on the positive branch")


def krylov_guard(value, root, label):
    production_guard(root)
    return finite_field(value, label)


def load_backend(repo_tools):
    sys.path.insert(0, str(Path(repo_tools).resolve()))
    import bressloff_oversample as ov
    return ov


def load_registered_restart(root, repo_tools):
    source = Path(root) / "Figure38-oversample" / "restart-297.npy"
    record = array_record(source, root)
    verify_raw_record(record)
    sys.path.insert(0, str(Path(repo_tools).resolve()))
    import bressloff_connection
    import bressloff_oversample as ov
    raw = np.asarray(bressloff_connection.load_restart(source.parent), dtype=np.float64)
    h = bressloff_connection.b.Hexagon("even", N, M)
    raw_amp = h.waves.real @ raw.ravel() / raw.size
    registered = np.asarray(ov.st.half_cell(raw), dtype=np.float64)
    reg_amp = h.waves.real @ registered.ravel() / registered.size
    validate_registration_amplitudes(raw_amp, reg_amp)
    return registered, record, {"raw": raw_amp, "registered": reg_amp}


def q_for(h):
    q = np.asarray(h.waves.real[0], dtype=np.float64).copy()
    q /= np.linalg.norm(q)
    error = abs(float(np.dot(q, q)) - 1.0)
    if error >= 1e-12:
        raise ValueError("q normalization failed")
    return q


def normalization_info(h):
    wave = np.asarray(h.waves.real[0], dtype=np.float64)
    q = wave / np.linalg.norm(wave)
    actual = float(np.dot(wave, q) / wave.size)
    expected = xq(h.n)
    relative_error = abs(actual - expected) / expected
    if not np.isfinite(actual) or relative_error >= 1e-12:
        raise ValueError("X(q) normalization failed")
    return actual, expected, relative_error


def action_factory(ov, h, field, excess, root):
    padded = ov.Padded(h, 5 * h.n, excess)
    _, slope = ov.b.response(padded.lift(field), h.bias)
    def action(original):
        original = krylov_guard(np.asarray(original).reshape(field.shape), root, "linear Krylov input")
        image = padded.mu * padded.native(slope * padded.lift(linear_input(original)))
        return krylov_guard(linear_output(image, original), root, "linear Krylov output")
    return padded, action, slope


def solve_linear(ov, h, field, root):
    padded, action, slope = action_factory(ov, h, field, EXCESS, root)
    q = q_for(h)
    operator = LinearOperator((field.size, field.size), matvec=action, dtype=float)
    preconditioner = ov.b.Solver(h).preconditioner(padded.mu, slope)
    vector, status = gmres(operator, q, M=preconditioner, rtol=2e-9, atol=1e-12,
                            restart=110, maxiter=10)
    if status:
        raise RuntimeError(f"linear refinement GMRES status {status}")
    vector = even(vector.reshape(field.shape))
    x_derivative = float(h.waves.real[0] @ vector.ravel() / field.size)
    if not np.isfinite(x_derivative) or x_derivative >= 0:
        raise ValueError("required dX/dlambda < 0 failed")
    return vector, q


def projected_solve(ov, h, baseline, seed, root):
    padded = ov.Padded(h, 5 * h.n, EXCESS)
    q = q_for(h)
    waves = h.waves.real
    x0 = float(waves[0] @ baseline.ravel() / baseline.size)
    xv = float(waves[0] @ seed.ravel() / baseline.size)
    if not xv < 0:
        raise ValueError("projected seed has wrong susceptibility sign")
    def project(value):
        value = even(np.asarray(value).reshape(baseline.shape)).ravel()
        return value - q * np.dot(q, value)
    field = even(baseline - seed * (x0 / xv))
    field -= (q * np.dot(q, field.ravel())).reshape(field.shape)
    solver = ov.b.Solver(h)
    for _ in range(13):
        pause_check(root)
        f, slope = ov.b.response(padded.lift(field), h.bias)
        finite_field(f, "projected response")
        residual = padded.mu * padded.native(f) - field
        projected = project(residual)
        if np.max(np.abs(projected)) < 1e-13:
            return field
        base_pre = solver.preconditioner(padded.mu, slope)
        def operator(original):
            original = krylov_guard(original, root, "projected Krylov input")
            value = project(original)
            jvalue = padded.mu * padded.native(slope * padded.lift(value.reshape(field.shape))).ravel() - value
            transformed = project(-jvalue)
            return krylov_guard(transformed + original - value, root, "projected Krylov output")
        def preconditioner(original):
            original = krylov_guard(original, root, "projected preconditioner input")
            value = project(original)
            transformed = project(base_pre.matvec(value))
            return krylov_guard(transformed + original - value, root, "projected preconditioner output")
        delta, status = gmres(LinearOperator((field.size,)*2, matvec=operator, dtype=float), projected,
                              M=LinearOperator((field.size,)*2, matvec=preconditioner, dtype=float),
                              rtol=2e-9, atol=1e-12, restart=110, maxiter=10)
        if status:
            raise RuntimeError(f"projected refinement GMRES status {status}")
        field = even(field + delta.reshape(field.shape))
        field -= (q * np.dot(q, field.ravel())).reshape(field.shape)
    raise RuntimeError("projected refinement did not converge")


def mode_rms(ov, field):
    return float(ov.b.mode_rms(field))


def measurements(ov, h, baseline, forced, root):
    q = q_for(h)
    actual_xq, _, _ = normalization_info(h)
    rows = []
    for padding in (5 * h.n, 7 * h.n):
        production_guard(root)
        padded = ov.Padded(h, padding, EXCESS)
        base = padded.rhs(baseline) if padding == 5*h.n else ov.independent_rhs(padded, baseline)
        value = padded.rhs(forced) if padding == 5*h.n else ov.independent_rhs(padded, forced)
        estimate = float(np.dot(value.ravel(), q))
        if padding == 5 * h.n:
            reference = estimate
        rows.append({"grid": padding, "baseline_residual_max": float(np.max(np.abs(base))),
                     "forced_residual_max": forced_residual_max(value, q, reference),
                     "unforced_full_residual_max": float(np.max(np.abs(value))),
                     "lambda": reference if padding == 7 * h.n else estimate,
                     "lambda_estimate": estimate, "lambda_X": (reference if padding == 7 * h.n else estimate)*actual_xq})
    if not np.isclose(rows[0]["lambda_estimate"], rows[1]["lambda_estimate"], rtol=1e-10, atol=1e-12):
        raise ValueError("5N and 7N forced checks disagree on lambda")
    return rows


def atomic_save(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    try:
        with temporary.open("wb") as stream:
            np.save(stream, np.asarray(value, dtype=np.float64), allow_pickle=False)
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def assemble(root, data_root, repo_tools, solve_mode):
    root, data_root = Path(root), Path(data_root)
    package = data_root / PACKAGE
    paths = [package / BASELINE_NAME, package / FORCED_NAME]
    pause_check(root)
    if solve_mode and any(path.exists() for path in paths):
        raise FileExistsError("--solve refuses to overwrite refinement arrays")
    if solve_mode:
        production_guard(root)
    ov = load_backend(repo_tools)
    h = ov.b.Hexagon("even", N, M)
    actual_xq, expected_xq, normalization_error = normalization_info(h)
    registered, raw_record, registration_amplitudes = load_registered_restart(root, repo_tools)
    pause_check(root)
    if solve_mode:
        production_guard(root)
        padded = ov.Padded(h, 5*h.n, EXCESS)
        corrected, _ = ov.correct(padded, ov.b.Solver(h), registered)
        corrected = np.asarray(corrected, dtype=np.float64)
        seed, _ = solve_linear(ov, h, corrected, root)
        forced = projected_solve(ov, h, corrected, seed, root)
    else:
        corrected = validated_array(paths[0], data_root, (N, N, M))
        forced = validated_array(paths[1], data_root, (N, N, M))
    pause_check(root)
    finite_field(corrected, "corrected baseline")
    finite_field(forced, "projected forced field")
    rows = measurements(ov, h, corrected, forced, root)
    amplitudes = h.waves.real @ forced.ravel() / forced.size
    base_amplitudes = h.waves.real @ corrected.ravel() / corrected.size
    validate_corrected_amplitudes(base_amplitudes)
    motion = float(np.linalg.norm(forced-corrected) / np.linalg.norm(corrected))
    baseline_inversion = inversion_error(corrected)
    forced_inversion = inversion_error(forced)
    registration_motion = float(np.linalg.norm(registered-corrected) / np.linalg.norm(corrected))
    x_error = abs(float(amplitudes[0]))
    finite_field(np.asarray([motion, baseline_inversion, forced_inversion, registration_motion,
                             x_error, *amplitudes, *base_amplitudes]), "refinement metrics")
    validate_motion(registration_motion, motion)
    if (max(row["baseline_residual_max"] for row in rows) > 1e-12 or
            max(row["forced_residual_max"] for row in rows) > 1e-12 or x_error > 1e-12 or
            baseline_inversion >= 1e-12 or forced_inversion >= 1e-12 or
            motion >= .025 or min(amplitudes[1:]) <= .15 or min(base_amplitudes[1:]) <= .15):
        raise ValueError("+10% constrained refinement guard failed")
    if solve_mode:
        package.mkdir(parents=True, exist_ok=True)
        atomic_save(paths[0], corrected)
        atomic_save(paths[1], forced)
    return {"format": FORMAT, "model_family": "bressloff_orientation_hypercolumn",
            "source_key": "bressloff-2001", "rights_status": "generated summary metrics only",
            "implementation_status": "correction/projected solve with deterministic replay",
            "public_claim_level": "finite-grid local constrained diagnostic",
            "stability_claim_allowed": False, "calibration_claim_allowed": False,
            "branch_claim_allowed": False, "excess_gain": EXCESS,
            "grid": {"n": N, "orientations": M, "padding_checks": [5*N, 7*N]},
            "signed_convention": {"F": "ov.Padded.rhs", "J": "DF=ov.Padded.derivative",
                                  "constraint": "X=0", "forcing": "F=lambda*q",
                                  "external_input": "-lambda*q", "lambda_X": "lambda*X(q)"},
            "normalization": {"X_of_q": actual_xq, "expected_X_of_q": expected_xq,
                              "relative_error": normalization_error},
            "raw_anchor": raw_record, "registration": {
                "raw_amplitudes": {"X": float(registration_amplitudes["raw"][0]), "Y": float(registration_amplitudes["raw"][1]), "Z": float(registration_amplitudes["raw"][2])},
                "registered_amplitudes": {"X": float(registration_amplitudes["registered"][0]), "Y": float(registration_amplitudes["registered"][1]), "Z": float(registration_amplitudes["registered"][2])},
                "relative_change_to_corrected": registration_motion},
            "fields": {"corrected_baseline": array_record(paths[0], data_root),
                        "projected_forced": array_record(paths[1], data_root)},
            "baseline_amplitudes": {"X": float(base_amplitudes[0]), "Y": float(base_amplitudes[1]), "Z": float(base_amplitudes[2])},
            "forced_amplitudes": {"X": float(amplitudes[0]), "Y": float(amplitudes[1]), "Z": float(amplitudes[2])},
            "relative_motion": motion, "inversion_error": {"baseline": baseline_inversion, "forced": forced_inversion},
            "X_error": x_error, "orientation_mode_rms_10": mode_rms(ov, forced),
            "checks": rows,
            "limitations": ["One +10% N=99 local constrained diagnostic; no continuation, stability, calibration, or branch claim."],
            "reproducible_cli": "python tools/bressloff_constrained_refinement.py --root . --data-root . --repo-tools tools --output reports/bressloff-constrained-refinement.json --replay"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--repo-tools", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--solve", action="store_true")
    mode.add_argument("--replay", action="store_true")
    args = parser.parse_args(argv)
    data_root = args.root if args.data_root is None else args.data_root
    result = assemble(args.root, data_root, args.repo_tools, args.solve)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
