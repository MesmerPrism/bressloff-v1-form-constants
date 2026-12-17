"""Exact streamed frozen-field origin decomposition for the compensating wave."""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
from scipy.signal import resample

M, BIAS, GAIN = 48, 0.01, 0.06
FIELD_SPECS = {
    45: (Path("Figure38-125/constrained_wave/absent-45.npy"),
         "b985a071bf1fe73cb1fb078927d976ca17ddc734cd904bdf3c1fc4d726219df0"),
    99: (Path("Figure38-125/constrained_wave/absent-99.npy"),
         "ccbdd399dad21ddb21980512b7d63698148fa1a50c74587d41a9c00dacb77123"),
}
TOL = 1e-12


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def available_memory_bytes() -> int:
    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("memory_load", ctypes.c_ulong),
                    ("total_phys", ctypes.c_ulonglong), ("avail_phys", ctypes.c_ulonglong),
                    ("total_page", ctypes.c_ulonglong), ("avail_page", ctypes.c_ulonglong),
                    ("total_virtual", ctypes.c_ulonglong), ("avail_virtual", ctypes.c_ulonglong),
                    ("avail_extended", ctypes.c_ulonglong)]
    status = Status()
    status.length = ctypes.sizeof(Status)
    if os.name == "nt":
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise RuntimeError("GlobalMemoryStatusEx failed")
        return int(status.avail_phys)
    return int(os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))


def require_no_pause(root: Path) -> None:
    present = [str(root / name / "PAUSE") for name in ("Figure38-123", "Figure38-124", "Figure38-125")
               if (root / name / "PAUSE").exists()]
    if present:
        raise RuntimeError("PAUSE present: " + ", ".join(present))


def exact_response(u: np.ndarray, bias: float) -> np.ndarray:
    t = np.tanh(u)
    den = 1.0 - bias * bias * t * t
    return bias * t * t / den + t / den


def split_response(u: np.ndarray, bias: float) -> tuple[np.ndarray, ...]:
    t = np.tanh(u)
    den = 1.0 - bias * bias * t * t
    return u, bias * u * u, bias * t * t / den - bias * u * u, t / den - u


def recombine_response(parts: tuple[np.ndarray, ...]) -> np.ndarray:
    return sum(parts)


def split_quadratic_from_oversampled(quadratic_coefficient: np.ndarray,
                                     field_coefficient: np.ndarray,
                                     bias: float):
    """Split an already-quadratured coefficient; never convolve a base grid."""
    pair = 2.0 * bias * np.conj(field_coefficient[0, 1] * field_coefficient[-1, -1])
    return pair, quadratic_coefficient - pair


def _backend():
    import bressloff_oversample as ov
    return ov


def _load_field(path: Path, n: int, expected_sha: str) -> np.ndarray:
    if digest(path).lower() != expected_sha:
        raise ValueError("frozen field SHA-256 mismatch")
    value = np.load(path, allow_pickle=False)
    if value.shape != (n, n, M) or value.dtype != np.dtype("float64") or not np.isfinite(value).all():
        raise ValueError(f"expected finite float64 field of shape ({n},{n},{M})")
    return value


def coefficient(field: np.ndarray) -> np.ndarray:
    return np.fft.fft2(field, axes=(0, 1), norm="forward")[1, 0]


def operator_mu(h) -> float:
    return float(h.c["critical_mu"] * (1.0 + GAIN))


def signed_projection(part: np.ndarray, total: np.ndarray) -> float:
    return float(np.vdot(part, total).real / np.vdot(total, total).real)


def angular_k2_fraction(total: np.ndarray) -> float:
    q = np.fft.fft(total, norm="forward")
    return float((abs(q[2]) ** 2 + abs(q[-2]) ** 2) / np.sum(abs(q) ** 2))


def signed_angular_k2_projection(part: np.ndarray, total: np.ndarray) -> float:
    part_q = np.fft.fft(part, norm="forward")
    total_q = np.fft.fft(total, norm="forward")
    bins = [2, -2]
    return float(np.real(np.vdot(part_q[bins], total_q[bins])) /
                 np.sum(abs(total_q[bins]) ** 2))


def yz_pair_from_critical(w: np.ndarray, y_coefficient: np.ndarray,
                          z_coefficient: np.ndarray, bias: float) -> np.ndarray:
    y_projection = w[1] * np.vdot(w[1], y_coefficient) / M
    z_projection = w[2] * np.vdot(w[2], z_coefficient) / M
    return 2.0 * bias * np.conj(y_projection * z_projection)


def _resampled_plane(field: np.ndarray, p: int, angle: int) -> np.ndarray:
    plane = resample(field[:, :, angle], p, axis=0)
    return resample(plane, p, axis=1).real


def _quadrature(plane: np.ndarray) -> complex:
    p = plane.shape[0]
    phase = np.exp(-2j * np.pi * np.arange(p) / p)
    return np.sum(plane * phase[:, None]) / (p * p)


def _forcing(coefficient_vector: np.ndarray, n: int = 45) -> np.ndarray:
    x = 2.0 * np.pi * np.arange(n) / n
    return np.broadcast_to(2.0 * np.real(np.exp(1j * x)[:, None, None] * coefficient_vector[None, None, :]),
                           (n, n, coefficient_vector.size)).copy()


def streamed_components(field: np.ndarray, h, p: int):
    """Stream one orientation plane; return complex [1,0] vectors and checks."""
    a = _backend().Padded(h, p, GAIN)
    mu = operator_mu(h)
    vectors = [np.zeros(M, dtype=complex) for _ in range(4)]
    exact = np.zeros(M, dtype=complex)
    recombined = np.zeros(M, dtype=complex)
    quadratic = np.zeros(M, dtype=complex)
    for angle in range(M):
        u = _resampled_plane(field, p, angle)
        lifted_parts = split_response(u, BIAS)
        if np.max(np.abs(recombine_response(lifted_parts) - exact_response(u, BIAS))) > TOL:
            raise ArithmeticError(f"pointwise split mismatch at {p}N")
        for index, part in enumerate(lifted_parts):
            vectors[index][angle] = _quadrature(part)
        recombined[angle] = _quadrature(recombine_response(lifted_parts))
        exact[angle] = _quadrature(exact_response(u, BIAS))
        quadratic[angle] = _quadrature(BIAS * u * u)
    kernel = lambda r: mu * (r @ h.local + r * h.diag[1, 0])
    forcing = [kernel(vector) - (coefficient(field) if index == 0 else 0.0)
               for index, vector in enumerate(vectors)]
    total = kernel(exact) - coefficient(field)
    if np.max(np.abs(recombined - exact)) > TOL:
        raise ArithmeticError(f"complex response recombination mismatch at {p}N")
    if np.max(np.abs(sum(forcing) - total)) > TOL:
        raise ArithmeticError(f"forcing recombination mismatch at {p}N")
    return forcing, total, quadratic, {"response": float(np.max(np.abs(recombined - exact))),
                                       "forcing": float(np.max(np.abs(sum(forcing) - total)))}


def streamed_native_forcing(field: np.ndarray, h, p: int) -> np.ndarray:
    """Stream exact response planes to native size, then apply the finite kernel."""
    n = field.shape[0]
    response_native = np.empty_like(field)
    for angle in range(M):
        response = exact_response(_resampled_plane(field, p, angle), BIAS)
        down = resample(response, n, axis=0)
        response_native[:, :, angle] = resample(down, n, axis=1).real
    a = _backend().Padded(h, p, GAIN)
    spectrum = a.spectrum(response_native)
    filtered = spectrum @ h.local + spectrum * h.diag
    return operator_mu(h) * a.values(filtered, n) - field


def _metric(part, total, h, total_k, n):
    denom = float(np.vdot(total, total).real)
    wave = h.waves.real.reshape(3, n, n, M)[0]
    physical = _forcing(part, n)
    return {"signed_projection_on_total": float(np.vdot(part, total).real / np.vdot(total, total).real),
            "norm_ratio_to_total": float(np.linalg.norm(part) / np.linalg.norm(total)),
            "signed_critical_X": float(np.sum(wave * physical) / physical.size),
            "signed_angular_k2_projection": signed_angular_k2_projection(part, total_k),
            "max_abs": float(np.max(np.abs(physical))),
            "signed_projection_denominator": denom}


def _resample_field(field: np.ndarray, n: int) -> np.ndarray:
    result = np.empty((n, n, field.shape[2]), dtype=float)
    for angle in range(field.shape[2]):
        result[:, :, angle] = _resampled_plane(field, n, angle)
    return result


def _case(root: Path, n: int, ov):
    field_rel, field_sha = FIELD_SPECS[n]
    field = _load_field(root / field_rel, n, field_sha)
    h = ov.b.Hexagon("even", n, M)
    parts5, total5, quadratic5, check5 = streamed_components(field, h, 5 * n)
    parts7, total7, quadratic7, check7 = streamed_components(field, h, 7 * n)
    if np.max(np.abs(total5 - total7)) > TOL:
        raise ArithmeticError(f"{n}: 5N/7N total forcing mismatch")
    field_fourier = np.fft.fft2(field, axes=(0, 1), norm="forward")
    pair5, remaining5 = split_quadratic_from_oversampled(quadratic5, field_fourier, BIAS)
    pair7, remaining7 = split_quadratic_from_oversampled(quadratic7, field_fourier, BIAS)
    mu = operator_mu(h)
    pair_forcing5 = mu * (pair5 @ h.local + pair5 * h.diag[1, 0])
    remaining_forcing5 = mu * (remaining5 @ h.local + remaining5 * h.diag[1, 0])
    pair_forcing7 = mu * (pair7 @ h.local + pair7 * h.diag[1, 0])
    remaining_forcing7 = mu * (remaining7 @ h.local + remaining7 * h.diag[1, 0])
    if np.max(np.abs(pair5 + remaining5 - quadratic5)) > TOL or np.max(np.abs(pair7 + remaining7 - quadratic7)) > TOL:
        raise ArithmeticError(f"{n}: pair/remaining closure mismatch")
    if np.max(np.abs(pair_forcing5 + remaining_forcing5 - mu * (quadratic5 @ h.local + quadratic5 * h.diag[1, 0]))) > TOL:
        raise ArithmeticError(f"{n}: 5N quadratic forcing closure mismatch")
    if np.max(np.abs(pair_forcing7 + remaining_forcing7 - mu * (quadratic7 @ h.local + quadratic7 * h.diag[1, 0]))) > TOL:
        raise ArithmeticError(f"{n}: 7N quadratic forcing closure mismatch")
    quad5 = mu * (quadratic5 @ h.local + quadratic5 * h.diag[1, 0])
    quad7 = mu * (quadratic7 @ h.local + quadratic7 * h.diag[1, 0])
    if abs(signed_projection(pair_forcing5 + remaining_forcing5, total5) -
           signed_projection(parts5[1], total5)) > TOL:
        raise ArithmeticError(f"{n}: 5N pair closure projection mismatch")
    if abs(signed_projection(pair_forcing7 + remaining_forcing7, total7) -
           signed_projection(parts7[1], total7)) > TOL:
        raise ArithmeticError(f"{n}: 7N pair closure projection mismatch")
    if np.max(np.abs(quad5 - parts5[1])) > TOL or np.max(np.abs(quad7 - parts7[1])) > TOL:
        raise ArithmeticError(f"{n}: pure quadratic component mismatch")
    total = total5
    w = h.waves.reshape(3, n, n, M).real[:, 0, 0, :]
    U = field_fourier
    yz_pair = yz_pair_from_critical(w, U[0, 1], U[-1, -1], BIAS)
    names = ("linear_including_minus_u", "pure_quadratic", "higher_even_remainder", "nonlinear_odd_remainder")
    rows = {name: _metric(value, total, h, total, n) for name, value in zip(names, parts5)}
    rows["pure_quadratic_resonant_pair"] = _metric(pair_forcing5, total, h, total, n)
    rows["pure_quadratic_remaining_pairs"] = _metric(remaining_forcing5, total, h, total, n)
    rows["quadratic_YZ_pair_critical_angular_only"] = _metric(mu * (yz_pair @ h.local + yz_pair * h.diag[1, 0]), total, h, total, n)
    projections5 = [signed_projection(value, total5) for value in parts5]
    projections7 = [signed_projection(value, total7) for value in parts7]
    pair_projection_closure5 = signed_projection(pair_forcing5, total5) + signed_projection(remaining_forcing5, total5)
    pair_projection_closure7 = signed_projection(pair_forcing7, total7) + signed_projection(remaining_forcing7, total7)
    if abs(sum(projections5) - 1.0) > TOL or abs(sum(projections7) - 1.0) > TOL:
        raise ArithmeticError(f"{n}: component signed projection closure mismatch")
    result = {"n": n, "field": field_rel.as_posix(), "field_sha256": field_sha, "mu": mu,
              "verification": {"5N": check5, "7N": check7,
                               "cross_grid_max_abs": float(np.max(np.abs(total5 - total7))),
                               "pair_remaining_5N_max_abs": float(np.max(np.abs(pair5 + remaining5 - quadratic5))),
                               "pair_remaining_7N_max_abs": float(np.max(np.abs(pair7 + remaining7 - quadratic7))),
                               "signed_projection_closure_5N": float(sum(projections5) - 1.0),
                               "signed_projection_closure_7N": float(sum(projections7) - 1.0),
                               "pair_projection_closure_5N": float(pair_projection_closure5 - signed_projection(parts5[1], total5)),
                               "pair_projection_closure_7N": float(pair_projection_closure7 - signed_projection(parts7[1], total7))},
              "measured": {"forcing_max_abs": float(np.max(np.abs(_forcing(total, n))),),
                           "critical_signed_projection": float(np.sum(h.waves.real[0] * _forcing(total, n).ravel()) / (n * n * M)),
                           "angular_k2_fraction": angular_k2_fraction(total)},
              "rows": rows, "quadratic_pair_coefficients": {
                  "exact_resonant_5N": [float(v.real) for v in pair5],
                  "remaining_5N_norm": float(np.linalg.norm(remaining5)),
                  "exact_resonant_7N": [float(v.real) for v in pair7],
                  "remaining_7N_norm": float(np.linalg.norm(remaining7)),
                  "YZ_critical_only": [float(v.real) for v in yz_pair]}}
    native5 = streamed_native_forcing(field, h, 5 * n)
    native7 = streamed_native_forcing(field, h, 7 * n)
    native5_coefficient = coefficient(native5)
    native7_coefficient = coefficient(native7)
    native5_total5 = float(np.max(np.abs(native5_coefficient - total5)))
    native7_total7 = float(np.max(np.abs(native7_coefficient - total7)))
    native5_native7 = float(np.max(np.abs(native5_coefficient - native7_coefficient)))
    if max(native5_total5, native7_total7, native5_native7) > TOL:
        raise ArithmeticError(f"{n}: native/oversampled total angular forcing mismatch")
    result["verification"].update({
        "native5_vs_total5_max_abs": native5_total5,
        "native7_vs_total7_max_abs": native7_total7,
        "native5_vs_native7_max_abs": native5_native7,
        "native_5N_7N_max_abs": float(np.max(np.abs(native5 - native7))),
    })
    return result, field, total, native5


def run(root: Path) -> dict:
    require_no_pause(root)
    if available_memory_bytes() < 3 * 1024**3:
        raise MemoryError("need at least 3 GiB free RAM")
    require_no_pause(root)
    ov = _backend()
    case45, field45, total45, native45 = _case(root, 45, ov)
    require_no_pause(root)
    case99, field99, total99, native99 = _case(root, 99, ov)
    require_no_pause(root)
    finer = total99
    angular_relative = float(np.linalg.norm(total45 - total99) / np.linalg.norm(finer))
    angular_overlap = float(np.vdot(total45, total99).real / (np.linalg.norm(total45) * np.linalg.norm(total99)))
    finer_field = field99
    resampled_field45 = _resample_field(field45, 99)
    whole_relative = float(np.linalg.norm(resampled_field45 - finer_field) /
                           np.linalg.norm(finer_field))
    whole_overlap = float(np.vdot(resampled_field45, finer_field).real /
                          (np.linalg.norm(resampled_field45) * np.linalg.norm(finer_field)))
    return {"format": "bressloff-wave-origin-v3", "model_family": "bressloff_orientation_hypercolumn",
            "source_key": "bressloff-2001", "implementation_status": "exact streamed frozen-field decomposition",
            "public_claim_level": "diagnostic only", "rights_status": "generated data and code only",
            "branch_claim_allowed": False, "stability_claim_allowed": False, "calibration_claim_allowed": False,
            "M": M, "bias": BIAS, "gain_excess": GAIN,
            "response_grids": ["5N via streamed scipy.signal.resample", "7N via streamed scipy.signal.resample"],
            "decomposition": "F=mu*K*response(u,bias)-u; exact pointwise tanh split; no truncated series",
            "cases": {"N45": case45, "N99": case99},
            "N45_to_N99": {"angular_vector_relative_l2_finer_denominator": angular_relative,
                            "angular_vector_overlap": angular_overlap,
                            "whole_field_relative_l2_finer_denominator": whole_relative,
                            "whole_field_overlap": whole_overlap},
            "reproducible_cli": "python tools/bressloff_wave_origin.py --root . --output reports/bressloff-wave-origin.json",
            "limits": ["frozen field only", "no cause claim", "no branch, stability, or calibration inference"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
