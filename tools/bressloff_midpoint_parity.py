"""Bounded, no-solve parity and translation-defect diagnostic."""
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

N, M = 45, 72
PAD = 3 * N
GAINS = np.linspace(0.01032, 0.012701731547346086, 5)
FIELD_HASHES = (
    "013ccb60008f768dbb519749cfd1f6fd279e258b45177514ff0f3a51bebb66c3",
    "0b096898490b4338d9939cbcc0da603c275945c1f2380615558ef8c3fbd67546",
    "14ed5884fdf51ac0ed6033811d7f569a0230b844c9d112bbd2f23f849df25540",
    "7691ce2c7c5096bbb1d1c7b5f988d3c592ee749ce61ef0100df0a280e901bdca",
    "9e2d0eba7beb434f3c5272f0203df0f8c0cbe369ca2726028b025eabde01d482",
)
SEGMENT_NORMALIZED_SHA256 = "dfa28ee750a58143253dba4c4c15b65a0782d21ccfe9172644fb61e6b7f39f99"
MAX_RSS_MIB = 400.0
RUNTIME_FREE_MIB = 3328.0
STARTUP_FREE_MIB = 4096.0


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def normalized_sha256(path):
    text = Path(path).read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return hashlib.sha256(text).hexdigest()


def verify_binary_hash(path, expected):
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"hash mismatch: {actual} != {expected}")
    return actual


def available_memory_mib():
    if sys.platform == "win32":
        class State(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
                        ("total", ctypes.c_ulonglong), ("available", ctypes.c_ulonglong),
                        ("page_total", ctypes.c_ulonglong), ("page_available", ctypes.c_ulonglong),
                        ("virtual_total", ctypes.c_ulonglong), ("virtual_available", ctypes.c_ulonglong),
                        ("extended", ctypes.c_ulonglong)]
        state = State(); state.length = ctypes.sizeof(State)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(state)):
            return state.available / (1024.0 * 1024.0)
    if sys.platform.startswith("linux"):
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return float(line.split()[1]) / 1024.0
    raise RuntimeError("cannot determine available memory")


def rss_mib():
    if sys.platform == "win32":
        class Counters(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_ulong), ("page_faults", ctypes.c_ulong),
                        ("peak", ctypes.c_size_t), ("current", ctypes.c_size_t),
                        ("quota_peak_paged", ctypes.c_size_t), ("quota_paged", ctypes.c_size_t),
                        ("quota_peak_nonpaged", ctypes.c_size_t), ("quota_nonpaged", ctypes.c_size_t),
                        ("pagefile", ctypes.c_size_t), ("peak_pagefile", ctypes.c_size_t)]
        counters = Counters(); counters.cb = ctypes.sizeof(Counters)
        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        psapi = ctypes.windll.psapi.GetProcessMemoryInfo
        psapi.argtypes = [ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_ulong]
        psapi.restype = ctypes.c_int
        if psapi(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            return counters.peak / (1024.0 * 1024.0)
    if sys.platform.startswith("linux"):
        return float(Path("/proc/self/status").read_text().split("VmHWM:")[1].split()[0]) / 1024.0
    raise RuntimeError("cannot determine process peak")


def memory_guard(label, minimum):
    if rss_mib() > MAX_RSS_MIB:
        raise MemoryError(f"{label}: process peak exceeds configured limit")
    if available_memory_mib() < minimum:
        raise MemoryError(f"{label}: available memory below configured limit")


def check_pause(markers):
    present = [str(Path(p)) for p in markers if Path(p).exists()]
    if present:
        raise RuntimeError("pause marker present")


def common_shift_from_phases(p, q):
    return float(p + q), float(-p)


def fourier_shift(field, shift):
    n = field.shape[0]
    k = np.fft.fftfreq(n) * n
    phase = np.exp(1j * (k[:, None] * shift[0] + k[None, :] * shift[1]))
    transformed = np.fft.fft2(field, axes=(0, 1), norm="forward")
    multiplier = phase if field.ndim == 2 else phase[..., None]
    return np.fft.ifft2(transformed * multiplier, axes=(0, 1), norm="forward").real


def inversion(field):
    index = (-np.arange(field.shape[0])) % field.shape[0]
    return field[np.ix_(index, index)]


def inversion_average(field):
    return 0.5 * (field + inversion(field))


def inversion_defect(field):
    return float(np.sqrt(np.mean((field - inversion(field)) ** 2)))


def parity_metrics(field):
    even = inversion_average(field)
    odd = 0.5 * (field - inversion(field))
    scale = float(np.sqrt(np.mean(field * field)))
    even_rms = float(np.sqrt(np.mean(even * even)))
    odd_rms = float(np.sqrt(np.mean(odd * odd)))
    return {"even_rms": even_rms, "odd_rms": odd_rms,
            "odd_relative_l2": odd_rms / scale if scale else 0.0}


def verify_inversion_fft(field):
    spectrum = np.fft.fft2(field, axes=(0, 1), norm="forward")
    return {"imag_max": float(np.max(np.abs(spectrum.imag))),
            "imag_rms": float(np.sqrt(np.mean(spectrum.imag * spectrum.imag)))}


def normalized_even_leakage(field):
    even = 0.5 * (field + inversion(field))
    norm = float(np.sqrt(np.mean(field * field)))
    return float(np.sqrt(np.mean(even * even)) / norm) if norm else 0.0


def translation_tangent_even_leakage(field):
    n = field.shape[0]
    k = np.fft.fftfreq(n) * n
    spectrum = np.fft.fft2(field, axes=(0, 1), norm="forward")
    tangents = [np.fft.ifft2(1j * multiplier * spectrum, axes=(0, 1), norm="forward").real
                for multiplier in (k[:, None, None], k[None, :, None])]
    rows = []
    for tangent in tangents:
        rows.append(normalized_even_leakage(tangent))
    return rows


def validate_sidecar(metadata, expected_gain, expected_hash, measured, tolerance):
    if metadata.get("gain") != expected_gain or metadata.get("field_sha256") != expected_hash:
        raise ValueError("sidecar provenance mismatch")
    saved = np.asarray(metadata.get("metrics", {}).get("amplitudes_complex"), dtype=float)
    if saved.shape != (3, 2):
        raise ValueError("sidecar amplitude shape mismatch")
    saved_complex = saved[:, 0] + 1j * saved[:, 1]
    if not np.allclose(saved_complex, measured, rtol=0.0, atol=tolerance):
        raise ValueError("sidecar amplitude mismatch")


def sample_parameters():
    result = []
    for t in (-2.0, -1.0, 0.0, 1.0, 2.0, -1.5, -0.5, 0.5, 1.5):
        result.append({"t": t, "kind": "node" if t.is_integer() else "half",
                       "gain": float(np.interp(t, (-2.0, 2.0), (GAINS[0], GAINS[-1])))})
    return result


def amplitudes(h, field):
    return h.waves.conj() @ field.ravel() / field.size


def residual_metrics(residual):
    return {"max_abs": float(np.max(np.abs(residual))),
            "rms": float(np.sqrt(np.mean(residual * residual)))}


def lagrange_coefficients(nodes=(-2., -1., 0., 1., 2.)):
    result = []
    for i, node in enumerate(nodes):
        polynomial = np.array([1.0]); denominator = 1.0
        for j, other in enumerate(nodes):
            if i == j:
                continue
            polynomial = np.convolve(polynomial, np.array([-other, 1.0]))
            denominator *= node - other
        result.append(polynomial / denominator)
    return np.asarray(result)


def interpolate(fields, t):
    nodes = (-2., -1., 0., 1., 2.)
    values = np.zeros_like(fields[0])
    for i, node in enumerate(nodes):
        weight = 1.0
        for j, other in enumerate(nodes):
            if i != j:
                weight *= (t - other) / (node - other)
        values += weight * fields[i]
    return values


def resolve_segment_report(argument):
    candidate = Path(argument)
    if not candidate.is_absolute():
        candidate = Path.cwd() / candidate
    if candidate.exists():
        return candidate
    raise FileNotFoundError("segment report not found")


def load_inputs(root, segment_report, h, markers):
    report_path = resolve_segment_report(segment_report)
    if normalized_sha256(report_path) != SEGMENT_NORMALIZED_SHA256:
        raise ValueError("segment report normalized hash mismatch")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    fields = []
    metadata = []
    directory = Path(root) / "Figure38-125" / "midpoint_segment"
    pinned = report.get("end_a_trace", [])
    if len(pinned) != 5:
        raise ValueError("pinned report does not contain five ascending rows")
    for index, expected in enumerate(FIELD_HASHES):
        check_pause(markers)
        path = directory / f"ascending-{index:02d}.npy"
        verify_binary_hash(path, expected)
        field = np.load(path, allow_pickle=False)
        if field.shape != (N, N, M) or field.dtype != np.float64 or not np.isfinite(field).all():
            raise ValueError("invalid field shape, dtype, or finite values")
        sidecar = json.loads((directory / f"ascending-{index:02d}.json").read_text(encoding="utf-8"))
        if sidecar != pinned[index]:
            raise ValueError("sidecar does not equal pinned end_a_trace row")
        measured = amplitudes(h, field)
        validate_sidecar(sidecar, float(GAINS[index]), expected, measured, 1e-13)
        fields.append(field)
        metadata.append(sidecar)
    return report, fields, metadata, report_path


def run(args):
    markers = tuple(args.pause) + tuple(Path(args.root) / f'Figure38-{i}' / 'PAUSE' for i in (123,124,125))
    memory_guard("startup", STARTUP_FREE_MIB)
    check_pause(markers)
    data_root = Path(args.root).resolve()
    from bressloff_branch_angular import angular_hexagon
    from bressloff_oversample import Padded
    h = angular_hexagon(N, M)
    report, fields, metadata, segment_path = load_inputs(data_root, args.segment_report, h, markers)
    central = amplitudes(h, fields[2])
    p, q = float(np.angle(central[1])), float(np.angle(central[2]))
    shift = common_shift_from_phases(p, q)
    rows = []
    for index, (field, meta, gain) in enumerate(zip(fields, metadata, GAINS)):
        check_pause(markers); memory_guard("sample", RUNTIME_FREE_MIB)
        shifted = fourier_shift(field, shift)
        averaged = inversion_average(shifted)
        raw_residual = Padded(h, PAD, float(meta["gain"])).rhs(field)
        shifted_residual = Padded(h, PAD, float(meta["gain"])).rhs(shifted)
        averaged_residual = Padded(h, PAD, float(meta["gain"])).rhs(averaged)
        translated_raw_residual = fourier_shift(raw_residual, shift)
        commutator = shifted_residual - translated_raw_residual
        rows.append({"kind": "node", "t": float(index - 2), "index": index, "gain": float(gain), "field_sha256": FIELD_HASHES[index],
                     "phase": [float(np.angle(x)) for x in central] if index == 2 else
                              [float(np.angle(x)) for x in amplitudes(h, field)],
                     "parity_shifted": parity_metrics(shifted),
                     "parity_averaged": parity_metrics(averaged),
                     "retained_fft_shifted": verify_inversion_fft(shifted),
                     "translation_tangent_even_leakage": translation_tangent_even_leakage(shifted),
                     "residual_raw_3N": residual_metrics(raw_residual),
                     "residual_shifted_3N": residual_metrics(shifted_residual),
                     "residual_inversion_averaged_3N": residual_metrics(averaged_residual),
                     "translation_commutator_3N": residual_metrics(commutator)})
    half_rows = []
    for t in (-1.5, -0.5, 0.5, 1.5):
        check_pause(markers); memory_guard("half-step", RUNTIME_FREE_MIB)
        field = interpolate(fields, t)
        gain = float(np.interp(t, (-2., 2.), (GAINS[0], GAINS[-1])))
        shifted = fourier_shift(field, shift)
        op = Padded(h, PAD, gain)
        raw = op.rhs(field); shifted_residual = op.rhs(shifted)
        averaged = inversion_average(shifted); averaged_residual = op.rhs(averaged)
        half_rows.append({"kind": "half", "t": float(t), "gain": gain,
                          "residual_raw_3N": residual_metrics(raw),
                          "residual_shifted_3N": residual_metrics(shifted_residual),
                          "residual_inversion_averaged_3N": residual_metrics(averaged_residual),
                          "parity_shifted": parity_metrics(shifted),
                          "translation_tangent_even_leakage": translation_tangent_even_leakage(shifted),
                          "translation_commutator_3N": residual_metrics(shifted_residual - fourier_shift(raw, shift))})
    check_pause(markers)
    samples = sorted(rows + half_rows, key=lambda row: row["t"])
    output = {
        "format": "bressloff-midpoint-parity-v1",
        "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001",
        "implementation_status": "bounded finite-grid parity and translation-defect diagnostic",
        "public_claim_level": "finite sampled consistency only",
        "rights_status": "generated code and study data only",
        "stability_claim_allowed": False, "calibration_claim_allowed": False,
        "continuity_claim_allowed": False, "connection_claim_allowed": False,
        "existence_claim_allowed": False,
        "parameters": {"n": N, "m": M, "padded_grid": PAD, "threads": 1,
                       "shift_definition": "(arg(Y)+arg(Z),-arg(Y))",
                       "retained_indices": [[1, 0], [0, 1], [-1, -1]],
                       "startup_free_memory_mib": STARTUP_FREE_MIB,
                       "runtime_free_memory_mib": RUNTIME_FREE_MIB,
                       "process_peak_memory_mib": MAX_RSS_MIB},
        "inputs": {"segment_report": "reports/bressloff-midpoint-segment.json",
                   "segment_report_normalized_lf_sha256": SEGMENT_NORMALIZED_SHA256,
                   "ascending_field_hashes": list(FIELD_HASHES),
                   "field_shape": [N, N, M], "field_dtype": "float64"},
        "common_shift": {"p": p, "q": q, "shift": list(shift)},
        "ascending": rows, "half_steps": half_rows, "samples": samples,
        "claims": {"finite_grid_parity_only": True, "continuity": False,
                    "connection": False, "existence": False, "stability": False,
                    "calibration": False},
        "reproducible_cli": "python tools/bressloff_midpoint_parity.py --root . --segment-report reports/bressloff-midpoint-segment.json --out reports/bressloff-midpoint-parity.json"
    }
    check_pause(markers)
    memory_guard('report', RUNTIME_FREE_MIB)
    out = Path(args.out)
    if not out.is_absolute():
        out = Path.cwd() / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--segment-report", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--pause", nargs="+", default=[])
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
