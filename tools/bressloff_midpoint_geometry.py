#!/usr/bin/env python3
"""Low-memory geometry checks for the completed Figure 38 midpoint segment.

This is a measurement-only study.  It never solves, modifies inputs, or claims
continuity or stability.  The only inputs are the ten Figure38-125 midpoint
fields and their adjacent JSON metadata files.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Iterable

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np

LOW, HIGH = 0.01032, 0.012701731547346086
GAINS = np.linspace(LOW, HIGH, 5, dtype=np.float64)
SHAPE = (45, 45, 72)
MEMORY_START_MIB = 3600.0
MEMORY_KEEP_MIB = 3072.0
HASH_LEN = 64
SEGMENT_REPORT_LF_SHA256 = "dfa28ee750a58143253dba4c4c15b65a0782d21ccfe9172644fb61e6b7f39f99"


def available_memory_mib() -> float:
    if sys.platform == "win32":
        class State(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
                        ("total", ctypes.c_ulonglong), ("available", ctypes.c_ulonglong),
                        ("page_total", ctypes.c_ulonglong), ("page_available", ctypes.c_ulonglong),
                        ("virtual_total", ctypes.c_ulonglong), ("virtual_available", ctypes.c_ulonglong),
                        ("extended", ctypes.c_ulonglong)]
        state = State()
        state.length = ctypes.sizeof(State)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(state)):
            return state.available / (1024.0 * 1024.0)
    elif sys.platform.startswith("linux"):
        for line in Path("/proc/meminfo").read_text(encoding="ascii").splitlines():
            if line.startswith("MemAvailable:"):
                return float(line.split()[1]) / 1024.0
    raise RuntimeError("cannot determine available memory")


def memory_guard(minimum: float, label: str) -> float:
    value = available_memory_mib()
    if value < minimum:
        raise MemoryError(f"{label}: {value:.1f} MiB available, need {minimum:.1f} MiB")
    return float(value)


def check_pause(markers: Iterable[Path]) -> None:
    present = [str(p) for p in markers if p.exists()]
    if present:
        raise RuntimeError("pause marker present: " + ", ".join(present))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_lf_normalized(path: Path) -> str:
    data = path.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return hashlib.sha256(data).hexdigest()


def _finite_json(value: object, label: str) -> None:
    if isinstance(value, float) and not np.isfinite(value):
        raise ValueError(f"non-finite metadata value: {label}")


def load_metadata(field_path: Path) -> dict:
    meta_path = field_path.with_suffix(".json")
    if not meta_path.is_file():
        raise ValueError(f"missing metadata: {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    required = ("study_format", "field_sha256", "field_shape", "field_dtype", "gain")
    if any(key not in meta for key in required):
        raise ValueError(f"incomplete metadata: {meta_path}")
    if meta["study_format"] != "bressloff-midpoint-segment-v2":
        raise ValueError(f"unexpected study format: {meta_path}")
    if not isinstance(meta["field_sha256"], str) or len(meta["field_sha256"]) != HASH_LEN:
        raise ValueError(f"invalid metadata hash: {meta_path}")
    if list(meta["field_shape"]) != list(SHAPE) or meta["field_dtype"] != "float64":
        raise ValueError(f"invalid metadata shape/dtype: {meta_path}")
    _finite_json(float(meta["gain"]), "gain")
    return meta


def load_checked(path: Path, meta: dict) -> np.ndarray:
    actual = sha256(path)
    if actual != meta["field_sha256"]:
        raise ValueError(f"hash mismatch for {path.name}: {actual} != {meta['field_sha256']}")
    field = np.load(path, allow_pickle=False)
    if field.shape != SHAPE or field.dtype != np.float64 or not np.isfinite(field).all():
        raise ValueError(f"invalid array {path}: {field.shape}, {field.dtype}")
    return np.asarray(field, dtype=np.float64)


def bind_segment_report(path: Path, metadata: dict[str, dict]) -> dict:
    if not path.is_file():
        raise ValueError(f"missing segment report: {path}")
    actual_digest = sha256_lf_normalized(path)
    if actual_digest != SEGMENT_REPORT_LF_SHA256:
        raise ValueError(f"segment report LF-normalized digest mismatch: {actual_digest} != {SEGMENT_REPORT_LF_SHA256}")
    report = json.loads(path.read_text(encoding="utf-8"))
    if report.get("format") != "bressloff-midpoint-segment-v2":
        raise ValueError("segment report format mismatch")
    rows = {}
    for direction, key in (("ascending", "end_a_trace"), ("descending", "end_b_trace")):
        trace = report.get(key)
        if not isinstance(trace, list) or len(trace) != 5:
            raise ValueError(f"segment report lacks five rows: {key}")
        for row in trace:
            index = int(row.get("index", -1))
            if row.get("direction") != direction or index not in range(5):
                raise ValueError(f"segment report direction/index mismatch: {key}")
            rows[(direction, index)] = row
    if len(rows) != 10:
        raise ValueError("segment report does not bind ten distinct fields")
    for name, meta in metadata.items():
        direction = meta["direction"]
        index = int(meta["index"])
        row = rows.get((direction, index))
        if row is None or row.get("field_sha256") != meta["field_sha256"]:
            raise ValueError(f"segment report field hash mismatch: {name}")
        expected_gain = GAINS[index] if direction == "ascending" else GAINS[4 - index]
        if abs(float(row.get("gain", float("nan"))) - float(expected_gain)) > 1e-15:
            raise ValueError(f"segment report gain mismatch: {name}")
    return {"format": report["format"], "sha256_lf_normalized": SEGMENT_REPORT_LF_SHA256, "bound_fields": 10}


def _fft_shift(field: np.ndarray, shift: tuple[float, float]) -> np.ndarray:
    """Apply a periodic spatial translation through Fourier phases."""
    nx, ny = field.shape[:2]
    kx = np.fft.fftfreq(nx)[:, None, None]
    ky = np.fft.fftfreq(ny)[None, :, None]
    phase = np.exp(-2j * np.pi * (kx * shift[0] + ky * shift[1]))
    return np.fft.ifft2(np.fft.fft2(field, axes=(0, 1)) * phase, axes=(0, 1)).real


def _normalized_correlation(a: np.ndarray, b: np.ndarray) -> float:
    aa, bb = a.ravel(), b.ravel()
    aa = aa - aa.mean()
    bb = bb - bb.mean()
    den = np.linalg.norm(aa) * np.linalg.norm(bb)
    if den == 0:
        raise ValueError("zero-variance field cannot be aligned")
    return float(np.dot(aa, bb) / den)


def _phase_seed(field: np.ndarray, template: np.ndarray) -> tuple[float, float]:
    raise RuntimeError("legacy quantized phase seed is disabled")


def _integer_frequencies(n: int) -> np.ndarray:
    values = np.fft.fftfreq(n) * n
    return np.stack(np.meshgrid(values, values, indexing="ij"), axis=-1).reshape(-1, 2)


def _wrap_phase(theta: np.ndarray) -> np.ndarray:
    return (theta + np.pi) % (2.0 * np.pi) - np.pi


def _spectrum(field: np.ndarray) -> np.ndarray:
    return np.fft.fft2(field, axes=(0, 1), norm="ortho").reshape(-1, field.shape[2])


def align_to_template(field: np.ndarray, template: np.ndarray) -> tuple[np.ndarray, tuple[float, float], dict]:
    """Align with the specified exact phase-gradient Newton refinement."""
    n = field.shape[0]
    u, v = _spectrum(template), _spectrum(field)
    w = np.sum(np.conj(u) * v, axis=1)
    k = _integer_frequencies(n)
    # The FFT of w is the integer-cell correlation grid.  The minus sign is
    # intentional: aligned v is v*exp(i K theta), and theta is periodic.
    grid = np.fft.fft2(w.reshape(n, n), norm="ortho").real
    index = np.unravel_index(int(np.argmax(grid)), grid.shape)
    theta = _wrap_phase(-(2.0 * np.pi / n) * np.asarray(index, dtype=np.float64))
    initial_theta = theta.copy()
    previous = None
    converged = False
    gradient_norm = float("inf")
    step_norm = 0.0
    hessian_min = float("nan")
    for iteration in range(20):
        y = w * np.exp(1j * (k @ theta))
        correlation = float(y.real.sum())
        gradient = y.imag @ k
        hessian = (k.T * y.real) @ k
        eigenvalues = np.linalg.eigvalsh(hessian)
        hessian_min = float(eigenvalues[0])
        if not np.isfinite(hessian_min) or hessian_min <= 0.0:
            raise ArithmeticError("phase Newton Hessian is not positive definite")
        gradient_norm = float(np.linalg.norm(gradient))
        if gradient_norm <= 1e-12 * max(1.0, abs(correlation)):
            converged = True
            break
        step = np.linalg.solve(hessian, gradient)
        step_norm = float(np.linalg.norm(step))
        theta_next = _wrap_phase(theta - step)
        next_y = w * np.exp(1j * (k @ theta_next))
        next_correlation = float(next_y.real.sum())
        if next_correlation < correlation - 1e-10 * max(1.0, abs(correlation)):
            raise ArithmeticError("phase Newton sign or local maximum check failed")
        theta = theta_next
        if step_norm <= 1e-13 and gradient_norm <= 1e-11 * max(1.0, abs(correlation)):
            converged = True
            break
        previous = correlation
    if not converged:
        raise ArithmeticError(f"phase Newton did not converge: gradient={gradient_norm:g}, step={step_norm:g}")
    y = w * np.exp(1j * (k @ theta))
    aligned_spectrum = v * np.exp(1j * (k @ theta))[:, None]
    aligned = np.fft.ifft2(aligned_spectrum.reshape(n, n, field.shape[2]), axes=(0, 1), norm="ortho").real
    shift = tuple(float(x * n / (2.0 * np.pi)) for x in theta)
    scale = float(np.dot(aligned.ravel(), template.ravel()) / max(np.dot(aligned.ravel(), aligned.ravel()), np.finfo(float).tiny))
    error = float(np.linalg.norm(aligned - scale * template) / max(np.linalg.norm(scale * template), np.finfo(float).tiny))
    return aligned, shift, {"method": "orthonormal_fft_phase_gradient_newton", "initial_index": [int(index[0]), int(index[1])], "initial_theta": [float(x) for x in initial_theta], "theta": [float(x) for x in theta], "iterations": iteration + 1, "gradient_norm": gradient_norm, "step_norm": step_norm, "hessian_min_eigenvalue": hessian_min, "correlation": float(y.real.sum()), "scale": scale, "aligned_relative_error": error}


def _spatial_tangent(field: np.ndarray, axis: int) -> np.ndarray:
    """Periodic translation tangent using the exact Fourier derivative."""
    n = field.shape[axis]
    freq = np.fft.fftfreq(n) * 2.0 * np.pi
    shape = [1] * field.ndim
    shape[axis] = n
    multiplier = (1j * freq.reshape(shape))
    return np.fft.ifft(np.fft.fft(field, axis=axis) * multiplier, axis=axis).real


def project_translation_gauge(vector: np.ndarray, template: np.ndarray) -> tuple[np.ndarray, dict]:
    tx, ty = _spatial_tangent(template, 0), _spatial_tangent(template, 1)
    basis = np.stack((tx.ravel(), ty.ravel()), axis=1)
    q, _ = np.linalg.qr(basis, mode="reduced")
    projected = vector.ravel() - q @ (q.T @ vector.ravel())
    return projected.reshape(vector.shape), {"translation_projection_norm": float(np.linalg.norm(q.T @ vector.ravel()))}


def remove_scalar_growth(vector: np.ndarray, state: np.ndarray) -> np.ndarray:
    flat, base = vector.ravel(), state.ravel()
    return (flat - base * (np.dot(base, flat) / np.dot(base, base))).reshape(vector.shape)


def vector_metrics(left: np.ndarray, right: np.ndarray) -> dict:
    a, b = left.ravel(), right.ravel()
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    cosine = float(np.dot(a, b) / max(na * nb, np.finfo(float).tiny))
    cosine = float(np.clip(cosine, -1.0, 1.0))
    return {"norm_left": float(na), "norm_right": float(nb),
            "cosine": cosine, "angle_degrees": float(np.degrees(np.arccos(cosine))),
            "relative_difference": float(np.linalg.norm(a - b) / max(na, nb, np.finfo(float).tiny))}


def _secants(fields: list[np.ndarray], gains: np.ndarray, template: np.ndarray) -> list[dict]:
    out = []
    for i in range(len(gains) - 1):
        raw = (fields[i + 1] - fields[i]) / (gains[i + 1] - gains[i])
        gauged, projection = project_translation_gauge(raw, template)
        shaped = remove_scalar_growth(gauged, (fields[i + 1] + fields[i]) / 2.0)
        norm = float(np.linalg.norm(gauged))
        unit = gauged / max(norm, np.finfo(float).tiny)
        out.append({"from_index": i, "to_index": i + 1, "delta_gain": float(gains[i + 1] - gains[i]),
                    "raw_norm": float(np.linalg.norm(raw)), "gauge": projection,
                    "shape_only_norm": float(np.linalg.norm(shaped)), "normalized_norm": float(np.linalg.norm(unit)),
                    "vector": gauged, "unit_vector": unit})
    return out


def _turning_angles(secants: list[dict]) -> list[dict]:
    result = []
    for i in range(len(secants) - 1):
        result.append({"at_index": i + 1, **vector_metrics(secants[i]["vector"], secants[i + 1]["vector"])})
    return result


def analyze(fields: dict[str, list[np.ndarray]], gains: np.ndarray, metadata: dict) -> dict:
    central = fields["ascending"][2]
    aligned, shifts, checks = {"ascending": [], "descending": []}, {"ascending": [], "descending": []}, {"ascending": [], "descending": []}
    for direction in ("ascending", "descending"):
        for field in fields[direction]:
            value, shift, check = align_to_template(field, central)
            aligned[direction].append(value)
            shifts[direction].append(shift)
            checks[direction].append(check)
    asc = _secants(aligned["ascending"], gains, central)
    desc = _secants(list(reversed(aligned["descending"])), gains, central)
    tangent_agreement = []
    for a, b in zip(asc, desc):
        tangent_agreement.append({"from_index": a["from_index"], "to_index": a["to_index"],
                                  **vector_metrics(a["unit_vector"], b["unit_vector"]),
                                  "shape_only_norm_ascending": a["shape_only_norm"],
                                  "shape_only_norm_descending": b["shape_only_norm"]})
    center_fine = []
    center_coarse = []
    for secants, name in ((asc, "ascending"), (desc, "descending")):
        fine = (aligned[name][3] - aligned[name][1]) / (gains[3] - gains[1])
        coarse = (aligned[name][4] - aligned[name][0]) / (gains[4] - gains[0])
        fine, _ = project_translation_gauge(fine, central)
        coarse, _ = project_translation_gauge(coarse, central)
        center_fine.append({"direction": name, **vector_metrics(fine, coarse), "fine_delta_gain": float(gains[3] - gains[1]), "coarse_delta_gain": float(gains[4] - gains[0])})
        fine_shape = remove_scalar_growth(fine, aligned[name][2])
        coarse_shape = remove_scalar_growth(coarse, aligned[name][2])
        center_coarse.append({"direction": name, "fine_shape_only_norm": float(np.linalg.norm(fine_shape)), "coarse_shape_only_norm": float(np.linalg.norm(coarse_shape)), "fine_shape_only_fraction": float(np.linalg.norm(fine_shape) / max(np.linalg.norm(fine), np.finfo(float).tiny)), "coarse_shape_only_fraction": float(np.linalg.norm(coarse_shape) / max(np.linalg.norm(coarse), np.finfo(float).tiny))})
    paired_field_agreement = []
    for index, (left, right) in enumerate(zip(aligned["ascending"], reversed(aligned["descending"]))):
        raw_error = float(np.linalg.norm(left - right) / max(np.linalg.norm(left), np.finfo(float).tiny))
        scale = float(np.dot(left.ravel(), right.ravel()) / max(np.dot(right.ravel(), right.ravel()), np.finfo(float).tiny))
        scaled_error = float(np.linalg.norm(left - scale * right) / max(np.linalg.norm(left), np.finfo(float).tiny))
        paired_field_agreement.append({"index": index, "gain": float(gains[index]), "relative_l2": raw_error, "scale": scale, "scale_adjusted_relative_l2": scaled_error})
    return {
        "alignment": {d: [{"index": i, "gain": float(gains[i]), "shift": list(shifts[d][i]), **checks[d][i]} for i in range(5)] for d in ("ascending", "descending")},
        "one_sided_secants_oriented_increasing_gain": {"ascending": [{k: v for k, v in row.items() if k not in ("vector", "unit_vector")} for row in asc], "descending": [{k: v for k, v in row.items() if k not in ("vector", "unit_vector")} for row in desc]},
        "normalized_secant_agreement": [{"from_index": a["from_index"], "to_index": a["to_index"], **vector_metrics(a["unit_vector"], b["unit_vector"])} for a, b in zip(asc, desc)],
        "paired_aligned_field_agreement": paired_field_agreement,
        "adjacent_turning_angles": {"ascending": _turning_angles(asc), "descending": _turning_angles(desc)},
        "tangent_agreement": tangent_agreement,
        "center_finite_difference_step_sensitivity": center_fine,
        "center_shape_step_sensitivity": center_coarse,
        "template": "ascending-02 only; no unaligned central-field averaging",
        "ordering": {"ascending": "increasing gain", "descending": "reversed before derivatives and comparisons"},
        "interpretation": {"shape_change": "scalar growth removed after translation gauge", "tangent_dependence": "ascending and descending tangents are built from the same five agreeing samples and are therefore not independent evidence", "claims": ["finite sampled geometry only", "no continuity claim", "no stability claim", "no solve performed"]},
        "input_metadata": metadata,
    }


def run(args: argparse.Namespace) -> dict:
    memory_guard(MEMORY_START_MIB, "pre-array startup")
    root = Path(args.study_root).resolve()
    pause = []
    for marker in args.pause:
        if marker.is_absolute():
            pause.append(marker)
        elif marker.parts and marker.parts[0] in {"Figure38-123", "Figure38-124", "Figure38-125"}:
            pause.append(root / marker)
        else:
            pause.append(marker.resolve())
    check_pause(pause)
    folder = root / "Figure38-125" / "midpoint_segment"
    if not folder.is_dir():
        raise ValueError(f"missing study folder: {folder}")
    expected_names = {f"{d}-{i:02d}.npy" for d in ("ascending", "descending") for i in range(5)}
    actual_names = {p.name for p in folder.glob("*.npy")}
    # source-e0 is an existing sibling checkpoint; it is deliberately not read.
    unexpected = actual_names - expected_names - {"source-e0.npy"}
    if not expected_names.issubset(actual_names) or unexpected:
        raise ValueError(f"expected ten midpoint arrays (source-e0 may be present), found {sorted(actual_names)}")
    fields, metadata, paths = {"ascending": [], "descending": []}, {}, []
    for direction in ("ascending", "descending"):
        for index in range(5):
            check_pause(pause)
            path = folder / f"{direction}-{index:02d}.npy"
            meta = load_metadata(path)
            expected_gain = GAINS[index] if direction == "ascending" else GAINS[4 - index]
            if abs(float(meta["gain"]) - float(expected_gain)) > 1e-15:
                raise ValueError(f"gain mismatch: {path.name}")
            if meta.get("direction") != direction or int(meta.get("index", -1)) != index:
                raise ValueError(f"direction/index mismatch: {path.name}")
            metadata[path.name] = meta
            paths.append((direction, path, meta))
    segment_binding = bind_segment_report(args.segment_report.resolve(), metadata)
    for direction, path, meta in paths:
        check_pause(pause)
        fields[direction].append(load_checked(path, meta))
        if memory_guard(MEMORY_KEEP_MIB, "array-load boundary") < MEMORY_KEEP_MIB:
            raise MemoryError("memory floor failed")
    check_pause(pause)
    report = {"format": "bressloff-midpoint-geometry-v2", "model_family": "bressloff_orientation_hypercolumn", "source_key": "bressloff-2001", "implementation_status": "post-hoc finite sampled tangent geometry", "public_claim_level": "finite sampled geometry only", "rights_status": "generated code and study data only", "stability_claim_allowed": False, "calibration_claim_allowed": False, "continuity_claim_allowed": False, "solve_performed": False, "parameters": {"shape": list(SHAPE), "gains": [float(x) for x in GAINS], "threads": 1, "memory_start_gate_mib": MEMORY_START_MIB, "memory_floor_mib": MEMORY_KEEP_MIB, "phase_newton_gradient_tolerance": 1e-12}, "study_input": "Figure38-125/midpoint_segment/{ascending,descending}-00..04.npy plus adjacent metadata", "segment_report": segment_binding, "analysis": analyze(fields, GAINS, metadata), "reproducible_cli": "python tools/bressloff_midpoint_geometry.py --study-root <study-root> --segment-report reports/bressloff-midpoint-segment.json --out reports/bressloff-midpoint-geometry.json"}
    out = Path(args.out)
    if not out.is_absolute(): out = Path.cwd() / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-root", type=Path, required=True)
    parser.add_argument("--segment-report", type=Path, default=Path("reports/bressloff-midpoint-segment.json"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pause", type=Path, nargs=3, default=[Path("Figure38-123/PAUSE"), Path("Figure38-124/PAUSE"), Path("Figure38-125/PAUSE")])
    args = parser.parse_args()
    print(json.dumps({"format": "bressloff-midpoint-geometry-v2", "claims": run(args)["analysis"]["interpretation"]["claims"]}, indent=2))


if __name__ == "__main__":
    main()
