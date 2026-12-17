"""Bounded stationary-field Fourier shell diagnostics; no production solve."""
import argparse
import ctypes
import hashlib
import json
import math
import os
import sys
import time
from ctypes import wintypes
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""): h.update(block)
    return h.hexdigest()


def normalized_lf_sha256(path):
    data = Path(path).read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return hashlib.sha256(data).hexdigest()


def _close(mm):
    try:
        mm._mmap.close()
    except (AttributeError, BufferError):
        pass


def _pause(pause_paths):
    for path in pause_paths:
        if Path(path).exists():
            raise RuntimeError(f"PAUSE sentinel present: {path}")


def _memory():
    if os.name == "nt":
        class Status(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("memory_load", ctypes.c_ulong),
                        ("total", ctypes.c_ulonglong), ("available", ctypes.c_ulonglong),
                        ("total_page", ctypes.c_ulonglong), ("available_page", ctypes.c_ulonglong),
                        ("total_virtual", ctypes.c_ulonglong), ("available_virtual", ctypes.c_ulonglong),
                        ("available_extended", ctypes.c_ulonglong)]
        s = Status(); s.length = ctypes.sizeof(Status)
        # PROCESS_MEMORY_COUNTERS_EX starts with the fields below.
        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("page_fault", wintypes.DWORD),
                        ("peak_working_set", ctypes.c_size_t), ("working_set", ctypes.c_size_t),
                        ("quota_peak_paged", ctypes.c_size_t), ("quota_paged", ctypes.c_size_t),
                        ("quota_peak_nonpaged", ctypes.c_size_t), ("quota_nonpaged", ctypes.c_size_t),
                        ("pagefile", ctypes.c_size_t), ("peak_pagefile", ctypes.c_size_t),
                        ("private_usage", ctypes.c_size_t)]
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        c = Counters(); c.cb = ctypes.sizeof(Counters)
        if not kernel.GlobalMemoryStatusEx(ctypes.byref(s)) or not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(c), c.cb):
            raise RuntimeError("Windows memory API failed")
        return int(s.available), int(c.peak_working_set)
    if sys.platform.startswith("linux"):
        available = None; peak = None
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"): available = int(line.split()[1]) * 1024
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"): peak = int(line.split()[1]) * 1024
        if available is None or peak is None: raise RuntimeError("Linux memory API unavailable")
        return available, peak
    raise RuntimeError("unsupported platform: no fail-safe memory API")


def guard(pause_paths, deadline, minimum_free, maximum_working_set):
    _pause(pause_paths)
    if time.monotonic() > deadline: raise RuntimeError("150-second numerical deadline exceeded")
    free, working = _memory()
    if free < minimum_free: raise RuntimeError("free-RAM guard")
    if working > maximum_working_set: raise RuntimeError("working-set guard")


def _header(path):
    mm = np.load(path, mmap_mode="r")
    try: return tuple(mm.shape), mm.dtype
    finally: _close(mm)


def plane_fft(path, angle, pause_paths, deadline, minimum_free, maximum_working_set):
    """Open exactly one read-only mmap, copy exactly one plane, close it, FFT."""
    guard(pause_paths, deadline, minimum_free, maximum_working_set)
    mm = np.load(path, mmap_mode="r")
    try:
        # copy=True is essential: for a singleton angle, ascontiguousarray can
        # otherwise return a view whose base still aliases the mmap.
        plane = np.array(mm[:, :, angle], copy=True, order="C")
    finally:
        _close(mm)
        del mm
    guard(pause_paths, deadline, minimum_free, maximum_working_set)
    if plane.ndim != 2 or not np.isfinite(plane).all():
        raise ValueError(f"non-finite field plane: {path} angle {angle}")
    return np.fft.fftshift(np.fft.fft2(plane, norm="forward"))


def crop_center(frequency, n):
    if n % 2 == 0 or frequency.shape[0] != frequency.shape[1] or n > frequency.shape[0]:
        raise ValueError("center crop requires an odd square target no larger than source")
    start = (frequency.shape[0] - n) // 2
    return frequency[start:start+n, start:start+n]


def _add_pair(stats, name, old_f, new_f, old_n):
    common = crop_center(new_f, old_n) - old_f
    shell = new_f.copy()
    start = (new_f.shape[0] - old_n) // 2
    shell[start:start+old_n, start:start+old_n] = 0
    common2 = float(np.sum(np.abs(common)**2, dtype=np.float64))
    shell2 = float(np.sum(np.abs(shell)**2, dtype=np.float64))
    stats[name]["common_drift_squared"] += common2
    stats[name]["added_shell_squared"] += shell2
    stats[name]["wide_drift_squared"] += common2 + shell2
    stats[name]["finer_field_squared"] += float(np.sum(np.abs(new_f)**2, dtype=np.float64))


def stream_statistics(paths, pause_paths=(), deadline=None, minimum_free=4*1024**3,
                      iteration_free=3.25*1024**3, maximum_working_set=350*1024**2):
    """Stream all pair and 423-band projection scalars in one angle loop."""
    deadline = time.monotonic() + 150 if deadline is None else deadline
    headers = [_header(p) for p in paths]
    if [h[0] for h in headers] != [(423,423,96), (459,459,96), (495,495,96)]: raise ValueError("expected M96 odd-grid shapes")
    if any(h[1] != np.float64 for h in headers): raise ValueError("field dtype")
    guard(pause_paths, deadline, minimum_free, maximum_working_set)
    stats = {name:{"common_drift_squared":0.0,"added_shell_squared":0.0,"wide_drift_squared":0.0,"finer_field_squared":0.0}
             for name in ("423_to_459","459_to_495","423_to_495")}
    n1 = n2 = nw = inner = cancel = 0.0
    for angle in range(96):
        guard(pause_paths, deadline, iteration_free, maximum_working_set)
        f0 = plane_fft(paths[0], angle, pause_paths, deadline, iteration_free, maximum_working_set)
        f1 = plane_fft(paths[1], angle, pause_paths, deadline, iteration_free, maximum_working_set)
        f2 = plane_fft(paths[2], angle, pause_paths, deadline, iteration_free, maximum_working_set)
        _add_pair(stats, "423_to_459", f0, f1, 423)
        _add_pair(stats, "459_to_495", f1, f2, 459)
        _add_pair(stats, "423_to_495", f0, f2, 423)
        d1 = crop_center(f1, 423) - f0
        d2 = crop_center(f2, 423) - crop_center(f1, 423)
        dw = crop_center(f2, 423) - f0
        n1 += float(np.sum(np.abs(d1)**2))
        n2 += float(np.sum(np.abs(d2)**2))
        nw += float(np.sum(np.abs(dw)**2))
        inner += float(np.real(np.vdot(d1, d2)))
        cancel += float(np.sum(np.abs(d1 + d2 - dw)**2))
        del f0, f1, f2, d1, d2, dw
    for value in stats.values():
        value["common_drift_norm"] = value["common_drift_squared"] ** .5
        value["added_shell_norm"] = value["added_shell_squared"] ** .5
        value["wide_drift_norm"] = value["wide_drift_squared"] ** .5
        value["finer_field_norm"] = value["finer_field_squared"] ** .5
        value["relative_to_finer"] = value["wide_drift_norm"] / value["finer_field_norm"] if value["finer_field_norm"] else None
        value["shell_fraction_of_drift"] = value["added_shell_squared"] / value["wide_drift_squared"] if value["wide_drift_squared"] else 0.0
    if min(n1, n2, nw) <= 0:
        raise ValueError("degenerate stationary-field increments")
    cosine = inner / math.sqrt(n1 * n2)
    if abs(cosine) > 1 + 1e-12 or cancel > 1e-20 * nw:
        raise ArithmeticError("inconsistent common-band geometry")
    projection = {
        "inner_product": inner,
        "angle_cosine": cosine,
        "angle_degrees": math.degrees(math.acos(max(-1., min(1., cosine)))),
        "ratio_norm_b_over_a": math.sqrt(n2 / n1),
        "first_423_band_squared": n1,
        "second_423_band_squared": n2,
        "wide_423_band_squared": nw,
        "cancellation_check": {"sum_vs_wide_relative_error": math.sqrt(cancel / nw)},
    }
    return {"pairs": stats, "successive_projection": projection}


def verify_report_digests(reports):
    expected = (
        "52b13e3e86d3a9ef948c204c02c2abc7de63d75c6a0fc9d51d187c4712b8ce67",
        "d072a8bfb3ed24b994dc6f53a1f300ae9e5ec9a0d3a6d08c70fd4f1c2f210e6a",
        "86be949d28ee91a9dbbdcd846c6e786532828d090ed351651a3d7fcaeef65384",
    )
    if tuple(normalized_lf_sha256(p) for p in reports) != expected:
        raise ValueError("source report digest mismatch")



def verify_relative_changes(result, reports):
    for i, (n, m) in enumerate(((423, 459), (459, 495)), 1):
        observed = result["pairs"][f"{n}_to_{m}"]["relative_to_finer"]
        expected = reports[i][f"relative_l2_to_n{n}"]
        if observed is None or not np.isfinite(observed) or abs(observed - expected) > 1e-13:
            raise ValueError(f"{n} to {m} drift inconsistent with stationary report")



def validate_reports(reports, paths, controls=(None,None,None)):
    report_lf_sha256 = [normalized_lf_sha256(p) for p in reports]
    parsed = []
    for p in reports:
        with open(p, "r", encoding="utf-8", newline="") as handle:
            parsed.append(json.load(handle))
    reference_controls = controls if controls[0] is not None else tuple(parsed[0].get(k) for k in ("q", "mu", "bias"))
    for i, (r, path, n) in enumerate(zip(parsed, paths, (423,459,495))):
        if r.get("n") != n or r.get("m") != 96: raise ValueError("report dimensions")
        got = (r.get("q"),r.get("mu"),r.get("bias"))
        if any(x is None or x != y for x,y in zip(got, reference_controls)): raise ValueError("exact controls")
        if r.get("output_sha256") != sha256(path): raise ValueError("output SHA")
        expected = (7.0039558871e-5, 5.7650982773e-5)[i-1] if i in (1,2) else None
        key = ("relative_l2_to_n423", "relative_l2_to_n459")[i-1] if i in (1,2) else None
        if expected is not None and (not np.isfinite(r.get(key, np.nan)) or abs(r[key]-expected) > 1e-13): raise ValueError(f"{key} denominator control")
        for key in ("fresh_map_validation","fine_residual_diagnostic"):
            if not np.isfinite(r.get(key,{}).get("max",np.inf)) or r[key]["max"] > 1e-12: raise ValueError(f"{key} gate")
    for i in (1,2):
        if parsed[i].get("input_sha256") != parsed[i-1].get("output_sha256"): raise ValueError("input SHA chain")
    return parsed, report_lf_sha256


def decompose_fourier(old, new, n_old):
    """Small-array test helper, not used by the bounded production path."""
    fo = np.fft.fftshift(np.fft.fft2(old, norm="forward"))
    fn = np.fft.fftshift(np.fft.fft2(new, norm="forward"))
    common = crop_center(fn, n_old) - fo
    stats = {"sample": dict.fromkeys(("common_drift_squared", "added_shell_squared",
                                      "wide_drift_squared", "finer_field_squared"), 0.0)}
    _add_pair(stats, "sample", fo, fn, n_old)
    row = stats["sample"]
    row["common_drift_norm"] = math.sqrt(row["common_drift_squared"])
    row["added_shell_norm"] = math.sqrt(row["added_shell_squared"])
    row["common_drift_signed_energy"] = float(np.real(np.vdot(fo, common)))
    return row


def _arguments(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--reports", type=Path, default=Path("reports"))
    ap.add_argument("--field-423", required=True)
    ap.add_argument("--field-459", required=True)
    ap.add_argument("--field-495", required=True)
    ap.add_argument("--out", default="reports/bressloff-spatial-field-shell.json")
    ap.add_argument("--pause", action="append", default=[])
    return ap.parse_args(argv)


def _result_metadata(result, reports, report_lf_sha256):
    result.update({
        "format": "bressloff-spatial-field-shell-v1",
        "model_family": reports[0]["model_family"],
        "source_key": reports[0]["source_key"],
        "implementation_status": "stationary field Fourier shell diagnostic",
        "public_claim_level": "conditional numerical diagnostic",
        "rights_status": "generated summary metrics only",
        "calibration_claim_allowed": False,
        "stability_claim_allowed": False,
        "stationary_solve_performed": False,
        "continuum_claim_allowed": False,
        "field_sha256": [r["output_sha256"] for r in reports],
        "controls": {"m": 96, "q": reports[0]["q"], "mu": reports[0]["mu"], "bias": reports[0]["bias"]},
        "report_lf_sha256": report_lf_sha256,
        "method": {
            "fft": "fft2 norm=forward, fftshift, centered odd crop",
            "energy": "Parseval sum of squared forward coefficients over space and orientations",
            "relative_denominator": "norm of the corrected finer field in the same Fourier coordinates",
            "guards": {"free_start_gib": 4, "free_iteration_gib": 3.25, "working_set_mib": 350, "deadline_seconds": 150},
        },
        "false_claims": {"not_eigenvectors": True, "not_continuum": True, "not_power_law": True,
                         "not_stability": True, "not_calibration": True, "not_forecast": True},
        "reproducible_cli": "python tools/bressloff_spatial_field_shell.py --root . --reports reports --field-423 Figure38-120/spatial_423/m96-423.npy --field-459 Figure38-122/spatial_459/m96-459.npy --field-495 Figure38-124/spatial_495/m96-495.npy --out reports/bressloff-spatial-field-shell.json",
    })
    return result


def main(argv=None):
    args = _arguments(argv)
    root = args.root.resolve()
    paths = [(root / Path(value)).resolve() for value in (args.field_423, args.field_459, args.field_495)]
    report_dir = args.reports.resolve()
    report_paths = [report_dir / f"bressloff-spatial-{n}.json" for n in (423, 459, 495)]
    pause_paths = [(root / Path(value)).resolve() for value in args.pause] or [
        root / "Figure38-123" / "PAUSE", root / "Figure38-124" / "PAUSE", root / "Figure38-125" / "PAUSE"
    ]
    _pause(pause_paths)
    deadline = time.monotonic() + 150
    verify_report_digests(report_paths)
    guard(pause_paths, deadline, 4*1024**3, 350*1024**2)
    parsed, report_lf_sha256 = validate_reports(report_paths, paths)
    result = stream_statistics(paths, pause_paths, deadline)
    verify_relative_changes(result, parsed)
    guard(pause_paths, deadline, 3.25*1024**3, 350*1024**2)
    result = _result_metadata(result, parsed, report_lf_sha256)
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
if __name__ == "__main__": main()
