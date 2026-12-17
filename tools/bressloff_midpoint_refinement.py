"""Bounded Figure 38 midpoint angular/spatial refinement."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np
from scipy.optimize import minimize
from scipy.signal import resample

GAIN = 0.01032
BASE_N, BASE_M = 45, 72
SOURCE_SHA256 = "013ccb60008f768dbb519749cfd1f6fd279e258b45177514ff0f3a51bebb66c3"
CASES = ({"id": "angular", "n": 45, "m": 96, "changed": "angular resolution only"},
         {"id": "spatial", "n": 63, "m": 72, "changed": "retained spatial width only"})
MAX_NEWTON = 12
RSS_LIMIT = int(1.35 * 1024**3)
FREE_LIMIT = 5.0 * 1024**3
STANDARD_METADATA = {"model_family": "bressloff_orientation_hypercolumn",
                     "source_key": "bressloff-2001",
                     "implementation_status": "measured finite-grid refinement",
                     "public_claim_level": "finite-grid diagnostic; no branch-connection inference",
                     "rights_status": "generated summary metrics only"}
CLAIM_FLAGS = {"calibration_claim_allowed": False, "stability_claim_allowed": False}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_pause(paths):
    found = [str(Path(p)) for p in paths if Path(p).exists()]
    if found:
        raise RuntimeError("pause marker present: " + ", ".join(found))


def memory_guard():
    if sys.platform.startswith('linux'):
        lines = Path('/proc/meminfo').read_text().splitlines()
        free = next(int(line.split()[1]) * 1024 for line in lines if line.startswith('MemAvailable:'))
        if free < FREE_LIMIT:
            raise MemoryError('available RAM below 5 GiB')
        return
    try:
        import psutil
        free = float(psutil.virtual_memory().available)
        rss = float(psutil.Process().memory_info().rss)
    except ImportError:
        if sys.platform != 'win32':
            raise RuntimeError('install psutil for memory checks on this platform')
        import ctypes
        class State(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("memory_load", ctypes.c_ulong),
                        ("total", ctypes.c_ulonglong), ("avail", ctypes.c_ulonglong),
                        ("total_page", ctypes.c_ulonglong), ("avail_page", ctypes.c_ulonglong),
                        ("total_virtual", ctypes.c_ulonglong), ("avail_virtual", ctypes.c_ulonglong),
                        ("avail_extended", ctypes.c_ulonglong)]
        state = State(); state.length = ctypes.sizeof(State)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(state)):
            raise RuntimeError("unable to query free memory")
        free, rss = float(state.avail), 0.0
    if free < FREE_LIMIT:
        raise MemoryError(f"free memory guard: {free / 2**30:.2f} GiB < 5.0 GiB")
    if rss > RSS_LIMIT:
        raise MemoryError(f"RSS guard: {rss / 2**30:.2f} GiB > 1.35 GiB")
    return None


def angular_operator(repo_root, n, m):
    sys.path.insert(0, str(Path(repo_root) / "tools"))
    from bressloff_branch_angular import angular_hexagon
    return angular_hexagon(n, m)


def transfer_seed(source, n, m):
    result = source
    if m != BASE_M:
        result = resample(result, m, axis=2)
    if n != BASE_N:
        result = resample(result, n, axis=0)
        result = resample(result, n, axis=1)
    return np.asarray(result, dtype=np.float64)


def triad(h, field, odd):
    amps = odd.amplitudes(h, field)
    return {"amplitudes_complex": [[float(x.real), float(x.imag)] for x in amps],
            "amplitude_magnitudes": [float(abs(x)) for x in amps],
            "invariant_phase": float(np.angle(np.prod(amps)))}


def residuals(h, field, padded, independent_rhs):
    result = {"rms": float(np.sqrt(np.mean(field * field)))}
    for factor in (3, 5, 7):
        op = padded(h, factor * h.n, GAIN)
        result[f"residual_{factor}n"] = float(np.max(np.abs(op.rhs(field))))
        result[f"independent_residual_{factor}n"] = float(
            np.max(np.abs(independent_rhs(op, field))))
    return result


def translate_fourier(field, dx, dy):
    n = field.shape[0]
    fx = np.fft.fftfreq(n)[:, None]
    fy = np.fft.fftfreq(n)[None, :]
    phase = np.exp(-2j * np.pi * (fx * dx + fy * dy))[:, :, None]
    return np.fft.ifft2(np.fft.fft2(field, axes=(0, 1)) * phase, axes=(0, 1)).real


def direct_translation(reference, target):
    scale = max(float(np.linalg.norm(target.ravel())), 1.0)
    def objective(x):
        return float(np.linalg.norm((translate_fourier(reference, x[0], x[1]) - target).ravel()) / scale)
    result = minimize(objective, [0.0, 0.0], method="Nelder-Mead",
                      options={"xatol": 1e-8, "fatol": 1e-12, "maxiter": 160})
    aligned = translate_fourier(reference, result.x[0], result.x[1])
    return {"dx": float(result.x[0]), "dy": float(result.x[1]),
            "objective": float(result.fun), "success": bool(result.success)}, aligned


def relative_correction_l2(reference, fine, translation):
    """Correction distance after Fourier-phase translation; finer field is denominator."""
    aligned = translate_fourier(reference, translation["dx"], translation["dy"])
    denominator = float(np.linalg.norm(fine.ravel()))
    return float(np.linalg.norm((fine - aligned).ravel()) / denominator) if denominator else None


def accepted_array(path, field):
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        np.save(stream, field, allow_pickle=False)
    digest = sha256(path)
    check = np.load(path, mmap_mode="r", allow_pickle=False)
    if tuple(check.shape) != tuple(field.shape) or check.dtype != np.dtype("float64"):
        raise ValueError("accepted array verification failed")
    return {"path": path.name, "sha256": digest, "shape": list(check.shape),
            "dtype": str(check.dtype)}


def source_field(study_root, source_report):
    report_path = Path(source_report)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    field_path = Path(study_root) / "midpoint_extension" / "unaligned-24.npy"
    digest = sha256(field_path)
    if report.get("format") != "bressloff-midpoint-extension-v1":
        raise ValueError("source report format mismatch")
    if report.get("gain") != GAIN or report.get("grid") != {"spatial": BASE_N, "orientations": BASE_M}:
        raise ValueError("source report parameter mismatch")
    if report.get("result", {}).get("tight_acceptance") is not True:
        raise ValueError("unverified source solution")
    if digest != SOURCE_SHA256 or report.get("field_output", {}).get("sha256") != SOURCE_SHA256:
        raise ValueError("source hash does not match report and verified midpoint")
    field = np.load(field_path, allow_pickle=False)
    if field.shape != (BASE_N, BASE_N, BASE_M) or field.dtype != np.dtype("float64"):
        raise ValueError("source shape/dtype mismatch")
    if not np.isfinite(field).all():
        raise ValueError("source contains non-finite values")
    return field, {"path": "midpoint_extension/unaligned-24.npy", "sha256": digest,
                   "shape": list(field.shape), "dtype": str(field.dtype)}


def acceptance_checks(result, field, metric):
    names = tuple(f"{kind}_{factor}n" for factor in (3, 5, 7)
                  for kind in ("residual", "independent_residual"))
    finite = bool(np.isfinite(field).all() and all(np.isfinite(metric[name]) for name in names))
    residuals_ok = bool(all(metric[name] < 1.0e-13 for name in names))
    gauge = result.get("translation_gauge_residual")
    gauge_ok = gauge is not None and np.isfinite(gauge) and float(gauge) < 1.0e-13
    translation_ok = bool(metric["translation"]["success"])
    return {"finite": finite, "residuals_lt_1e-13": residuals_ok,
            "gauge_lt_1e-13": bool(gauge_ok), "translation_success": translation_ok,
            "field_present": field is not None,
            "accepted": bool(finite and residuals_ok and gauge_ok and translation_ok)}


def run(args):
    started = time.monotonic()
    check_pause(args.pause)
    if args.out.exists():
        raise FileExistsError('refusing to overwrite an existing report')
    source, descriptor = source_field(args.study_root, args.source_report)
    report = {"format": "bressloff-midpoint-refinement-v2", **STANDARD_METADATA, **CLAIM_FLAGS,
              "gain": GAIN, "source_field": descriptor,
              "operator": {"family": "bressloff_branch_angular", "kernel": "finite even",
                           "critical_lookup": "critical('even', M, 'finite')",
                           "gain_lookup": "mu = critical_mu * (1 + excess_gain)",
                           "normalization": "exact angular_hexagon and fixed_gain_correct"},
              "translation": {"method": "Fourier phase translation optimization", "gauges": "two-column QR",
                              "relative_l2_denominator": "finer corrected field"},
              "cases": [], "limits": ["No reverse-branch comparison", "No continuum claim"],
              "reproducible_cli": "python tools/bressloff_midpoint_refinement.py --repo-root . --study-root Figure38-125 --source-report reports/bressloff-midpoint-extension.json --out reports/bressloff-midpoint-refinement.json --data Figure38-125/midpoint_refinement --pause Figure38-123/PAUSE Figure38-124/PAUSE Figure38-125/PAUSE"}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for case in CASES:
        check_pause(args.pause); memory_guard()
        if time.monotonic() - started > 18 * 60:
            break
        try:
            h = angular_operator(args.repo_root, case["n"], case["m"])
            baseline = transfer_seed(source, case["n"], case["m"])
            import bressloff_odd_compare as odd
            from bressloff_oversample import Padded, independent_rhs
            result = odd.fixed_gain_correct(h, baseline, GAIN, max_newton=MAX_NEWTON)
            if result.get("field") is None or result.get("status") not in ("converged", "converged_relaxed"):
                raise RuntimeError(result.get("failure_reason") or result.get("status", "corrector failed"))
            field = np.asarray(result["field"], dtype=np.float64)
            check_pause(args.pause); memory_guard()
            translation, _ = direct_translation(baseline, field)
            metric = {**residuals(h, field, Padded, independent_rhs), "triad": triad(h, field, odd),
                      "translation": translation,
                      "relative_correction_l2": relative_correction_l2(baseline, field, translation),
                      "sensitivity_fraction": relative_correction_l2(baseline, field, translation),
                      "sensitivity_le_0_1_percent": bool(relative_correction_l2(baseline, field, translation) <= 0.001),
                      "iterations": int(result.get("iterations", 0)),
                      "translation_gauge_residual": result.get("translation_gauge_residual")}
            checks = acceptance_checks(result, field, metric)
            if not checks["accepted"]:
                raise RuntimeError("acceptance checks failed")
            array = accepted_array(args.data / f"accepted-{case['id']}-n{case['n']}-m{case['m']}.npy", field)
            array["output_path"] = f"Figure38-125/midpoint_refinement/{array['path']}"
            report["cases"].append({**case, "status": "accepted",
                                    "grid": {"spatial": case["n"], "orientations": case["m"]},
                                    "critical_q": float(h.c["critical_q"]),
                                    "critical_mu": float(h.c["critical_mu"]), "array": array,
                                    "acceptance_checks": checks, "metrics": metric})
        except Exception:
            report["cases"].append({**case, "status": "failed", "failure": "case_failed"})
            report["status"] = "partial_failure"
            args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            return report
        report["status"] = "complete_partial" if len(report["cases"]) < len(CASES) else "complete"
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--study-root", type=Path, required=True)
    parser.add_argument("--source-report", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--pause", type=Path, nargs="+", required=True)
    args = parser.parse_args(argv)
    run(args)


if __name__ == "__main__":
    main()
