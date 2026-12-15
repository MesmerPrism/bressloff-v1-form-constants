"""Continue the reverse-45 field and compare it at the saved 1.15 gain."""
import argparse
import hashlib
import io
import json
import os
import zipfile
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres

import bressloff_connection as connection
import bressloff_odd_compare as odd_compare
import bressloff_odd_switch as switch
from bressloff_oversample import Padded, b, independent_rhs

N, M = 45, 48
START = 0.1
TARGET = 0.10499142804688863
STEP = 0.001
PHASE = 0.0
MIN_BRANCH_MAGNITUDE = 1.e-4


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_saved(zip_path, name):
    with zipfile.ZipFile(zip_path) as z:
        with z.open(name) as f:
            return np.load(io.BytesIO(f.read()), allow_pickle=False)


def amplitudes(h, u):
    return h.waves.conj() @ u.ravel() / u.size


def guard(h, u, reference_phase=PHASE):
    a = amplitudes(h, u)
    phase = float(np.angle(np.prod(a)))
    error = float(np.angle(np.exp(1j * (phase - reference_phase))))
    return {"minimum_magnitude": float(np.min(np.abs(a))),
            "invariant_phase": phase, "phase_error": error,
            "passed": bool(np.min(np.abs(a)) >= MIN_BRANCH_MAGNITUDE and abs(error) <= .35)}


def residuals(h, u, e):
    # 3N is informational, 5N is the corrector grid, and 7N is independent.
    a3, a5, a7 = (Padded(h, k * h.n, e) for k in (3, 5, 7))
    return {"residual_3n_informational": float(np.max(np.abs(a3.rhs(u)))),
            "residual_5n_corrector": float(np.max(np.abs(a5.rhs(u)))),
            "residual_7n_independent": float(np.max(np.abs(a7.rhs(u)))),
            "independent_residual_3n": float(np.max(np.abs(independent_rhs(a3, u))))}


def fixed_gain_correct(h, initial, e, max_newton=14):
    """Correct at fixed gain with two translation gauges on the 5N grid."""
    a = Padded(h, 5 * h.n, e)
    u = np.asarray(initial, dtype=float).copy()
    raw = switch._translations(u)
    gauges, _ = np.linalg.qr(raw)
    gauges = gauges[:, :2]
    history, codes = [], []
    for _ in range(max_newton):
        response, slope = b.response(a.lift(u), h.bias)
        f = a.rhs(u)
        g = gauges.T @ (u.ravel() - initial.ravel())
        merit = max(float(np.max(np.abs(f))), float(np.max(np.abs(g))))
        history.append(merit)
        if merit < 2.e-14:
            break

        def action(z):
            du = z[:-2].reshape(u.shape)
            top = a.derivative(du, slope).ravel() + gauges @ z[-2:]
            return np.r_[top, gauges.T @ du.ravel()]

        op = LinearOperator((u.size + 2, u.size + 2), matvec=action, dtype=float)
        pre_field = switch.Solver(h).preconditioner(a.mu, slope)
        pre = LinearOperator((u.size + 2, u.size + 2),
                             matvec=lambda z: np.r_[-pre_field @ z[:-2], z[-2:]],
                             dtype=float)
        step, code = gmres(op, np.r_[-f.ravel(), -g], M=pre,
                           rtol=2.e-11, atol=2.e-14, restart=70, maxiter=10)
        codes.append(int(code))
        if code or not np.all(np.isfinite(step)):
            break
        u += step[:-2].reshape(u.shape)
    checks = residuals(h, u, e)
    checks["translation_gauge_residual"] = float(np.max(np.abs(gauges.T @ (u.ravel() - initial.ravel()))))
    ok = (history and history[-1] < 2.e-14 and
          checks["residual_5n_corrector"] < 1.5e-12 and
          checks["residual_7n_independent"] < 1.5e-12 and
          checks["translation_gauge_residual"] < 1.5e-12)
    return {"status": "converged" if ok else "inconclusive_failure",
            "iterations": len(history), "residual_history": history,
            "gmres_codes": codes, "checks": checks, "field": u}


def check_reference(h, u, ref):
    if ref["excess"] != START or abs(np.sqrt(np.mean(u**2))-ref["rms"]) > 1e-10:
        raise ValueError("reverse starting state does not match archived gain and RMS")
    measured = connection.measure(h,u,START)
    if any(abs(measured[key]-ref[key]) > 1e-10 for key in ("x","y","z","yz_sign")):
        raise ValueError("reverse starting amplitudes differ from the archive")


def compare(h, reverse, switched):
    ra, sa = amplitudes(h, reverse), amplitudes(h, switched)
    sr, ss = np.sort(np.abs(ra)), np.sort(np.abs(sa))
    return {"reverse_rms": float(np.sqrt(np.mean(reverse * reverse))),
            "switched_rms": float(np.sqrt(np.mean(switched * switched))),
            "reverse_product_phase": float(np.angle(np.prod(ra))),
            "switched_product_phase": float(np.angle(np.prod(sa))),
            "product_phase_difference_wrapped": float(np.angle(np.exp(1j *
                (np.angle(np.prod(ra)) - np.angle(np.prod(sa)))))),
            "sorted_wave_magnitude_delta": (sr - ss).tolist(),
            "sorted_wave_magnitude_lower_bound": float(np.sqrt(2.) *
                np.linalg.norm(sr - ss) /
                np.sqrt(np.mean(reverse * reverse))),
            "translation_adjusted_upper_distance": odd_compare.optimized_distance(switched, reverse, h)}


def run(connection_folder, archive_path, output, save_path):
    h = b.Hexagon("even", N, M)
    reverse = connection.load_high(None, connection_folder, N, 0, "reverse")
    archived = load_saved(archive_path, "switched-45-refined.npy")
    if reverse.shape != (N, N, M) or archived.shape != reverse.shape:
        raise ValueError("unexpected 45-grid field shape")
    archive_report = json.loads((b.ROOT / "reports/bressloff-switched-refined.json").read_bytes())
    recorded_hash = archive_report["saved_last_verified"]["sha256"]
    with zipfile.ZipFile(archive_path) as z:
        switched_hash = hashlib.sha256(z.read("switched-45-refined.npy")).hexdigest()
    if switched_hash != recorded_hash:
        raise ValueError(f"saved switched endpoint hash mismatch: {switched_hash}")
    ref = json.loads((b.ROOT / "reports/bressloff-connection.json").read_bytes())["high"][0]["reverse_45"]
    check_reference(h, reverse, ref)
    reverse_phase = float(np.angle(np.prod(amplitudes(h, reverse))))
    switched_checks = residuals(h, archived, TARGET)
    if (archive_report["saved_last_verified"]["gain"] != TARGET or
            max(switched_checks["residual_5n_corrector"], switched_checks["residual_7n_independent"]) > 1.e-10):
        raise ValueError("switched endpoint failed gain or residual checks")
    start = {"shape": list(reverse.shape), "gain": START,
             "residuals": residuals(h, reverse, START),
             "guard": guard(h, reverse, reverse_phase),
             "archive_metrics": ref}
    current, gain = reverse, START
    steps = []
    while gain < TARGET - 1e-15:
        next_gain = min(gain + STEP, TARGET)
        result = fixed_gain_correct(h, current, next_gain)
        row = {k: v for k, v in result.items() if k != "field"}
        row.update({"requested_gain": next_gain, "attained_gain": next_gain,
                    "guard": guard(h, result["field"], reverse_phase),
                    "rms": float(np.sqrt(np.mean(result["field"] ** 2)))})
        steps.append(row)
        if row["status"] != "converged" or not row["guard"]["passed"]:
            break
        current, gain = result["field"], next_gain
    verified = bool(steps and gain == TARGET and steps[-1]["status"] == "converged" and
                    steps[-1]["guard"]["passed"] and
                    steps[-1]["checks"]["residual_7n_independent"] < 1.5e-12)
    saved = None
    if verified:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        temp = save_path.with_suffix(".tmp.npy")
        np.save(temp, current, allow_pickle=False)
        os.replace(temp, save_path)
        saved = {"path": save_path.name, "gain": gain, "shape": list(current.shape),
                 "sha256": sha256(save_path)}
    report = {
        "format": "bressloff-matched-extension-v1",
        "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001",
        "source_url": "https://doi.org/10.1098/rstb.2000.0769",
        "rights_status": "generated summary metrics only",
        "calibration_claim_allowed": False,
        "implementation_status": "independent reverse-45 fixed-gain continuation with 5N corrector and 7N check",
        "public_claim_level": "bounded finite-grid same-gain comparison; no global separation claim",
        "retained_grid": N, "orientations": M, "bias": 0.01,
        "units_and_quadratures": "dimensionless excess gain; real physical field; Fourier wave coefficients use h.waves.conj() @ u.ravel() / u.size",
        "inputs": {"start_gain": START, "target_gain": TARGET,
                   "connection_folder": "Figure38-connection", "archive": "Figure38-115.zip",
                   "switched_archive_member": "switched-45-refined.npy",
                   "switched_archive_sha256": switched_hash, "recorded_sha256": recorded_hash},
        "start_verification": start, "step_size": STEP, "steps": steps,
        "verified_endpoint": verified, "saved_endpoint": saved,
        "saved_switched_checks": switched_checks,
        "reverse_reference_phase": reverse_phase,
        "comparison": compare(h, current, archived) if verified else None,
        "limits": ["3N is informational; 5N is the corrector grid and 7N is an independent finite-grid check.",
                   "Translation-adjusted distance is an upper comparison and the sorted-wave bound is a lower bound, both normalized by reverse RMS.",
                   "This finite-grid same-gain comparison does not infer a global branch separation or connection."],
        "reproducible_cli": "python tools/bressloff_matched_extension.py --connection-folder Figure38-connection --archive Figure38-115.zip --out replay/matched-extension.json --save-path replay/reverse-45-endpoint.npy",
        "next_discriminating_step": "If the bounded comparison is reproduced, continue both fields with independently checked smaller gain steps near any phase or distance change; do not infer global separation from this result."
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--connection-folder", type=Path, required=True)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--save-path", type=Path, required=True)
    args = p.parse_args()
    marker = os.environ.get("BRESSLOFF_PAUSE_MARKER")
    if marker and Path(marker).exists():
        raise SystemExit("pause marker present; refusing to launch")
    run(args.connection_folder, args.archive, args.out, args.save_path)


if __name__ == "__main__":
    main()
