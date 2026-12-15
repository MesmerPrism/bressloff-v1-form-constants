"""Independent stationary residual check between the frozen M96 fields.

The calculation keeps the field on its native grid, lifts it periodically to a
3N (and, for the corrected fine field, 5N) response grid, and streams the 96
physical angles.  Fourier coefficients are selected by signed native
frequencies from the padded, native-layout FFT; no centered-array convention
is mixed into the modal action.
"""
import argparse
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np
from scipy.fft import fft2, ifft2
from scipy.signal import resample

from bressloff_angular_rate import BIAS, MU, Q, make_diagonal
from bressloff_exchange import response
from bressloff_angular_defect import physical_local
from bressloff_joint import c

M = 96
EXPECTED_INPUT_SHA256 = {
    "m96-243.npy": "db3c70b01e8d393399619cb401d32633c3b8e1c051c51702ea368990a3476ab0",
    "m96-279.npy": "67497e91750395a8a914a72879aed2fd7eb057da5d6413bdcdbbbf14636a00dd",
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def spatial_lift(field, size):
    return resample(resample(field, size, axis=0), size, axis=1)


def signed_restrict(padded, n):
    """Restrict native-layout FFT coefficients at signed frequencies."""
    signed = np.rint(np.fft.fftfreq(n) * n).astype(int)
    indices = signed % padded.shape[0]
    return padded[np.ix_(indices, indices)]


def validate_field(path, n):
    path = Path(path)
    field = np.load(path, allow_pickle=False)
    if field.dtype != np.float64 or field.shape != (n, n, M):
        raise ValueError(f"{path.name}: expected float64 {(n, n, M)}, got {field.dtype} {field.shape}")
    if not np.isfinite(field).all():
        raise ValueError(f"{path.name}: non-finite field")
    return field


@lru_cache(maxsize=1)
def zero_shift_diagonal(n, order):
    return make_diagonal(n, M, Q, (0.0, 0.0), order)


def check_one(field, n, response_grid):
    """Return the stationary-map residual using the zero-shift full symbol."""
    if field.shape != (n, n, M) or not np.isfinite(field).all():
        raise ValueError("invalid field supplied to check_one")
    p = int(response_grid)
    if p not in (3 * n, 5 * n):
        raise ValueError("response grid must be 3N or 5N")
    order = c.schedule(Q, n)["nodes"]
    diagonal = zero_shift_diagonal(n, order)
    local = physical_local(M)
    z = np.empty((n, n, M), dtype=np.complex128)
    for angle in range(M):
        lifted = spatial_lift(field[..., angle], p)
        value = response(lifted, BIAS)[0]
        z[..., angle] = signed_restrict(fft2(value, norm="forward"), n)
    modal = MU * (diagonal * z + z @ local)
    image = ifft2(modal, axes=(0, 1), norm="forward")
    residual = image.real - field
    field_rms = float(np.sqrt(np.mean(field * field)))
    rms = float(np.sqrt(np.mean(residual * residual)))
    return {
        "n": n, "m": M, "response_grid": p, "aperture_nodes": int(order),
        "residual_max_abs": float(np.max(np.abs(residual))),
        "residual_rms": rms,
        "relative_rms": 0.0 if field_rms == 0.0 else rms / field_rms,
        "field_rms": field_rms,
        "imaginary_leakage_max": float(np.max(np.abs(image.imag))),
        "finite": bool(np.isfinite(image).all()),
        "zero_shift": True,
        "modal_action": "MU*(diag*z + z@physical_local)",
    }


def drift(coarse, fine):
    rms = float(np.sqrt(np.mean((coarse - fine) ** 2)))
    denominator = float(np.sqrt(np.mean(fine * fine)))
    return {"rms": rms, "fine_rms": denominator,
            "relative_rms": 0.0 if denominator == 0.0 else rms / denominator}


def verify_rows(result):
    rows = result["rows"]
    checks = {}
    if len(rows) not in (3,6):
        raise ValueError("incomplete stationary comparisons")
    for row in rows:
        if not row["finite"] or not 0 <= row["imaginary_leakage_max"] < 2e-12:
            raise ArithmeticError("nonfinite image or excessive imaginary leakage")
        if row["comparison"].startswith("corrected") and row["response_grid"] == 3 * row["n"]:
            limit = 5e-11 if row["n"] == 279 else 2e-12
            checks[f"N{row['n']}_3N_corrected"] = bool(
                row["residual_max_abs"] < limit and row["imaginary_leakage_max"] < 2e-12)
    result["threshold_checks"] = checks
    if len(checks) != len(rows)//3 or not all(checks.values()):
        raise ArithmeticError("corrected-field residual or imaginary-leakage threshold failed")
    result["difference_evidence"] = {
        "lifting_vs_correction": "The lifted coarse field retains a finite stationary residual, while the corrected fine field passes the same-grid residual threshold.",
        "comparison_rows": [row["comparison"] for row in rows],
    }


def base_report():
    return {
        "format": "bressloff-field-recheck-v1",
        "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001",
        "implementation_status": "independent frozen-field stationary residual check",
        "public_claim_level": "conditional numerical diagnostic",
        "rights_status": "generated summary metrics only",
        "calibration_claim_allowed": False,
        "stability_claim_allowed": False,
        "continuum_inference": False,
        "orientations": M, "q": Q, "mu": MU, "bias": BIAS,
        "symbol": "full unshifted make_diagonal(n,96,Q,(0.,0.),schedule(Q,n)['nodes'])",
        "response_grids": "3N for both fields; 5N diagnostic on corrected fine field",
        "rows": [], "field_drifts": {}, "unresolved_limits": [
            "Finite-grid stationary-map residuals do not establish a continuum result.",
            "This check does not compute a spectrum, stability certificate, or calibration.",
        ],
        "reproducible_cli": "python tools/bressloff_field_recheck.py --n243 Figure38-115/m96-243.npy --n279 Figure38-115/m96-279.npy --n315 Figure38-117/spatial_field/m96-315.npy --n315-result Figure38-117/spatial_field/result.json --work Figure38-117/field_recheck --report Figure38-117/field_recheck/result.json",
        "next_discriminating_step": "Test the same stationary fields under angular refinement.",
    }


def run(args):
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    report_path = Path(args.report)
    result = base_report()
    n243_path, n279_path = Path(args.n243), Path(args.n279)
    for path, n in ((n243_path, 243), (n279_path, 279)):
        if sha256(path) != EXPECTED_INPUT_SHA256[path.name]:
            raise ValueError(f"unexpected angular-polish hash for {path.name}")
        result.setdefault("inputs", {})[str(n)] = {"file": path.name, "sha256": sha256(path)}
    n243, n279 = validate_field(n243_path, 243), validate_field(n279_path, 279)
    lifted243 = spatial_lift(n243, 279)
    result["field_drifts"]["N243_to_N279"] = drift(lifted243, n279)
    result["rows"].append({"comparison": "interpolated N243 on N279", **check_one(lifted243, 279, 3 * 279)})
    result["rows"].append({"comparison": "corrected N279 on N279", **check_one(n279, 279, 3 * 279)})
    result["rows"].append({"comparison": "corrected N279 on N279, 5N diagnostic", **check_one(n279, 279, 5 * 279)})
    result["thresholds"] = {"N279_3N_corrected_max_abs": 5e-11, "N315_3N_corrected_max_abs": 2e-12,
                             "imaginary_leakage_max": 2e-12}
    verify_rows(result)
    result["status"] = "verified_N279_only"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (work / "status.txt").write_text("state=N279_complete\npid=%s\noutputs=%s\n" %
                                    (os.getpid(), report_path.name), encoding="utf-8")
    if args.n315:
        n315_path = Path(args.n315)
        if not n315_path.is_file():
            raise FileNotFoundError(n315_path)
        n315 = validate_field(n315_path, 315)
        if not args.n315_result or not Path(args.n315_result).is_file():
            raise ValueError("N315 requires its producer result")
        if args.n315_result:
            n315_meta = json.loads(Path(args.n315_result).read_text(encoding="utf-8"))
            if n315_meta.get("output_sha256") != sha256(n315_path):
                raise ValueError("N315 field hash disagrees with spatial-field result.json")
            result["inputs"]["315"] = {"file": n315_path.name, "sha256": sha256(n315_path),
                                         "producer_result": Path(args.n315_result).name}
        lifted279 = spatial_lift(n279, 315)
        result["field_drifts"]["N279_to_N315"] = drift(lifted279, n315)
        result["rows"].append({"comparison": "interpolated N279 on N315", **check_one(lifted279, 315, 3 * 315)})
        result["rows"].append({"comparison": "corrected N315 on N315", **check_one(n315, 315, 3 * 315)})
        result["rows"].append({"comparison": "corrected N315 on N315, 5N diagnostic", **check_one(n315, 315, 5 * 315)})
        result["status"] = "verified_N279_and_N315"
        verify_rows(result)
        report_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        (work / "status.txt").write_text("state=N279_N315_complete\npid=%s\noutputs=%s\n" %
                                        (os.getpid(), report_path.name), encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n243", type=Path, required=True)
    parser.add_argument("--n279", type=Path, required=True)
    parser.add_argument("--n315", type=Path)
    parser.add_argument("--n315-result", type=Path)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    print(run(args)["status"], flush=True)


if __name__ == "__main__":
    main()
