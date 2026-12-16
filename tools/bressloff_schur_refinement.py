"""N21/M96 refinement of the physical Fourier Schur spectrum."""

import argparse
import hashlib
import json
import os
from pathlib import Path

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np
from scipy.signal import resample

import bressloff_angular_correct as ac
from bressloff_angular_rate import BIAS, MU, Q, SHIFT
from bressloff_schur_action import correct_field, stationary_components
from bressloff_schur_spectrum import FourierOperator, evaluate, high_bound


CANONICAL_SOURCE_SHA256 = "db3c70b01e8d393399619cb401d32633c3b8e1c051c51702ea368990a3476ab0"
N = 21
M = 96
COLUMN_COUNT = 2 * N * N


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_source(source, expected_sha256, *, file_sha256=None):
    """Validate the canonical N243/M96 cross-budget field and optional file hash."""
    source = np.asarray(source)
    if source.shape != (243, 243, M) or not np.isfinite(source).all() or not np.any(source):
        raise ValueError("expected a finite nonzero N243 M96 field")
    digest = file_sha256 or hashlib.sha256(np.ascontiguousarray(source).tobytes()).hexdigest()
    if digest != expected_sha256:
        raise ValueError("source field does not match the canonical cross-budget hash")
    return source


def progress_status(label, index, total=COLUMN_COUNT):
    return f"phase={label} columns={index}/{total}"


def stationary_defects(field, tolerance=None):
    """Evaluate the unshifted stationary residual on the 5N and 7N grids."""
    diagonal, local, _ = stationary_components(field.shape[0])
    defects = {}
    for factor in (5, 7):
        value = ac.rhs(field, field.shape[0], factor * field.shape[0], Q, MU, BIAS,
                       diagonal, local)
        defects[str(factor)] = {
            "max": float(np.max(np.abs(value))),
            "rms": float(np.sqrt(np.mean(value * value))),
            "finite": bool(np.isfinite(value).all()),
        }
    if tolerance is not None and any(not defects[key]["max"] < tolerance for key in ("5", "7")):
        raise ArithmeticError(f"stationary correction failed at 5N/7N: {defects}")
    return defects


def build_report(*, initial_sha256, corrected_sha256, field_path, field_shape,
                 correction_rows, defects, sectors, order):
    return {
        "format": "bressloff-schur-spectrum-v1",
        "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001",
        "implementation_status": "complete physical Schur matrices at two finite shifts; N21 refinement",
        "public_claim_level": "conditional numerical diagnostic",
        "rights_status": "generated summary metrics only",
        "calibration_claim_allowed": False,
        "stability_claim_allowed": False,
        "q": Q, "mu": MU, "bias": BIAS, "aperture_nodes": order,
        "initial_sha256": initial_sha256,
        "correction_steps": len(correction_rows) - 1,
        "field": {"path": field_path, "shape": list(field_shape), "sha256": corrected_sha256},
        "stationary_max_and_rms": defects,
        "sectors": sectors,
        "operator": {"spatial_n": N, "orientations": M, "response_grid": "5N slope",
                     "q": Q, "mu": MU, "bias": BIAS, "shift": list(SHIFT),
                     "aperture_nodes": order},
        "limits": [
            "N21 M96, 5N slope, zero and one weak Bloch shift only.",
            "Schur form eigenvalues are not physical growth rates.",
            "The error estimate omits roundoff, equilibrium error and continuum transfer.",
            "No calibration or stability claim is allowed.",
        ],
        "reproducible_cli": "python tools/bressloff_schur_refinement.py --source Figure38-115/m96-243.npy --work Figure38-120/schur_refinement --out reports/bressloff-schur-refinement.json",
    }


def same_bound(left, right, tolerance=1e-13):
    """Compare the a priori terms, ignoring extra measured column diagnostics."""
    return bool(right and right.keys() <= left.keys() and
                all(np.isfinite(right[key]).all() and
                    np.allclose(left[key], right[key], rtol=tolerance, atol=tolerance)
                    for key in right))


def run(source_path, work, out):
    work.mkdir(parents=True, exist_ok=True)
    status = work / "status.txt"
    pause = work.parent / "PAUSE"
    if pause.is_file():
        raise RuntimeError("PAUSE marker present before launch")
    status.write_text(f"started; pid={os.getpid()}; iterations=0; results=loading\n", encoding="utf-8")
    source = validate_source(np.load(source_path, allow_pickle=False), CANONICAL_SOURCE_SHA256,
                             file_sha256=sha256(source_path))
    initial = resample(resample(source, N, axis=0), N, axis=1).astype(float)
    status.write_text(f"running; pid={os.getpid()}; iterations=0; results=correction\n", encoding="utf-8")
    corrected_path = work / "corrected-n21-5n.npy"
    # Regenerate the short correction even in an existing output directory.
    # A cached field by itself cannot establish a history from the requested seed.
    corrected, correction_rows = correct_field(initial, status, pause, max_steps=200, factor=5)
    if not np.isfinite(corrected).all() or not np.any(corrected):
        raise ValueError("invalid or zero corrected field")
    defects = stationary_defects(corrected, tolerance=1e-12)
    np.save(corrected_path, corrected, allow_pickle=False)
    corrected_sha256 = sha256(corrected_path)
    sectors = {}
    for label, shift in (("zero", (0.0, 0.0)), ("weak", SHIFT)):
        if pause.is_file():
            raise RuntimeError("PAUSE marker appeared")
        status.write_text(progress_status(label, 0) + f"; pid={os.getpid()}\n", encoding="utf-8")
        def progress(index):
            if pause.exists():
                raise RuntimeError("pause requested")
            status.write_text(progress_status(label, index) + f"; pid={os.getpid()}\n", encoding="utf-8")

        result = evaluate(corrected, shift, progress)
        # Reconstruct the same a priori terms separately from the column solve.
        bound = high_bound(FourierOperator(corrected, shift))
        result["independent_bound_recheck"] = bound
        result["bounds_verified"] = bool(bound["coercivity"] > 0 and
                                         same_bound(result["complementary_block"], bound))
        result["column_count"] = COLUMN_COUNT
        if not result["bounds_verified"]:
            raise ArithmeticError(f"non-finite or non-positive parent bound at {label} shift")
        sectors[label] = result
    order = stationary_components(N)[2]
    report = build_report(initial_sha256=CANONICAL_SOURCE_SHA256,
                          corrected_sha256=corrected_sha256,
                          field_path="Figure38-120/schur_refinement/corrected-n21-5n.npy",
                          field_shape=corrected.shape, correction_rows=correction_rows,
                          defects=defects, sectors=sectors, order=order)
    report["correction"] = {"method": "bressloff_schur_action.correct_field factor=5",
                            "grid_n": N, "corrected_nonzero": bool(np.any(corrected)),
                            "converged_5n_and_7n_max_below_1e-12": True,
                            "residual_rows": correction_rows,
                            "corrected_field": "Figure38-120/schur_refinement/corrected-n21-5n.npy",
                            "corrected_field_sha256": corrected_sha256}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    status.write_text(f"finished; pid={os.getpid()}; iterations={len(correction_rows)-1}; results=verified; columns={COLUMN_COUNT}; report={out.as_posix()}\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.source, args.work, args.out)
