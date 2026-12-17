"""Independent reverse-45 seed match to the midpoint orbit."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
from scipy.signal import resample


TARGET_GAIN = 0.01032
SOURCE_GAIN = 0.012701731547346086
SOURCE_SHA256 = "6319CE011319DC0D64B7B64A550D35DE75198D7FD0A9CB0A4D19BBEC5DD62505".lower()
TARGET_SHA256 = "013ccb60008f768dbb519749cfd1f6fd279e258b45177514ff0f3a51bebb66c3"
TARGET_SHAPE = (45, 45, 72)
SOURCE_PACKAGE_PATH = "Figure38-connection/reverse-45-13.npy"
TARGET_PACKAGE_PATH = "Figure38-125/midpoint_extension/unaligned-24.npy"
OUTPUT_PACKAGE_PATH = "Figure38-125/midpoint_match/reverse-match.npy"
MAX_NEWTON = 12
DISTANCE_TOL = 1e-10


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def wrap_phase(value):
    return float(np.angle(np.exp(1j * float(value))))


def periodic_angular_transfer(field, target_m):
    result = np.asarray(resample(field, target_m, axis=2), dtype=np.float64)
    if result.ndim != 3 or result.shape[:2] != (45, 45) or result.shape[2] != target_m:
        raise ValueError(f"unexpected angular transfer shape: {result.shape}")
    if not np.isfinite(result).all():
        raise ValueError("angular transfer contains non-finite values")
    return result


def verify_source_descriptor(path, expected_hash):
    path = Path(path)
    actual = sha256(path)
    if actual != expected_hash.lower():
        raise ValueError(f"source hash mismatch: {actual} != {expected_hash}")
    field = np.load(path, allow_pickle=False)
    if field.shape != (45, 45, 48) or field.dtype != np.float64 or not np.isfinite(field).all():
        raise ValueError(f"invalid source array: shape={field.shape}, dtype={field.dtype}")
    return {"path": str(path), "sha256": actual, "shape": list(field.shape), "dtype": str(field.dtype)}


def save_exclusive(path, field):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        np.save(stream, field, allow_pickle=False)


def amplitudes(h, field):
    return h.waves.conj() @ field.ravel() / field.size


def metrics(h, field, gain, Padded, independent_rhs):
    amp = amplitudes(h, field)
    values = {
        "amplitudes_complex": [[float(v.real), float(v.imag)] for v in amp],
        "amplitude_magnitudes": [float(abs(v)) for v in amp],
        "invariant_phase": float(np.angle(np.prod(amp))),
        "rms": float(np.sqrt(np.mean(field * field))),
    }
    for multiplier, suffix in ((3, "3n"), (5, "5n"), (7, "7n")):
        padded = Padded(h, multiplier * h.n, gain)
        values[f"residual_{suffix}"] = float(np.max(np.abs(padded.rhs(field))))
        values[f"independent_residual_{suffix}"] = float(np.max(np.abs(independent_rhs(padded, field))))
    return values


def verify_reference(h, field, report_row, connection):
    observed = connection.measure(h, field, SOURCE_GAIN)
    keys = ("x", "y", "z", "rms")
    deltas = {key: float(observed[key] - report_row[key]) for key in keys}
    if observed["yz_sign"] != report_row["yz_sign"] or any(abs(v) > 1e-10 for v in deltas.values()):
        raise ValueError(f"source/reference identity mismatch: {deltas}")
    return {"observed": observed, "reference": report_row, "deltas": deltas}


def optimized_distance(candidate, target, h, odd_compare):
    result = odd_compare.optimized_distance(candidate, target, h)
    if not result["success"]:
        raise ValueError("Fourier translation minimization did not converge")
    return result


def _require_quality(values, tolerance, label):
    checks = [
        values["residual_3n"], values["residual_5n"], values["residual_7n"],
        values["independent_residual_3n"], values["independent_residual_5n"],
        values["independent_residual_7n"],
    ]
    if max(checks) >= tolerance:
        raise ValueError(f"{label} residual guard failed: {max(checks)}")
    if values.get("translation_gauge_residual", 0.0) >= 1e-13:
        raise ValueError(f"{label} translation gauge guard failed: {values['translation_gauge_residual']}")


def run(args):
    repo_tools = Path(args.repo_root) / "tools"
    sys.path.insert(0, str(repo_tools))
    import bressloff_branch_angular as branch_angular
    import bressloff_connection as connection
    import bressloff_odd_compare as odd_compare
    from bressloff_oversample import Padded, b, independent_rhs

    for marker in args.pause:
        if Path(marker).exists():
            raise RuntimeError(f"pause marker present: {marker}")

    study_root = Path(args.study_root)
    source_path = study_root / "Figure38-connection" / "reverse-45-13.npy"
    source_descriptor = verify_source_descriptor(source_path, SOURCE_SHA256)
    source_descriptor["path"] = SOURCE_PACKAGE_PATH
    connection_report_path = Path(args.repo_root) / "reports" / "bressloff-connection.json"
    connection_report = json.loads(connection_report_path.read_text(encoding="utf-8"))
    reference_row = next(
        row["reverse_45"] for row in connection_report["high"]
        if abs(float(row["excess"]) - SOURCE_GAIN) < 1e-14
    )

    h48 = branch_angular.angular_hexagon(45, 48)
    source = np.load(source_path, allow_pickle=False)
    source_identity = verify_reference(h48, source, reference_row, connection)
    source_metrics = metrics(h48, source, SOURCE_GAIN, Padded, independent_rhs)
    _require_quality(source_metrics, 1e-13, "source")

    # Independent construction ends before the comparison input is read.
    h72 = branch_angular.angular_hexagon(45, 72)
    transferred = periodic_angular_transfer(source, 72)
    predicted = transferred * np.sqrt(TARGET_GAIN / SOURCE_GAIN)
    corrected = odd_compare.fixed_gain_correct(h72, predicted, TARGET_GAIN, max_newton=MAX_NEWTON)
    if corrected["status"] not in ("converged", "converged_relaxed"):
        raise RuntimeError(f"independent correction unresolved: {corrected['status']}")
    independent_field = corrected["field"]
    corrected_metrics = metrics(h72, independent_field, TARGET_GAIN, Padded, independent_rhs)
    corrected_metrics["translation_gauge_residual"] = float(corrected["translation_gauge_residual"])
    _require_quality(corrected_metrics, 1e-13, "independent corrected field")

    for marker in args.pause:
        if Path(marker).exists():
            raise RuntimeError(f"pause marker present after independent solve: {marker}")

    target_path = Path(args.target)
    if not target_path.is_absolute():
        target_path = study_root / target_path
    if target_path.resolve() == source_path.resolve():
        raise ValueError("seed and target must remain separate inputs")
    if sha256(target_path) != TARGET_SHA256:
        raise ValueError("target midpoint hash mismatch")
    target = np.load(target_path, allow_pickle=False)
    if target.shape != TARGET_SHAPE or target.dtype != np.float64 or not np.isfinite(target).all():
        raise ValueError(f"invalid target array: shape={target.shape}, dtype={target.dtype}")
    target_metrics = metrics(h72, target, TARGET_GAIN, Padded, independent_rhs)
    _require_quality(target_metrics, 1e-13, "target field")
    distance = optimized_distance(independent_field, target, h72, odd_compare)
    phase_delta = wrap_phase(corrected_metrics["invariant_phase"] - target_metrics["invariant_phase"])
    relative_distance = float(distance["relative_distance"])
    if relative_distance >= DISTANCE_TOL:
        raise RuntimeError(f"direct phase-aligned distance failed: {relative_distance}")

    field_out = Path(args.field_out)
    if not field_out.is_absolute():
        field_out = study_root / field_out
    save_exclusive(field_out, independent_field)
    report = {
        "format": "bressloff-midpoint-match-v1",
        "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001",
        "implementation_status": "independent reverse-45 seed match",
        "public_claim_level": "finite-grid numerical agreement only; no continuous-path claim",
        "rights_status": "generated data and code only",
        "calibration_claim_allowed": False,
        "stability_claim_allowed": False,
        "branch_claim_allowed": False,
        "parameters": {"source_gain": SOURCE_GAIN, "target_gain": TARGET_GAIN,
                        "source_grid": [45, 48], "target_grid": list(TARGET_SHAPE),
                        "max_newton": MAX_NEWTON, "distance_tolerance": DISTANCE_TOL},
        "source": {**source_descriptor, "reference": source_identity,
                   "metrics": source_metrics},
        "construction": {
            "angular_convention": "bressloff_branch_angular.angular_hexagon; real periodic FFT resample M48->M72",
            "gain_predictor": "transferred_field * sqrt(target_gain/source_gain)",
            "corrector": "bressloff_odd_compare.fixed_gain_correct with two translation gauges",
            "target_used_in_seed": False,
            "seed_target_separated": True,
            "critical_q": {"M48": float(h48.c["critical_q"]), "M72": float(h72.c["critical_q"]),
                           "difference_M72_minus_M48": float(h72.c["critical_q"] - h48.c["critical_q"])},
            "residual_evaluation_multipliers": [3, 5, 7],
            "newton_residual_evaluations": len(corrected["residual_history"]),
            "newton_updates": sum(int(code) == 0 for code in corrected["gmres_codes"]),
        },
        "independent_corrected": {k: v for k, v in corrected.items() if k != "field"},
        "independent_metrics": corrected_metrics,
        "target": {"path": TARGET_PACKAGE_PATH, "sha256": TARGET_SHA256, "shape": list(target.shape),
                   "dtype": str(target.dtype), "metrics": target_metrics},
        "comparison": {"translation_minimization": distance, "wrapped_invariant_phase_delta": phase_delta,
                       "relative_l2_distance": relative_distance,
                       "passed": relative_distance < DISTANCE_TOL},
        "output_field": {"path": OUTPUT_PACKAGE_PATH, "sha256": sha256(field_out),
                         "shape": list(independent_field.shape), "dtype": str(independent_field.dtype)},
        "reproducible_cli": "python tools/bressloff_midpoint_match.py --study-root . --repo-root . --target Figure38-125/midpoint_extension/unaligned-24.npy --out reports/bressloff-midpoint-match.json --field-out Figure38-125/midpoint_match/reverse-match.npy --pause Figure38-123/PAUSE Figure38-124/PAUSE Figure38-125/PAUSE",
        "limits": ["No raw paper material used.", "Agreement is a finite-grid phase-aligned comparison, not a continuous or global connection claim."],
    }
    report_path = Path(args.out)
    if not report_path.is_absolute():
        report_path = study_root / report_path
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--study-root", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--field-out", type=Path, required=True)
    parser.add_argument("--pause", type=Path, nargs=3, required=True)
    args = parser.parse_args()
    for path in (args.out, args.field_out):
        path.parent.mkdir(parents=True, exist_ok=True)
    report = run(args)
    print(json.dumps(report["comparison"], indent=2))


if __name__ == "__main__":
    main()
