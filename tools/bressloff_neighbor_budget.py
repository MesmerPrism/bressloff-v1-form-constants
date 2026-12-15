"""Tight N279 neighboring-mode correction and N315 interval budget."""
import argparse
import hashlib
import json
import os
from pathlib import Path

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np
from scipy.sparse.linalg import ArpackNoConvergence, LinearOperator, eigs

import bressloff_angular_krylov as angular_krylov
from bressloff_rate_budget import differences

N = 279
M = 96
ORDER = 2617
TARGET = 1e-11
IDENTITY_SHIFT = 2.0


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_bytes())


def centered_fourier_pad(value, target_n):
    value = np.asarray(value)
    if value.ndim != 3 or value.shape[0] != value.shape[1] or target_n < value.shape[0]:
        raise ValueError("expected square Fourier array and non-decreasing target")
    if (target_n - value.shape[0]) % 2:
        raise ValueError("centered padding requires equal parity")
    out = np.zeros((target_n, target_n, value.shape[2]), dtype=value.dtype)
    start = (target_n - value.shape[0]) // 2
    out[start:start + value.shape[0], start:start + value.shape[1]] = value
    return out


def overlap(a, b):
    a, b = np.asarray(a).ravel(), np.asarray(b).ravel()
    if a.shape != b.shape or not np.any(a) or not np.any(b):
        raise ValueError("overlap requires equal nonzero vectors")
    return float(abs(np.vdot(a, b)) / (np.linalg.norm(a) * np.linalg.norm(b)))


def _validate_vector(value, shape):
    if value.shape != shape or value.dtype != np.float64 or not np.isfinite(value).all():
        raise ValueError("expected finite float64 vector with matched shape")
    norm = np.linalg.norm(value)
    if not np.isfinite(norm) or norm == 0 or abs(norm - 1.0) > 1e-10:
        raise ValueError("vector must be a nonzero Euclidean unit vector")


def run(field_path, saved_path, warm_path, n315_path, n315_report_path,
        polish_report_path, raw_report_path, output_path, report_path,
        max_seconds=1800.0):
    paths = [Path(p) for p in (field_path, saved_path, warm_path, n315_path,
                               n315_report_path, polish_report_path, raw_report_path,
                               output_path, report_path)]
    field_path, saved_path, warm_path, n315_path, n315_report_path, polish_report_path, raw_report_path, output_path, report_path = paths
    polish = read_json(polish_report_path)
    raw = read_json(raw_report_path)
    n315 = read_json(n315_report_path)
    field = np.load(field_path, allow_pickle=False)
    saved = np.load(saved_path, allow_pickle=False)
    warm = np.load(warm_path, allow_pickle=False)
    if field.shape != (N, N, M) or field.dtype != np.float64 or not np.isfinite(field).all():
        raise ValueError("input must be finite float64 N279 x N279 x M96")
    _validate_vector(saved, field.shape)
    if warm.shape != field.shape or warm.dtype != np.float64 or not np.isfinite(warm).all():
        raise ValueError("warm start must be finite float64 N279 x N279 x M96")
    if polish.get("status") not in ("converged", "both_verified") or polish["runs"]["279"]["vector_sha256"] != sha256(saved_path):
        raise ValueError("polished saved-mode hash does not match the 1.16 report")
    if polish["runs"]["279"]["field_sha256"] != sha256(field_path):
        raise ValueError("field hash does not match the 1.16 polish report")
    raw_pair = raw["eigenpair"]
    if raw.get("status") != "converged" or raw["input"]["sha256"] != sha256(field_path):
        raise ValueError("field or status does not match the 1.16 raw report")
    if raw_pair["vector_sha256"] != sha256(warm_path):
        raise ValueError("raw warm-start hash does not match the 1.16 report")
    n315_pair = n315["eigenpair"]
    if (n315.get("status") != "converged" or not n315.get("output_written")
            or n315.get("n") != 315 or n315.get("shift") != list(angular_krylov.SHIFT)
            or n315.get("q") != angular_krylov.Q or n315.get("mu") != angular_krylov.MU
            or n315.get("bias") != angular_krylov.BIAS or
            n315["warm_start"]["sha256"] != raw_pair["vector_sha256"]):
        raise ValueError("N315 comparison report is not verified")
    n315_vector = np.load(n315_path, allow_pickle=False)
    _validate_vector(n315_vector, (315,315,96))
    if n315_pair["vector_sha256"] != sha256(n315_path):
        raise ValueError("N315 vector hash does not match its verified report")
    if n315_pair["independent_check"]["physical_residual"] >= TARGET or n315_pair["independent_check"]["metric_residual"] >= TARGET:
        raise ValueError("N315 comparison vector fails the required independent threshold")

    op = angular_krylov.AngularKrylov(field, max_seconds=max_seconds)
    saved = saved / np.linalg.norm(saved)
    d_saved = op.multiply(saved).ravel()
    saved_flat = saved.ravel()
    denom = float(np.vdot(d_saved, saved_flat).real)
    if not np.isfinite(denom) or denom <= 0:
        raise ArithmeticError("saved-mode D norm is not positive")

    def apply(value):
        raw_value = op.apply(value)
        return raw_value - float(np.vdot(d_saved, raw_value).real) / denom * saved_flat

    size = int(np.prod(op.shape))
    linear = LinearOperator((size, size), matvec=apply, dtype=float)
    seed = warm.ravel().copy()
    seed -= float(np.vdot(d_saved, seed).real) / denom * saved_flat
    seed /= np.linalg.norm(seed)
    status = "not_converged"
    values, vectors = [], []
    try:
        values, vectors = eigs(linear, k=1, which="LR", ncv=12, tol=2e-12,
                               maxiter=300, v0=seed)
        status = "converged"
    except ArpackNoConvergence as exc:
        values, vectors = exc.eigenvalues, exc.eigenvectors
        status = "partial_arpack_no_convergence"
    except TimeoutError:
        status = "time_limit"
    row = None
    written = False
    if len(values):
        index = int(np.argmax(values.real))
        value = complex(values[index])
        vector = np.asarray(vectors[:, index].real)
        vector -= float(np.vdot(d_saved, vector).real) / denom * saved_flat
        vector /= np.linalg.norm(vector)
        op.max_seconds = float("inf")
        projected = float(np.linalg.norm(linear @ vector - value * vector))
        original = float(np.linalg.norm(op.apply(vector) - value * vector))
        d_vector = op.multiply(vector.reshape(op.shape)).ravel()
        d_orth = abs(float(np.vdot(d_saved, vector).real)) / np.sqrt(denom * float(np.vdot(d_vector, vector).real))
        row = dict(eigenvalue_two_I_plus_J=[float(value.real), float(value.imag)],
                   shifted_rate=float(value.real - IDENTITY_SHIFT), projected_residual=projected,
                   original_full_unprojected_residual=original, d_weighted_orthogonality=d_orth,
                   saved_mode_d_norm=denom, neighbor_mode_d_norm=float(np.vdot(d_vector, vector).real),
                   vector_norm=float(np.linalg.norm(vector)))
        if status == "converged" and abs(value.imag) < 1e-12 and projected < TARGET and original < TARGET and d_orth < 1e-8:
            check = angular_krylov.verify_vector(field, vector.reshape(op.shape), row["shifted_rate"], order=ORDER)
            row["independent_check"] = check
            if max(check["physical_residual"], check["metric_residual"]) < TARGET:
                output_path.parent.mkdir(parents=True, exist_ok=True)
                np.save(output_path, vector.reshape(op.shape), allow_pickle=False)
                row["vector_sha256"] = sha256(output_path)
                written = True
            else:
                status = "failed_independent_residual_check"
        elif status == "converged":
            status = "failed_deflated_eigenpair_check"
    if not written:
        raise RuntimeError(f"tight N279 solve did not produce verified output: {status}")
    tight = np.load(output_path, allow_pickle=False)
    _validate_vector(tight, field.shape)
    check = row["independent_check"]
    if check["physical_residual"] >= TARGET or check["metric_residual"] >= TARGET:
        raise RuntimeError("written vector failed final independent threshold")
    padded_tight = centered_fourier_pad(tight, n315_vector.shape[0])
    padded_raw = centered_fourier_pad(warm, n315_vector.shape[0])
    reference = dict(vector_sha256=n315_pair["vector_sha256"], shifted_rate=n315_pair["shifted_rate"],
                     metric_residual=n315_pair["independent_check"]["metric_residual"])
    def compare(pair):
        return differences(pair["shifted_rate"], reference["shifted_rate"],
                           pair["independent_check"]["metric_residual"], reference["metric_residual"])
    polished_comparison = compare(row)
    raw_comparison = compare(raw_pair)
    report = dict(format="bressloff-neighbor-budget-v1", model_family="bressloff_orientation_hypercolumn",
                  source_key="bressloff-2001", implementation_status="tight N279 neighboring-mode correction and sampled N315 budget",
                  public_claim_level="conditional numerical diagnostic", rights_status="generated summary metrics only",
                  calibration_claim_allowed=False, stability_claim_allowed=False, status=status,
                  n=N, m=M, p=3*N, aperture_nodes=ORDER, target_residual=TARGET,
                  input=dict(file=field_path.name, sha256=sha256(field_path), shape=list(field.shape), dtype="float64"),
                  saved_mode=dict(file=saved_path.name, sha256=sha256(saved_path), provenance="1.16 polish report"),
                  warm_start=dict(file=warm_path.name, sha256=sha256(warm_path), provenance="1.16 raw neighbor report"),
                  eigenpair=row, centered_real_unit_vector=True,
                  overlap_with_n315=overlap(padded_tight, n315_vector),
                  raw_overlap_with_n315=overlap(padded_raw, n315_vector),
                  comparison=polished_comparison,
                  raw_1_16_comparison=raw_comparison,
                  reference_315=reference, output_written=True,
                  evidence=["Input, polished saved-mode, raw warm-start, and N315 hashes were checked.",
                            "D-metric deflation used ncv=12, tol=2e-12, maxiter=300, and the 1800-second bound.",
                            "Projected, original unprojected, D-orthogonality, and independent physical/metric checks passed.",
                            "Overlap uses centered Fourier zero-padding from N279 to N315."],
                  unresolved_limits=["One deflated Ritz solve is not a full spectral certificate.",
                                    "The sampled interval compares targeted finite-grid modes only; no continuum or calibration claim follows."],
                  next_discriminating_step="Use an independent k=2 solve or finite-spectrum bound if spectral ordering is required.",
                  reproducible_cli="python tools/bressloff_neighbor_budget.py --field Figure38-115/m96-279.npy --saved Figure38-116/angular_polish/tight-279.npy --warm Figure38-116/angular_neighbor/neighbor-279.npy --n315 Figure38-117/spatial_pair/neighbor-315.npy --n315-report Figure38-117/spatial_pair/neighbor-315.json --polish-report reports/bressloff-angular-polish.json --raw-report reports/bressloff-angular-neighbor-fine.json --out Figure38-117/neighbor_budget/neighbor-279-tight.npy --report Figure38-117/neighbor_budget/bressloff-neighbor-budget.json --max-seconds 1800")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("field", "saved", "warm", "n315", "n315-report", "polish-report", "raw-report", "out", "report"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--max-seconds", type=float, default=1800.0)
    args = parser.parse_args()
    result = run(args.field, args.saved, args.warm, args.n315, args.n315_report,
                 args.polish_report, args.raw_report, args.out, args.report, args.max_seconds)
    print(json.dumps({"status": result["status"], "eigenpair": result["eigenpair"]}, indent=2))


if __name__ == "__main__":
    main()
