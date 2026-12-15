"""Tight N243 neighboring-mode correction and N243/N279 comparison."""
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

N, M, ORDER, TARGET = 243, 96, angular_krylov.ORDERS[243], 1e-11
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


def run(field_path, saved_path, warm_path, reference_path, polish_report_path,
        raw_report_path, reference_report_path, output_path, report_path,
        max_seconds=2700.0):
    field_path, saved_path, warm_path = map(Path, (field_path, saved_path, warm_path))
    reference_path, polish_report_path = Path(reference_path), Path(polish_report_path)
    raw_report_path, reference_report_path = Path(raw_report_path), Path(reference_report_path)
    output_path, report_path = Path(output_path), Path(report_path)
    field, saved, warm, reference = (np.load(p, allow_pickle=False)
                                     for p in (field_path, saved_path, warm_path, reference_path))
    if field.shape != (N, N, M) or field.dtype != np.float64 or not np.isfinite(field).all():
        raise ValueError("input must be finite float64 N243 x N243 x M96")
    _validate_vector(saved, field.shape)
    if warm.shape != field.shape or warm.dtype != np.float64 or not np.isfinite(warm).all():
        raise ValueError("warm start must be finite float64 N243 x N243 x M96")
    _validate_vector(reference, (279, 279, M))
    polish, raw, ref_report = (read_json(p) for p in (polish_report_path, raw_report_path, reference_report_path))
    if (polish.get("status") != "both_verified" or polish["runs"]["243"]["vector_sha256"] != sha256(saved_path)
            or polish["runs"]["243"]["field_sha256"] != sha256(field_path)):
        raise ValueError("polished saved-mode hash does not match verified 1.16 report")
    raw_pair = raw["eigenpair"]
    if (raw.get("status") != "converged" or raw["input"]["sha256"] != sha256(field_path)
            or raw_pair["vector_sha256"] != sha256(warm_path)):
        raise ValueError("warm-start hash does not match verified N243 neighbor report")
    ref_pair = ref_report["eigenpair"]
    if (ref_report.get("status") != "converged" or ref_pair["vector_sha256"] != sha256(reference_path)
            or ref_pair["independent_check"]["metric_residual"] >= TARGET
            or ref_pair["independent_check"]["physical_residual"] >= TARGET):
        raise ValueError("N279 reference is not independently verified")

    op = angular_krylov.AngularKrylov(field, max_seconds=max_seconds)
    saved = saved / np.linalg.norm(saved)
    saved_flat = saved.ravel()
    d_saved = op.multiply(saved).ravel()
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
    status, values, vectors = "not_converged", [], []
    try:
        values, vectors = eigs(linear, k=1, which="LR", ncv=12, tol=2e-12, maxiter=300, v0=seed)
        status = "converged"
    except ArpackNoConvergence as exc:
        values, vectors, status = exc.eigenvalues, exc.eigenvectors, "partial_arpack_no_convergence"
    except TimeoutError:
        status = "time_limit"
    if status != "converged" or not len(values):
        raise RuntimeError(f"tight N243 solve did not converge: {status}")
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
    if abs(value.imag) >= 1e-12 or projected >= TARGET or original >= TARGET or d_orth >= 1e-8:
        raise RuntimeError("deflated eigenpair intermediate check failed")
    op.max_seconds = float("inf")
    row["independent_check"] = angular_krylov.verify_vector(field, vector.reshape(op.shape), row["shifted_rate"], order=ORDER)
    row["check_2617"] = angular_krylov.verify_vector(field, vector.reshape(op.shape), row["shifted_rate"], order=2617)
    if not all(0 <= row["check_2617"][k] < TARGET for k in ("physical_residual", "metric_residual")):
        raise RuntimeError("higher-order residual check failed")
    check = row["independent_check"]
    if max(check["physical_residual"], check["metric_residual"]) >= TARGET:
        raise RuntimeError("independent residual check failed")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, vector.reshape(op.shape), allow_pickle=False)
    row["vector_sha256"] = sha256(output_path)
    tight = np.load(output_path, allow_pickle=False)
    _validate_vector(tight, field.shape)
    comparison = differences(row["shifted_rate"], ref_pair["shifted_rate"],
                             check["metric_residual"], ref_pair["independent_check"]["metric_residual"])
    report = dict(format="bressloff-neighbor-243-v1", model_family="bressloff_orientation_hypercolumn",
                  source_key="bressloff-2001", implementation_status="tight N243 neighboring-mode correction",
                  public_claim_level="conditional numerical diagnostic", rights_status="generated summary metrics only",
                  calibration_claim_allowed=False, stability_claim_allowed=False, status=status,
                  n=N, m=M, p=3*N, q=angular_krylov.Q, mu=angular_krylov.MU, bias=angular_krylov.BIAS,
                  shift=list(angular_krylov.SHIFT), aperture_nodes=ORDER, target_residual=TARGET,
                  input=dict(file=field_path.name, sha256=sha256(field_path), shape=list(field.shape), dtype="float64"),
                  saved_mode=dict(file=saved_path.name, sha256=sha256(saved_path), provenance="1.16 angular polish"),
                  warm_start=dict(file=warm_path.name, sha256=sha256(warm_path), provenance="1.16 angular neighbor"),
                  eigenpair=row, centered_real_unit_vector=True,
                  overlap_with_n279=overlap(centered_fourier_pad(tight, 279), reference), comparison=comparison,
                  reference_n279=dict(vector_sha256=ref_pair["vector_sha256"], shifted_rate=ref_pair["shifted_rate"],
                                      metric_residual=ref_pair["independent_check"]["metric_residual"]),
                  output_written=True,
                  evidence=["N243 field, polished mode, warm start, and verified N279 hashes were checked.",
                            "D-metric deflation used ncv=12, tol=2e-12, maxiter=300, and the bounded runtime.",
                            "Projected, original, D-orthogonality, and independent physical/metric checks passed.",
                            "Overlap uses centered Fourier zero-padding from N243 to N279."],
                  unresolved_limits=["One deflated Ritz solve is not a full spectral certificate.",
                                    "The comparison is between targeted finite-grid modes; no continuum or calibration claim follows."],
                  next_discriminating_step="Use an independent k=2 solve or finite-spectrum bound if spectral ordering is required.",
                  reproducible_cli="python tools/bressloff_neighbor_243.py --field Figure38-115/m96-243.npy --saved Figure38-116/angular_polish/tight-243.npy --warm Figure38-116/angular_neighbor/neighbor-243.npy --reference Figure38-117/neighbor_budget/neighbor-279-tight.npy --polish-report reports/bressloff-angular-polish.json --raw-report reports/bressloff-angular-neighbor.json --reference-report reports/bressloff-neighbor-budget.json --out Figure38-118/neighbor_243/neighbor-243-tight.npy --report Figure38-118/neighbor_243/result.json --max-seconds 2700")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("field", "saved", "warm", "reference", "polish-report", "raw-report", "reference-report", "out", "report"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--max-seconds", type=float, default=2700.0)
    args = parser.parse_args()
    result = run(args.field, args.saved, args.warm, args.reference, args.polish_report,
                 args.raw_report, args.reference_report, args.out, args.report, args.max_seconds)
    print(json.dumps({"status": result["status"], "eigenpair": result["eigenpair"]}, indent=2))


if __name__ == "__main__":
    main()
