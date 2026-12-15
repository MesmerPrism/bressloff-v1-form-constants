"""Resolve the neighboring M96 angular mode by D-metric deflation."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np
from scipy.sparse.linalg import LinearOperator, eigs, ArpackNoConvergence

import bressloff_angular_krylov as angular_krylov

REPORTS = Path(__file__).resolve().parents[1]/"reports"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def d_inner(a, b, d_a=None):
    """Real slope-metric product; d_a may be a precomputed D*a."""
    return float(np.vdot(d_a if d_a is not None else a, b).real)


def projected_apply(op, saved, d_saved, denom, value):
    """Apply P_D A, with P_D removing the saved mode in the D metric."""
    raw = op.apply(value)
    coefficient = d_inner(saved, raw, d_saved) / denom
    return raw - coefficient * saved.reshape(raw.shape)


def check_neighbor(doc, source, output):
    pair = doc["eigenpair"]
    if (doc["status"] != "converged" or sha256(source) != doc["input"]["sha256"]
            or sha256(output) != pair["vector_sha256"]):
        raise ValueError("unmatched neighboring mode")
    field, v = (np.load(path, allow_pickle=False) for path in (source, output))
    check = angular_krylov.verify_vector(field, v, pair["shifted_rate"])
    if (not np.isfinite(check["metric_residual"]) or check["metric_residual"] >= abs(pair["shifted_rate"])
            or abs(check["physical_residual"]-pair["original_full_unprojected_residual"]) > 1e-12):
        raise ValueError("neighbor failed physical verification")
    pair["independent_check"] = check


def run(source, saved_path, output, report_path, max_seconds=1500., ncv=10):
    source, saved_path, output, report_path = map(Path, (source, saved_path, output, report_path))
    n = angular_krylov.SOURCE_GRID.get(sha256(source))
    if n not in (243,279):
        raise ValueError("input hash does not match an M96 field")
    filename = "bressloff-angular-krylov" + ("-fine" if n==279 else "") + ".json"
    prior = json.loads((REPORTS/filename).read_bytes())
    if sha256(saved_path) != prior["eigenpair"]["vector_sha256"]:
        raise ValueError("saved Krylov hash does not match the verified 1.15 vector")
    field = np.load(source, allow_pickle=False)
    saved = np.load(saved_path, allow_pickle=False)
    if field.shape != (n,n,96) or saved.shape != (n,n,96):
        raise ValueError("expected matched M96 arrays")
    op = angular_krylov.AngularKrylov(field, max_seconds=max_seconds)
    size = int(np.prod(op.shape))
    saved = np.asarray(saved, dtype=float)
    saved /= np.linalg.norm(saved)
    d_saved = op.multiply(saved).ravel()
    saved = saved.ravel()
    denom = d_inner(saved, saved, d_saved)
    if not np.isfinite(denom) or denom <= 0:
        raise ArithmeticError("saved-mode D norm is not positive")
    def apply(value):
        return projected_apply(op, saved, d_saved, denom, value)
    linear = LinearOperator((size, size), matvec=apply, dtype=float)
    seed = angular_krylov.translation_seed(field, op.shape)
    seed -= d_inner(saved, seed, d_saved) / denom * saved.ravel()
    seed /= np.linalg.norm(seed)
    status = "not_converged"
    values, vectors = [], []
    try:
        values, vectors = eigs(linear, k=1, which="LR", ncv=ncv, tol=2e-8,
                               maxiter=100, v0=seed)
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
        vector -= d_inner(saved, vector, d_saved) / denom * saved.ravel()
        vector /= np.linalg.norm(vector)
        op.max_seconds = float("inf")
        projected_residual = float(np.linalg.norm(linear @ vector - value * vector))
        unprojected = op.apply(vector) - value * vector
        original_residual = float(np.linalg.norm(unprojected))
        d_vector = op.multiply(vector.reshape(op.shape))
        orthogonality = abs(d_inner(saved, vector, d_saved)) / np.sqrt(denom * d_inner(vector, vector, d_vector))
        d_norm = d_inner(vector, vector, d_vector)
        row = dict(eigenvalue_two_I_plus_J=[float(value.real), float(value.imag)],
                   shifted_rate=float(value.real - op.identity_shift),
                   projected_residual=projected_residual,
                   original_full_unprojected_residual=original_residual,
                   d_weighted_orthogonality=float(orthogonality),
                   saved_mode_d_norm=float(denom), neighbor_mode_d_norm=float(d_norm),
                   vector_norm=float(np.linalg.norm(vector)))
        if status == "converged" and original_residual < 1e-7 and orthogonality < 1e-8:
            output.parent.mkdir(parents=True, exist_ok=True)
            np.save(output, vector.reshape(op.shape), allow_pickle=False)
            row["vector_sha256"] = sha256(output)
            written = True
        elif status == "converged":
            status = "failed_unprojected_or_orthogonality_check"
    saved_rate = prior["eigenpair"]["shifted_rate"]
    neighbor_rate = None if row is None else row["shifted_rate"]
    gap = None if neighbor_rate is None else float(saved_rate - neighbor_rate)
    report = dict(format="bressloff-angular-neighbor-v1", model_family="bressloff_orientation_hypercolumn",
                  source_key="bressloff-2001", implementation_status=f"bounded N{n} neighboring-mode solve",
                  public_claim_level="conditional numerical diagnostic", rights_status="generated summary metrics only",
                  calibration_claim_allowed=False, stability_claim_allowed=False, status=status,
                  input=dict(file=source.name, sha256=sha256(source), shape=list(field.shape), dtype="float64"),
                  saved_mode=dict(file=saved_path.name, sha256=sha256(saved_path), rate=saved_rate,
                                  provenance="reports/"+filename),
                  n=n, m=96, p=3*n, q=angular_krylov.Q, mu=angular_krylov.MU, bias=angular_krylov.BIAS,
                  shift=list(angular_krylov.SHIFT), aperture_nodes=angular_krylov.ORDERS[n],
                  deflation_metric="D = retained 3N response slope; real D-inner product",
                  ncv=ncv, maxiter=100, seed="translation combination with deterministic noise, projected in D metric",
                  eigenpair=row, observed_pair=dict(saved_rate=saved_rate, neighbor_rate=neighbor_rate, observed_gap=gap,
                                                    interpretation="observed pair only; not a proof of spectral dominance"),
                  output_written=written,
                  evidence=["Both input hashes checked before construction.",
                            "Saved mode was Euclidean-normalized and D-deflated before ARPACK.",
                            "The reported residual is recomputed for the original unprojected operator."],
                  unresolved_limits=["One deflated Ritz solve does not certify the full spectrum.",
                                    "The observed gap is not a spectral-dominance proof.",
                                    "No stability, continuum, or calibration claim follows."],
                  next_discriminating_step="Use an independent k=2 solve or a certified finite-spectrum bound to test spectral dominance.",
                  reproducible_cli=f"python tools/bressloff_angular_neighbor.py --input Figure38-115/m96-{n}.npy --saved Figure38-115/krylov-{n}.npy --out replay/neighbor-{n}.npy --report replay/neighbor-{n}.json --max-seconds {max_seconds:g}")
    if written:
        del linear, op
        check_neighbor(report, source, output)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--saved", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--max-seconds", type=float, default=1500.)
    parser.add_argument("--ncv", type=int, default=10)
    args = parser.parse_args()
    print(json.dumps(run(args.input, args.saved, args.out, args.report, args.max_seconds, args.ncv), indent=2))


if __name__ == "__main__":
    main()
