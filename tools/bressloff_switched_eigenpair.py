"""Independent nonsymmetric ARPACK eigenpair check for the switched N45 field."""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
from scipy.sparse.linalg import LinearOperator, eigs

import bressloff_beyond as beyond
from bressloff_angular_defect import digest
from bressloff_odd_switch import _translations
from bressloff_oversample import Padded, b, independent_rhs


N, M, EXCESS = 45, 48, .10
FACTORS = (3, 5)
SEED = 451015
ARPACK_TOL = 1.e-10
MAXITER = 220


def metric_action(padded, slope, vector, shape):
    return padded.project(slope * padded.lift(vector.reshape(shape))).ravel()


def metric_norm(padded, slope, vector, shape):
    value = float(np.real(vector @ metric_action(padded, slope, vector, shape)))
    if not value > 0:
        raise ArithmeticError("nonpositive slope metric")
    return float(np.sqrt(value))


def normalize_metric(padded, slope, vector, shape):
    return vector / metric_norm(padded, slope, vector, shape)


def finite_difference(padded, field, vector, slope):
    scale = 1.e-5 * max(1., np.linalg.norm(field.ravel()) / max(np.linalg.norm(vector), 1.e-15))
    plus = padded.rhs(field + scale * vector.reshape(field.shape))
    minus = padded.rhs(field - scale * vector.reshape(field.shape))
    fd = ((plus - minus) / (2. * scale)).ravel()
    return float(scale), fd


def solve_one(h, field, factor, seed, rng_seed):
    padded = Padded(h, factor * h.n, EXCESS)
    _, slope = b.response(padded.lift(field), h.bias)
    if not np.isfinite(slope).all() or np.any(slope <= 0):
        raise ValueError("response slope must be finite and positive")
    shape = field.shape

    def jac(vector):
        return padded.derivative(vector.reshape(shape), slope).ravel()

    def shifted(vector):
        # ARPACK solves J+I.  Subtract this identity exactly once below.
        return jac(vector) + vector

    operator = LinearOperator((field.size, field.size), matvec=shifted, dtype=float)
    v0 = np.asarray(seed, dtype=float).copy() if seed is not None else np.random.default_rng(rng_seed).standard_normal(field.size)
    values, vectors = eigs(operator, k=1, which="LR", v0=v0, ncv=12, tol=ARPACK_TOL,
                            maxiter=MAXITER, return_eigenvectors=True)
    value = complex(values[0])
    vector = np.real_if_close(vectors[:, 0], tol=1000)
    if np.iscomplexobj(vector):
        raise ArithmeticError("ARPACK returned a materially complex mode")
    vector = np.asarray(vector, dtype=float)
    vector = normalize_metric(padded, slope, vector, shape)
    rate = float(value.real - 1.)
    residual = float(np.linalg.norm(jac(vector) - rate * vector))
    metric_residual = metric_norm(padded, slope, jac(vector) - rate * vector, shape)
    fd_step, fd_vector = finite_difference(padded, field, vector, slope)
    fd_rayleigh = float(np.real(vector @ metric_action(padded, slope, fd_vector, shape)))
    translations = _translations(field)
    translation_metric_overlaps = [
        float((t @ metric_action(padded, slope, vector, shape)) /
              (metric_norm(padded, slope, t, shape) * metric_norm(padded, slope, vector, shape)))
        for t in translations.T
    ]
    return {
        "response_grid": factor * N,
        "arpack_eigenvalue_of_J_plus_I": [float(value.real), float(value.imag)],
        "rate_after_one_identity_subtraction": rate,
        "eigen_residual_euclidean": residual,
        "eigen_residual_slope_metric": metric_residual,
        "finite_difference_step": fd_step,
        "finite_difference_rayleigh": fd_rayleigh,
        "finite_difference_rayleigh_error": float(abs(fd_rayleigh - rate)),
        "translation_leakage_metric_overlaps": translation_metric_overlaps,
        "translation_leakage_metric_squared": float(sum(x * x for x in translation_metric_overlaps)),
        "arpack": {"which": "LR", "k": 1, "ncv": 12, "tol": ARPACK_TOL, "maxiter": MAXITER,
                   "operator": "v -> Jv + v"},
        "vector": vector,
    }


def analyze(field, expected_sha, growth_report):
    field = np.asarray(field)
    if field.shape != (N, N, M) or not np.isrealobj(field) or not np.isfinite(field).all():
        raise ValueError("expected finite real field with shape (45,45,48)")
    actual_sha = digest(Path(expected_sha)) if isinstance(expected_sha, Path) else expected_sha
    if actual_sha != growth_report["field"]["sha256"]:
        raise ValueError("field SHA does not match the growth report")
    h = beyond.Hexagon("even", N, M)
    checks = {}
    for factor in FACTORS:
        p = Padded(h, factor * N, EXCESS)
        checks[str(factor)] = {
            "stationary_residual": float(np.max(np.abs(p.rhs(field)))),
            "independent_residual": float(np.max(np.abs(independent_rhs(p, field)))),
        }
    first = solve_one(h, field, 3, None, SEED)
    second = solve_one(h, field, 5, first["vector"], SEED + 5)
    v3, v5 = first.pop("vector"), second.pop("vector")
    p3 = Padded(h, 3 * N, EXCESS)
    _, slope3 = b.response(p3.lift(field), h.bias)
    overlap = abs(float(v3 @ metric_action(p3, slope3, v5, field.shape)))
    return {
        "format": "bressloff-switched-eigenpair-v1",
        "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001",
        "implementation_status": "bounded nonsymmetric ARPACK actual eigenpair at fixed switched field",
        "public_claim_level": "finite-field positive-eigenpair diagnostic; not a maximum-spectrum claim",
        "calibration_claim_allowed": False,
        "rights_status": "generated summary metrics only",
        "field": {"shape": list(field.shape), "sha256": actual_sha,
                  "rms": float(np.sqrt(np.mean(field * field)))},
        "retained_grid": N, "orientations": M, "bias": .01, "excess": EXCESS,
        "physical_checks": checks,
        "eigenpairs": {"three_n": first, "five_n": second,
                       "cross_resolution_metric_overlap": overlap},
        "evidence": "The positive rate is an actual converged ARPACK eigenpair witness. It is a lower witness for the spectral maximum, not the maximum itself; no near-onset mode identity is assumed.",
        "limits": [
            "ARPACK computes one right eigenpair seeded at 3N and reused at 5N; spectrum coverage and maximality are not claimed.",
            "The centered nonlinear finite-difference Rayleigh check is local and does not prove a global branch result.",
            "3N/5N and the physical residual controls remain finite response-sampling diagnostics.",
        ],
        "next_discriminating_step": "Repeat this same right-eigenpair check from an independently seeded 3N vector and compare the positive pair only after both residuals and nonlinear checks remain small; do not identify it with a near-onset mode from another calculation.",
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--field", type=Path, required=True)
    cli.add_argument("--growth-report", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    marker = os.environ.get("BRESSLOFF_PAUSE_MARKER")
    if marker and Path(marker).exists():
        raise SystemExit("pause marker present; refusing to launch")
    growth = json.loads(args.growth_report.read_text(encoding="utf-8"))
    expected_sha = digest(args.field)
    with TemporaryDirectory(prefix="bressloff-switched-eigenpair-") as temp:
        Path(temp, "progress.log").write_text("starting bounded ARPACK eigenpair\n", encoding="utf-8")
        field = np.load(args.field, allow_pickle=False)
        report = analyze(field, expected_sha, growth)
        Path(temp, "progress.log").write_text("completed 3N then seeded 5N\n", encoding="utf-8")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
