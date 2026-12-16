"""Finite zero-shift N27/M96 physical Schur reduction."""
import argparse
import hashlib
import json
import os
from pathlib import Path

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np
from scipy.signal import resample
from scipy.linalg import eigh
from scipy.sparse.linalg import LinearOperator, cg

import bressloff_angular_correct as ac
from bressloff_angular_defect import physical_local
from bressloff_angular_rate import BIAS, MU, Q, make_diagonal
from bressloff_continuum import schedule
from bressloff_exchange import response
from bressloff_schur_gap import (
    coupling_sigma_from_gram, generalized_lower_bound, ritz_upper_bound,
)
from bressloff_schur_action import exceptional_angular_basis, sha256, stationary_components

EXPECTED_SOURCE_SHA256 = "569ad5d6609f79449f643dd993d4419327634b4861c675e63600cfe0904f020d"


def third_eigenvalue(values):
    values = np.sort(np.asarray(values, dtype=float))
    if values.size < 3:
        raise ValueError("need at least three eigenvalues")
    return float(values[2])


def expected_source(path, expected_hash=EXPECTED_SOURCE_SHA256):
    observed = sha256(path)
    if observed != expected_hash:
        raise ValueError(f"source hash mismatch: {observed}")
    return observed


def stationary_rows(field):
    n = field.shape[0]
    diagonal, local, order = stationary_components(n)
    rows = {}
    for factor in (5, 7):
        value = ac.rhs(field, n, factor * n, Q, MU, BIAS, diagonal, local)
        rows[str(factor)] = {
            "max": float(np.max(np.abs(value))),
            "rms": float(np.sqrt(np.mean(value * value))),
            "response_grid": factor * n, "spatial_band": n,
            "aperture_nodes": order, "finite": bool(np.isfinite(value).all()),
        }
    return rows


def check_stationary(rows):
    for key in ("5", "7"):
        row = rows.get(key, {})
        if row.get("finite") is not True or not 0 <= row["rms"] <= row["max"] <= 1e-12:
            raise ValueError(f"{key}N stationary residual outside tolerance")


class N27FourierOperator:
    """The repository Fourier operator with the N27 guard supplied locally."""
    def __init__(self, field, shift=(0.0, 0.0)):
        n, width, m = field.shape
        if (n, width, m) != (27, 27, 96):
            raise ValueError("expected N27/M96 field")
        if not np.isrealobj(field) or not np.isfinite(field).all():
            raise ValueError("invalid real field")
        self.n, self.m, self.size = n, m, n * n
        self.field = field
        self.shift = tuple(shift)
        self.order = int(schedule(Q, n)["nodes"])
        self.diagonal = make_diagonal(n, m, Q, self.shift, self.order).reshape(n * n, m)
        self.local = physical_local(m)
        self.basis = exceptional_angular_basis(m)
        p = 5 * n
        lifted = resample(
            resample(field, p, axis=0), p, axis=1)
        slope = response(lifted, BIAS)[1]
        self.lower, self.upper = float(slope.min()), float(slope.max())
        phi = np.fft.fft2(slope, axes=(0, 1), norm="forward")
        if float(np.max(abs(phi.imag))) > 1e-13 or self.lower <= 0:
            raise ValueError("invalid slope for a real Fourier calculation")
        self.k = np.rint(np.fft.fftfreq(n) * n).astype(int)
        i, j = [x.ravel() for x in np.meshgrid(self.k, self.k, indexing="ij")]
        ix, iy = (i[:, None] - i) % p, (j[:, None] - j) % p
        self.blocks = np.ascontiguousarray(phi.real[ix, iy, :].transpose(2, 0, 1))

    def S(self, x):
        return (self.blocks @ x.T[..., None])[..., 0].T

    def H(self, x):
        sx = self.S(x)
        return self.S(x - MU * (sx * self.diagonal + sx @ self.local))

    def high(self, x):
        return x - (x @ self.basis) @ self.basis.T


def high_bound(op):
    a, b = op.lower, op.upper
    delta = 0.33
    c = float(np.linalg.eigvalsh(op.local - delta * (op.basis @ op.basis.T))[-1])
    leak = min(1.0, (b - a) / (2 * a))
    upper = float(np.max(op.diagonal))
    margin = 1 / b - MU * (c + delta * leak * leak + upper)
    if margin <= 0:
        raise ArithmeticError("complementary lower bound inconclusive")
    d_norm = float(np.linalg.norm(op.local, ord=2) + abs(op.diagonal).max())
    return {"slope_range": [a, b], "low_leakage": leak, "local_bound": c,
            "delta": delta, "lateral_upper": upper, "coercivity": a * a * margin,
            "norm_bound": b + MU * b * b * d_norm}


def _pause_check(work):
    for marker in (work.parent.parent / "Figure38-122" / "PAUSE", work.parent / "PAUSE"):
        if marker.exists():
            raise RuntimeError(f"PAUSE marker appeared: {marker.name}")


def _checkpoint(path, field_path, shape, width, retained):
    meta = path.with_suffix(path.suffix + ".json")
    expected_bytes = width * retained * 8
    field_hash = sha256(field_path)
    if path.exists():
        if path.stat().st_size != expected_bytes or not meta.exists():
            raise ValueError("reconstruction checkpoint shape/metadata mismatch")
        info = json.loads(meta.read_text(encoding="utf-8"))
        if info.get("field_sha256") != field_hash or info.get("shape") != [width, retained]:
            raise ValueError("reconstruction checkpoint provenance mismatch")
        if info.get("reconstruction_sha256") != sha256(path):
            raise ValueError("reconstruction checkpoint hash mismatch")
        count = info.get("columns")
        if type(count) is not int or not 0 <= count <= retained:
            raise ValueError("invalid completed column count")
        return np.memmap(path, mode="r+", dtype=np.float64, shape=(width, retained)), count
    path.parent.mkdir(parents=True, exist_ok=True)
    return np.memmap(path, mode="w+", dtype=np.float64, shape=(width, retained)), 0


def analyze(field, field_path, work):
    _pause_check(work)
    stationary = stationary_rows(field)
    check_stationary(stationary)
    op = N27FourierOperator(field)
    size, m, retained, width = op.size, op.m, 2 * op.size, op.size * op.m
    bound = high_bound(op)
    def apply(flat):
        value = flat.reshape(size, m)
        return op.high(op.H(op.high(value))).ravel()
    linear = LinearOperator((width, width), matvec=apply, dtype=float)
    work.mkdir(parents=True, exist_ok=True)
    reconstruction_path = work / "N27-high-reconstruction.dat"
    reconstruction, resume = _checkpoint(reconstruction_path, field_path, field.shape, width, retained)
    schur = np.empty((retained, retained), dtype=float)
    relative, absolute = [], []
    for col in range(retained):
        _pause_check(work)
        lifted = np.zeros((size, m), dtype=float)
        lifted[col // 2] = op.basis[:, col % 2]
        rhs = op.high(op.H(lifted))
        if col < resume:
            z = reconstruction[:, col].reshape(size, m).copy()
        else:
            solution, info = cg(linear, rhs.ravel(), rtol=1e-11, atol=0.0, maxiter=160)
            if info != 0:
                raise ArithmeticError(f"high reconstruction CG failed at {col}: {info}")
            z = op.high(solution.reshape(size, m))
            reconstruction[:, col] = z.ravel()
        residual = float(np.linalg.norm(op.high(op.H(z)) - rhs))
        absolute.append(residual)
        relative.append(residual / max(float(np.linalg.norm(rhs)), 1e-300))
        image = op.H(lifted - z)
        schur[:, col] = (image @ op.basis).ravel()
        if col + 1 > resume and (col % 10 == 0 or col + 1 == retained):
            reconstruction.flush()
            info = {"field_sha256": sha256(field_path), "shape": [width, retained],
                    "columns": col + 1, "reconstruction_sha256": sha256(reconstruction_path)}
            metadata = reconstruction_path.with_suffix(".dat.json")
            temporary = metadata.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
            temporary.replace(metadata)
            (work / "status.txt").write_text(
                f"running; pid={os.getpid()}; columns={col + 1}/{retained}; results=N27 columns\n",
                encoding="utf-8")
    reconstruction.flush()
    gram = np.asarray(reconstruction.T @ reconstruction)
    coupling_sigma = coupling_sigma_from_gram(gram)
    schur = (schur + schur.T) / 2
    values, vectors = np.linalg.eigh(schur)
    action_residual = float(np.linalg.norm(absolute) * bound["norm_bound"] / bound["coercivity"])
    diagonalization = float(np.linalg.norm(schur @ vectors - vectors * values))
    uncertainty = action_residual + diagonalization
    sigma_uncertainty = float(np.sqrt(retained) * max(absolute) / bound["coercivity"])
    sigma_upper = coupling_sigma + sigma_uncertainty
    metric = np.empty_like(schur)
    for col in range(retained):
        lifted = np.zeros((size, m), dtype=float)
        lifted[col // 2] = op.basis[:, col % 2]
        metric[:, col] = (op.S(lifted) @ op.basis).ravel()
    metric = (metric + metric.T) / 2
    metric_eigs = np.linalg.eigvalsh(metric)
    generalized = eigh(schur, metric, check_finite=True, driver="gvd")[0]
    ordinary_third = third_eigenvalue(values)
    generalized_third = third_eigenvalue(generalized)
    ritz = ritz_upper_bound(op, reconstruction, vectors[:, :3])
    lower = generalized_lower_bound(ordinary_third, uncertainty, bound["coercivity"],
                                   op.upper, (1 + sigma_upper) ** 2)
    return {
        "label": "N27", "n": 27, "m": 96, "response_grid": 135,
        "aperture_nodes": op.order, "slope_range": [op.lower, op.upper],
        "stationary_5n_7n": stationary, "high_coercivity_bound": bound,
        "high_reconstruction": {"max_relative_residual": max(relative),
            "max_absolute_residual": max(absolute), "coupling_sigma_max_CinvB": coupling_sigma,
            "coupling_sigma_residual_uncertainty": sigma_uncertainty,
            "coupling_sigma_upper": sigma_upper, "coupling_factor_(1+sigma)^2": (1 + sigma_upper) ** 2,
            "gram_trace": float(np.trace(gram)), "reconstruction_path": reconstruction_path.name},
        "schur_eigenvalues": values.tolist(), "generalized_H_vs_S_eigenvalues": generalized.tolist(),
        "ordinary_third_schur_eigenvalue_after_two": ordinary_third,
        "third_generalized_eigenvalue_after_two": generalized_third,
        "ordinary_schur_excluded_modes": 2,
        "three_mode_ritz_upper_bound_full_minus_J": ritz[0], "three_mode_ritz_values": ritz[1],
        "three_mode_ritz_metric_min": ritz[2], "three_mode_ritz_rank": ritz[3],
        "error_budget": {"action_error": action_residual, "diagonalization_residual": diagonalization,
                          "combined": uncertainty, "metric_min": float(metric_eigs.min()),
                          "metric_max": float(metric_eigs.max())},
        "conditional_full_minus_J_lower_bound_after_two": lower,
    }


def run(source, work, out):
    work.mkdir(parents=True, exist_ok=True)
    _pause_check(work)
    source_hash = expected_source(source)
    field = np.load(source, allow_pickle=False)
    if field.shape != (27, 27, 96) or not np.isfinite(field).all() or not np.any(field):
        raise ValueError("invalid N27/M96 source field")
    row = analyze(field, source, work)
    report = {"format": "bressloff-schur-27-v1", "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001", "implementation_status": "complete finite N27 zero-shift physical Schur reduction",
        "public_claim_level": "finite conditional numerical diagnostic", "rights_status": "generated summary metrics only",
        "calibration_claim_allowed": False, "stability_claim_allowed": False, "q": Q, "mu": MU, "bias": BIAS,
        "source": {"path": "Figure38-121/gap_scan/corrected-n27-5n.npy", "shape": list(field.shape), "sha256": source_hash},
        "row": row, "limits": ["N27/M96 and zero shift only; no global or continuum stability claim.",
            "The conditional lower bound uses the same finite sampled Schur/coercivity logic as the N21 audit.",
            "The three-vector Ritz value is an upper bound for the finite full generalized pair."],
        "reproducible_cli": "python tools/bressloff_schur_27.py --source Figure38-121/gap_scan/corrected-n27-5n.npy --work Figure38-123/schur_27 --out reports/bressloff-schur-27.json"}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (work / "status.txt").write_text(f"finished; pid={os.getpid()}; columns=1458/1458; results=verified\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.source, args.work, args.out)
