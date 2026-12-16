"""Zero-shift third Schur eigenvalue and congruent generalized-gap audit."""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from scipy.linalg import eigh
from scipy.sparse.linalg import LinearOperator, cg, eigsh

import bressloff_angular_correct as ac
from bressloff_angular_rate import BIAS, MU, Q
from bressloff_schur_spectrum import FourierOperator, high_bound
from bressloff_schur_action import stationary_components, sha256


def third_eigenvalue(values):
    values = np.sort(np.asarray(values, dtype=float))
    if values.size < 3:
        raise ValueError("need at least three eigenvalues")
    return float(values[2])


def coupling_sigma_from_gram(gram):
    gram = np.asarray(gram, dtype=float)
    return float(np.sqrt(max(np.linalg.eigvalsh((gram + gram.T) / 2).max(), 0.0)))


def generalized_lower_bound(third, error, high_coercivity, slope_upper, coupling_factor):
    """Conservative full -J lower bound after excluding two modes."""
    return float(min(third - error, high_coercivity) /
                 max(slope_upper * coupling_factor, 1e-300))


def ritz_upper_bound(op, reconstruction, schur_vectors):
    """Return the largest generalized Ritz value on a three-vector lift."""
    vectors = np.asarray(schur_vectors, dtype=float)
    if vectors.ndim != 2 or vectors.shape[1] != 3 or vectors.shape[0] != 2 * op.size:
        raise ValueError("Ritz space must contain exactly three retained vectors")
    if np.linalg.matrix_rank(vectors) != 3:
        raise ValueError("Ritz retained vectors are rank deficient")
    retained = np.empty((op.size, op.m, 3), dtype=float)
    high = np.empty_like(retained)
    for j in range(3):
        retained[:, :, j] = vectors[:, j].reshape(op.size, 2) @ op.basis.T
        high[:, :, j] = (reconstruction @ vectors[:, j]).reshape(op.size, op.m)
        high[:, :, j] = op.high(high[:, :, j])
    full = retained - high
    hcols = np.column_stack([op.H(full[:, :, j]).ravel() for j in range(3)])
    scols = np.column_stack([op.S(full[:, :, j]).ravel() for j in range(3)])
    hgram = (full.reshape(-1, 3).T @ hcols + hcols.T @ full.reshape(-1, 3)) / 2
    sgram = (full.reshape(-1, 3).T @ scols + scols.T @ full.reshape(-1, 3)) / 2
    metric_eigs = np.linalg.eigvalsh(sgram)
    if metric_eigs.min() <= 1e-12:
        raise ArithmeticError("Ritz metric is not positive definite")
    values = eigh(hgram, sgram, check_finite=True, driver="gvd")[0]
    return float(values[-1]), values.tolist(), float(metric_eigs.min()), float(np.linalg.matrix_rank(full.reshape(-1, 3)))


def _checkpoint(field_path, path, shape, retained_size, width, work):
    """Open a reconstruction only after explicit provenance/content guards."""
    metadata_path = path.with_suffix(path.suffix + ".json")
    expected_bytes = width * retained_size * np.dtype(np.float64).itemsize
    field_hash = sha256(field_path)
    if path.exists():
        if path.stat().st_size != expected_bytes:
            raise ValueError(f"reconstruction size mismatch: {path.name}")
        if not metadata_path.exists():
            metadata_path.write_text(json.dumps({
                "field_sha256": field_hash, "field_shape": list(shape),
                "reconstruction_shape": [width, retained_size], "dtype": "float64",
                "reconstruction_sha256": sha256(path), "checkpoint": "verified-import"
            }, indent=2) + "\n", encoding="utf-8")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        required = {"field_sha256", "field_shape", "reconstruction_shape", "dtype", "reconstruction_sha256"}
        if not required.issubset(metadata) or metadata["field_sha256"] != field_hash:
            raise ValueError(f"reconstruction provenance mismatch: {path.name}")
        if metadata["field_shape"] != list(shape) or metadata["reconstruction_shape"] != [width, retained_size] or metadata["dtype"] != "float64":
            raise ValueError(f"reconstruction shape/dtype mismatch: {path.name}")
        if metadata["reconstruction_sha256"] != sha256(path):
            raise ValueError(f"reconstruction content hash mismatch: {path.name}")
        return np.memmap(path, mode="r+", dtype=np.float64, shape=(width, retained_size)), True, metadata_path
    path.parent.mkdir(parents=True, exist_ok=True)
    return np.memmap(path, mode="w+", dtype=np.float64, shape=(width, retained_size)), False, metadata_path


def stationary_defects(field):
    n = field.shape[0]
    diagonal, local, order = stationary_components(n)
    rows = {}
    for factor in (5, 7):
        rows[str(factor)] = {
            "max": float(np.max(np.abs(ac.rhs(field, n, factor*n, Q, MU, BIAS, diagonal, local)))),
            "rms": float(np.sqrt(np.mean(ac.rhs(field, n, factor*n, Q, MU, BIAS, diagonal, local)**2))),
            "response_grid": factor*n, "spatial_band": n, "aperture_nodes": order,
        }
    return rows


def _translation_basis(op):
    coeff = np.fft.fft2(op.field, axes=(0, 1), norm="forward").real
    vectors = []
    for k in (op.k[:, None, None], op.k[None, :, None]):
        vectors.append(((k * coeff).reshape(op.size, op.m) @ op.basis).ravel())
    pair = np.column_stack(vectors)
    if np.linalg.matrix_rank(pair) != 2:
        raise ValueError("translation pair is rank deficient")
    return np.linalg.qr(pair)[0]


def analyze(field, field_path, label, work, pause, prior_values=None):
    op = FourierOperator(field, (0.0, 0.0))
    n, m, size = op.n, op.m, op.size
    retained_size = 2 * size
    width = size * m
    bound = high_bound(op)
    def high_apply(flat):
        value = flat.reshape(size, m)
        return op.high(op.H(op.high(value))).ravel()
    high_linear = LinearOperator((width, width), matvec=high_apply, dtype=float)
    reconstruction_path = work / f"{label}-high-reconstruction.dat"
    resume = 0
    status_text = (work / "status.txt").read_text(encoding="utf-8") if reconstruction_path.exists() else ""
    match = re.search(rf"iterations=(\d+); results={label} columns", status_text)
    if match:
        resume = min(int(match.group(1)), retained_size)
    elif label == "N15" and "results=N21 columns" in status_text:
        # N15 completed before the status stream moved to the N21 pass.
        resume = retained_size
    elif "results=verified" in status_text:
        resume = retained_size
    reconstruction, checkpoint_exists, metadata_path = _checkpoint(
        field_path=field_path, path=reconstruction_path,
        shape=field.shape, retained_size=retained_size, width=width, work=work)
    schur = np.empty((retained_size, retained_size), dtype=float)
    residuals, absolute_residuals = [], []
    for col in range(retained_size):
        if pause.exists():
            raise RuntimeError("PAUSE marker appeared")
        lifted = np.zeros((size, m), dtype=float)
        lifted[col // 2] = op.basis[:, col % 2]
        rhs = op.high(op.H(lifted))
        if checkpoint_exists and col < resume:
            z = reconstruction[:, col].reshape(size, m).copy()
        else:
            solution, info = cg(high_linear, rhs.ravel(), rtol=1e-11, atol=0.0, maxiter=160)
            if info != 0:
                raise ArithmeticError(f"high reconstruction CG failed at {col}: {info}")
            z = op.high(solution.reshape(size, m))
            reconstruction[:, col] = z.ravel()
        absolute = float(np.linalg.norm(op.high(op.H(z)) - rhs))
        absolute_residuals.append(absolute)
        residuals.append(absolute / max(np.linalg.norm(rhs), 1e-300))
        image = op.H(lifted - z)
        schur[:, col] = (image @ op.basis).ravel()
        if col % 10 == 0:
            (work / "status.txt").write_text(
                f"running; pid={os.getpid()}; iterations={col+1}; results={label} columns\n",
                encoding="utf-8")
    reconstruction.flush()
    metadata_path.write_text(json.dumps({
        "field_sha256": sha256(field_path), "field_shape": list(field.shape),
        "reconstruction_shape": [width, retained_size], "dtype": "float64",
        "reconstruction_sha256": sha256(reconstruction_path), "checkpoint": "verified-complete"
    }, indent=2) + "\n", encoding="utf-8")
    gram = np.asarray(reconstruction.T @ reconstruction)
    coupling_sigma = coupling_sigma_from_gram(gram)
    schur = (schur + schur.T) / 2
    values, vectors = np.linalg.eigh(schur)
    metric = np.empty_like(schur)
    for col in range(retained_size):
        lifted = np.zeros((size, m), dtype=float)
        lifted[col // 2] = op.basis[:, col % 2]
        metric[:, col] = (op.S(lifted) @ op.basis).ravel()
    metric = (metric + metric.T) / 2
    generalized, genvec = eigh(schur, metric)
    third = third_eigenvalue(generalized)
    metric_eigs = np.linalg.eigvalsh(metric)
    action_error = float(np.linalg.norm(absolute_residuals) * bound["norm_bound"] / bound["coercivity"])
    diagonalization_residual = float(np.linalg.norm(schur @ vectors - vectors * values))
    uncertainty = action_error + diagonalization_residual
    sigma_residual_uncertainty = float(np.sqrt(retained_size) * max(absolute_residuals) /
                                       max(bound["coercivity"], 1e-300))
    coupling_sigma_upper = coupling_sigma + sigma_residual_uncertainty
    coupling_factor = (1.0 + coupling_sigma_upper) ** 2
    ordinary_third = third_eigenvalue(values)
    ritz_upper, ritz_values, ritz_metric_min, ritz_rank = ritz_upper_bound(
        op, reconstruction, vectors[:, :3])
    lower = generalized_lower_bound(ordinary_third, uncertainty, bound["coercivity"],
                                    op.upper, coupling_factor)
    translation = _translation_basis(op)
    translation_schur_residual = float(np.linalg.norm(schur @ translation) /
                                      max(np.linalg.norm(translation), 1e-300))
    row = {
        "label": label, "n": n, "m": m, "response_grid": 5*n,
        "aperture_nodes": op.order, "slope_range": [op.lower, op.upper],
        "stationary_5n_7n": stationary_defects(field),
        "high_coercivity_bound": bound,
        "high_reconstruction": {"max_relative_residual": max(residuals),
                                "coupling_sigma_max_CinvB": coupling_sigma,
                                "coupling_sigma_residual_uncertainty": sigma_residual_uncertainty,
                                "coupling_sigma_upper": coupling_sigma_upper,
                                "coupling_factor_(1+sigma)^2": coupling_factor,
                                "gram_trace": float(np.trace(gram)),
                                "reconstruction_path": reconstruction_path.name},
        "schur_eigenvalues": values.tolist(), "generalized_H_vs_S_eigenvalues": generalized.tolist(),
        "ordinary_third_schur_eigenvalue_after_two": ordinary_third,
        "ordinary_schur_excluded_modes": 2,
        "ordinary_schur_minmax_statement": "The first two ordinary Schur eigenvalues are excluded; lambda_3 is the min-max value on the retained Schur matrix.",
        "third_generalized_eigenvalue_after_two": third,
        "three_mode_ritz_upper_bound_full_minus_J": ritz_upper,
        "three_mode_ritz_values": ritz_values,
        "three_mode_ritz_metric_min": ritz_metric_min,
        "three_mode_ritz_rank": ritz_rank,
        "translation_pair_schur_residual": translation_schur_residual,
        "error_budget": {"action_error": action_error, "diagonalization_residual": diagonalization_residual,
                         "combined": uncertainty, "metric_min": float(metric_eigs.min()),
                         "metric_max": float(metric_eigs.max())},
        "conditional_full_minus_J_lower_bound_after_two": lower,
        "prior_ordinary_schur_values": prior_values,
    }
    if prior_values is not None:
        row["prior_ordinary_third_difference"] = float(ordinary_third - third_eigenvalue(prior_values))
    if n == 15:
        def mv(flat):
            return op.H(flat.reshape(size, m)).ravel()
        full = LinearOperator((width, width), matvec=mv, dtype=float)
        v0 = np.ones(width, dtype=float) / np.sqrt(width)
        near, nearvec = eigsh(full, k=4, which="SA", v0=v0, ncv=48, tol=1e-10, maxiter=400)
        row["nearby_full_H_eigenvalues"] = near.tolist()
        row["nearby_full_H_residuals"] = [float(np.linalg.norm(mv(nearvec[:,i])-near[i]*nearvec[:,i]))
                                            for i in range(nearvec.shape[1])]
    del reconstruction
    return row


def run(n15_field, n21_field, work, out, prior_report=None):
    work.mkdir(parents=True, exist_ok=True)
    pause = work.parent / "PAUSE"
    status = work / "status.txt"
    if pause.exists():
        raise RuntimeError("PAUSE marker present before launch")
    if not any(work.glob("*-high-reconstruction.dat")):
        status.write_text(f"started; pid={os.getpid()}; iterations=0; results=loading\n", encoding="utf-8")
    fields = {}
    for label, path, expected in (("N15", n15_field, (15,15,96)), ("N21", n21_field, (21,21,96))):
        value = np.load(path, allow_pickle=False)
        if value.shape != expected or not np.isfinite(value).all() or not np.any(value):
            raise ValueError(f"invalid {label} field")
        fields[label] = value
    prior_values = None
    if prior_report is not None and Path(prior_report).exists():
        document = json.loads(Path(prior_report).read_bytes())
        prior_values = document.get("sectors", {}).get("zero", {}).get("eigenvalues")
        for prior_row in document.get("rows", []):
            if prior_row.get("label") == "N15":
                prior_values = prior_row.get("schur_eigenvalues")
                break
    row15 = analyze(fields["N15"], n15_field, "N15", work, pause, prior_values)
    # Keep the N21 checkpoint discoverable after the resumed N15 pass.  The
    # existing N21 memmap may already contain its first completed columns.
    n21_match = re.search(r"iterations=(\d+); results=N21 columns", status.read_text())
    n21_done = int(n21_match.group(1)) if n21_match else 0
    status.write_text(f"running; pid={os.getpid()}; iterations={n21_done}; results=N21 columns\n")
    row21 = analyze(fields["N21"], n21_field, "N21", work, pause)
    rows = [row15, row21]
    report = {
        "format":"bressloff-schur-gap-v1", "model_family":"bressloff_orientation_hypercolumn",
        "source_key":"bressloff-2001", "implementation_status":"zero-shift third ordinary Schur gap with streamed high reconstruction and Ritz bracket",
        "public_claim_level":"finite N15/N21 diagnostic; conditional lower bound only", "rights_status":"generated summary metrics only",
        "calibration_claim_allowed":False, "stability_claim_allowed":False,
        "congruence":"For physical perturbations H=-S J. The retained physical variables and E=S^-1-MU D differ by this congruence. The generalized pair (H,S) reports the physical-coordinate scale; it is not identified with the projected inverse slope or with the full operator without the stated bounds.",
        "excluded_modes":"The first two ORDINARY Schur eigenvalues are excluded. The third ordinary value is the retained-space min-max eigenvalue. The three-vector lifted Ritz maximum is an upper bound for the third full generalized (H,S) eigenvalue; the coercivity/coupling expression is a separate conditional lower bound.",
        "fields":{"N15":{"path":"Figure38-120/schur_spectrum/corrected-n15-5n.npy","sha256":sha256(n15_field)},"N21":{"path":"Figure38-120/schur_refinement/corrected-n21-5n.npy","sha256":sha256(n21_field)}},
        "rows":rows,
        "comparison":"The N99 conditional 0.0015 annulus gap is a different grid and argument. N21 being below 0.0015 does not falsify it or this result; the grids, discretizations, and proof conditions differ.",
        "limits":["N15 comparison uses only the prior ORDINARY Schur spectrum; no generalized value is used in the difference.","The high lower bound is conditional on sampled slope/coercivity bounds and finite reconstruction residuals.","The three-mode Ritz result is an upper bound for the full generalized pair, not a continuum or compressed-translation gap.","No calibration, continuum, Floquet, or full stability claim follows."],
        "reproducible_cli":"$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:PYTHONPATH='tools'; python tools/bressloff_schur_gap.py --n15-field Figure38-120/schur_spectrum/corrected-n15-5n.npy --n21-field Figure38-120/schur_refinement/corrected-n21-5n.npy --work Figure38-121/schur_gap --out reports/bressloff-schur-gap.json --prior-report reports/bressloff-schur-spectrum.json"
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    status.write_text(f"finished; pid={os.getpid()}; iterations={len(rows)}; results=verified\n", encoding="utf-8")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n15-field",type=Path,required=True); parser.add_argument("--n21-field",type=Path,required=True)
    parser.add_argument("--work",type=Path,required=True); parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--prior-report",type=Path,default=None)
    args=parser.parse_args(); run(args.n15_field,args.n21_field,args.work,args.out,args.prior_report)
