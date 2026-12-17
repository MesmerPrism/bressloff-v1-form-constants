"""Generated N33/M96 zero-shift Newton polish in Fourier coordinates."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np
from scipy.fft import fft2, ifft2
from scipy.sparse.linalg import LinearOperator, cg

import bressloff_angular_correct as ac
from bressloff_angular_rate import BIAS, MU, Q
from bressloff_continuum import schedule
from bressloff_schur_33 import EXPECTED_SOURCE_SHA256, M, N, N33FourierOperator

FORMAT = "bressloff-translation-polish-v2"
SOLVE_RELATIVE_LIMIT = 2e-10
TRANSLATION_EIGEN_LIMIT = 5e-12
TRANSLATION_OFFSPAN_LIMIT = 1e-8
INITIAL_REFERENCE_EIGENVALUES = (-1.085e-13, 2.754e-13)
INITIAL_REFERENCE_TOLERANCE = 5e-15


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_source(path):
    actual = sha256(path)
    if actual != EXPECTED_SOURCE_SHA256:
        raise ValueError(f"source hash mismatch: {actual}")
    field = np.load(path, allow_pickle=False)
    if field.shape != (N, N, M) or field.dtype != np.dtype("float64"):
        raise ValueError(f"expected float64 {(N, N, M)} source field")
    if not np.isfinite(field).all() or not np.any(field):
        raise ValueError("source field must be finite and nonzero")
    return field, actual


def ft(value):
    return fft2(value, axes=(0, 1), norm="forward")


def inv(value):
    return ifft2(value, axes=(0, 1), norm="forward")


def inversion_partner(value):
    value = np.asarray(value)
    return np.roll(value[::-1, ::-1], (1, 1), (0, 1))


def even(value):
    value = np.asarray(value)
    return 0.5 * (value + inversion_partner(value))


def pause_paths(study_root):
    root = Path(study_root)
    return tuple(root / f"Figure38-{number}" / "PAUSE" for number in (123, 124, 125))


def check_pause(study_root):
    for marker in pause_paths(study_root):
        if marker.is_file():
            raise RuntimeError(f"PAUSE marker appeared: {marker}")


def metrics(value):
    value = np.asarray(value)
    return {"max": float(np.max(np.abs(value))),
            "rms": float(np.sqrt(np.mean(np.abs(value) ** 2))),
            "finite": bool(np.isfinite(value).all())}


def stationary_rows(field, study_root):
    order = int(schedule(Q, N)["nodes"])
    diagonal, local = ac.correction_operator(N, Q, MU, BIAS, order)
    rows = {}
    for factor in (5, 7):
        check_pause(study_root)
        residual = ac.rhs(field, N, factor * N, Q, MU, BIAS, diagonal, local)
        rows[str(factor)] = {"response_grid": factor * N, "spatial_band": N,
                             "aperture_nodes": order, **metrics(residual)}
    return rows


def fourier_translation_basis(field):
    coefficients = ft(field)
    if np.max(np.abs(coefficients.imag)) >= 1e-14:
        raise ArithmeticError("field Fourier coefficients are not negligibly real")
    frequencies = np.rint(np.fft.fftfreq(N) * N).astype(int)
    gradient_coordinates = np.stack(
        [frequencies[:, None, None] * coefficients.real,
         frequencies[None, :, None] * coefficients.real], axis=-1).reshape(-1, 2)
    basis, _ = np.linalg.qr(gradient_coordinates, mode="reduced")
    return basis, coefficients


def translation_gate(eigenvalues, offspan, basis_error, *, initial=False):
    eigenvalues = np.asarray(eigenvalues, dtype=float)
    row = {"eigenvalues": eigenvalues.tolist(),
           "max_absolute_eigenvalue": float(np.max(np.abs(eigenvalues))),
           "offspan_spectral_norm": float(offspan),
           "basis_orthonormality_error": float(basis_error),
           "eigenvalue_limit": TRANSLATION_EIGEN_LIMIT,
           "offspan_limit": TRANSLATION_OFFSPAN_LIMIT,
           "initial_reference_range": list(INITIAL_REFERENCE_EIGENVALUES),
           "initial_reference_tolerance": INITIAL_REFERENCE_TOLERANCE}
    if initial:
        lo, hi = INITIAL_REFERENCE_EIGENVALUES
        row["initial_reference_pass"] = bool(
            abs(eigenvalues[0] - lo) <= INITIAL_REFERENCE_TOLERANCE and
            abs(eigenvalues[-1] - hi) <= INITIAL_REFERENCE_TOLERANCE)
    else:
        row["initial_reference_pass"] = None
    row["pass"] = bool(
        (not initial or row["initial_reference_pass"]) and
        np.max(np.abs(eigenvalues)) <= TRANSLATION_EIGEN_LIMIT and
        offspan <= TRANSLATION_OFFSPAN_LIMIT and basis_error <= 1e-12)
    if not row["pass"]:
        raise ArithmeticError("translation consistency gate failed")
    return row


def translation_diagnostics(field, study_root, *, initial=False):
    check_pause(study_root)
    basis, coefficients = fourier_translation_basis(field)
    operator = N33FourierOperator(field, shift=(0.0, 0.0))

    def apply(vector):
        check_pause(study_root)
        return operator.H(vector.reshape(N * N, M)).ravel()

    actions = np.stack([apply(vector) for vector in basis.T], axis=-1)
    block = (basis.T @ actions + (basis.T @ actions).T) / 2.0
    eigenvalues = np.linalg.eigvalsh(block)
    offspan_matrix = actions - basis @ (basis.T @ actions)
    offspan = float(np.linalg.norm(offspan_matrix, 2))
    basis_error = float(np.linalg.norm(basis.T @ basis - np.eye(2)))
    gate = translation_gate(eigenvalues, offspan, basis_error, initial=initial)
    frequencies = np.rint(np.fft.fftfreq(N) * N).astype(int)
    raw_translation = [frequencies[:, None, None] * coefficients.real,
                       frequencies[None, :, None] * coefficients.real]
    raw_norms = [float(np.linalg.norm(apply(value.ravel())) /
                       max(np.linalg.norm(value.ravel()), 1e-300))
                 for value in raw_translation]
    return {
        "coordinate_system": "Fourier coefficients; H acts on flattened Fourier coordinates",
        "translation_sign_convention": {"axis_0": "+k0 coefficient coordinate",
                                         "axis_1": "+k1 coefficient coordinate"},
        "ordinary_translation_block": block.tolist(),
        "ordinary_translation_eigenvalues": eigenvalues.tolist(),
        "H_translation_norms": raw_norms,
        "offspan_spectral_norm": offspan,
        "basis_orthonormality_error": basis_error,
        "translation_gate": gate,
        "symmetry": {"field_inversion_even_defect": float(np.max(np.abs(field - even(field)))),
                     "fourier_imaginary_defect": float(np.max(np.abs(coefficients.imag)))},
        "gauge": {"zero_shift": [0.0, 0.0],
                   "fourier_translation_basis_shape": list(basis.shape)},
    }


def newton_step(field, study_root, tolerance=1e-10, maxiter=500):
    check_pause(study_root)
    operator = N33FourierOperator(field, shift=(0.0, 0.0))
    order = int(schedule(Q, N)["nodes"])
    diagonal, local = ac.correction_operator(N, Q, MU, BIAS, order)
    residual = ac.rhs(field, N, 5 * N, Q, MU, BIAS, diagonal, local)
    rhs = even(operator.S(ft(residual).real)).ravel()
    shape = field.shape
    calls = [0]

    def apply(vector):
        check_pause(study_root)
        calls[0] += 1
        candidate = even(vector.reshape(shape))
        return even(operator.H(candidate.reshape(N * N, M)).reshape(shape)).ravel()

    linear = LinearOperator((rhs.size, rhs.size), matvec=apply, dtype=float)
    solution, info = cg(linear, rhs, x0=np.zeros(rhs.size), rtol=tolerance,
                        atol=0.0, maxiter=maxiter)
    solve_residual = apply(solution) - rhs
    solve_relative = float(np.linalg.norm(solve_residual) /
                           max(np.linalg.norm(rhs), 1e-300))
    if info != 0:
        raise ArithmeticError(f"CG info gate failed: {info}")
    if solve_relative > SOLVE_RELATIVE_LIMIT:
        raise ArithmeticError(f"CG relative residual gate failed: {solve_relative}")
    delta_fourier = even(solution.reshape(shape))
    delta_physical = inv(delta_fourier).real
    return delta_physical, {
        "cg_info": int(info), "krylov_matvecs": int(calls[0]),
        "rhs_norm": float(np.linalg.norm(rhs)),
        "solve_residual_norm": float(np.linalg.norm(solve_residual)),
        "solve_relative_residual": solve_relative,
        "rtol": tolerance, "maxiter": maxiter,
        "relative_residual_limit": SOLVE_RELATIVE_LIMIT,
        "rhs_definition": "P_even S F(u), F(u)=mu K f(u)-u, response_grid=5N",
        "operator_definition": "P_even S(I-mu K S)P_even on Fourier coordinates",
    }


def report_skeleton(source_hash, shape):
    return {
        "format": FORMAT,
        "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001",
        "implementation_status": "independent zero-shift Fourier-coordinate Newton polish",
        "public_claim_level": "finite sampled diagnostic; no neutrality or stability claim",
        "rights_status": "generated summary metrics only",
        "calibration_claim_allowed": False,
        "stability_claim_allowed": False,
        "q": Q, "mu": MU, "bias": BIAS,
        "source": {"path": "Figure38-121/gap_scan/corrected-n33-5n.npy",
                    "shape": list(shape), "sha256": source_hash},
        "reproducibility": {"deterministic": True, "threads": 1,
                             "input_arrays_saved": False},
        "source_validation": {"expected_sha256": EXPECTED_SOURCE_SHA256,
                               "validated": source_hash == EXPECTED_SOURCE_SHA256},
        "method": {"shift": [0.0, 0.0], "corrections_requested": 2,
                   "response_sampling": [5, 7], "margin": 5e-12,
                   "max_residual_target": 5e-15,
                   "normalization": "H=S(I-mu K S); RHS=S F(u); F=mu K f(u)-u",
                   "symmetry_constraint": "inversion-even Fourier block",
                   "translation_basis": "QR of Fourier coefficient derivative coordinates",
                   "vector_space": "Fourier coefficients throughout Krylov and projected diagnostics"},
        "gates": {"cg_info": 0, "relative_solve_residual": SOLVE_RELATIVE_LIMIT,
                  "step_must_improve_5N_and_7N": True,
                  "initial_translation_reference": list(INITIAL_REFERENCE_EIGENVALUES),
                  "translation_eigenvalue_limit": TRANSLATION_EIGEN_LIMIT,
                  "translation_offspan_limit": TRANSLATION_OFFSPAN_LIMIT},
        "reproducible_cli": "python tools/bressloff_translation_polish.py --source Figure38-121/gap_scan/corrected-n33-5n.npy --study-root . --out reports/bressloff-translation-polish.json",
    }


def goal_met(rows, target):
    return all(0. <= rows[key]["max"] <= target for key in ("5", "7"))


def run(source, out, study_root):
    check_pause(study_root)
    field, source_hash = validate_source(source)
    report = report_skeleton(source_hash, field.shape)
    initial_rows = stationary_rows(field, study_root)
    initial_translation = translation_diagnostics(field, study_root, initial=True)
    report["original"] = {"stationary_residuals": initial_rows,
                           "translation": initial_translation}
    report["corrections"] = []
    current = field.copy()
    for index in range(2):
        check_pause(study_root)
        before_rows = stationary_rows(current, study_root)
        before_norm = float(np.linalg.norm(current))
        delta, krylov = newton_step(current, study_root)
        candidate = even(current + delta)
        after_rows = stationary_rows(candidate, study_root)
        improvement = {
            "5N": bool(after_rows["5"]["max"] < before_rows["5"]["max"]),
            "7N": bool(after_rows["7"]["max"] < before_rows["7"]["max"]),
        }
        if not all(improvement.values()):
            raise ArithmeticError(f"step improvement gate failed: {improvement}")
        translation = translation_diagnostics(candidate, study_root)
        row = {"correction": index + 1,
               "step_relative_l2": float(np.linalg.norm(delta) / max(before_norm, 1e-300)),
               "step_max": float(np.max(np.abs(delta))),
               "krylov": krylov, "stationary_residuals": after_rows,
               "improvement_gate": improvement, "translation": translation,
               "verification": {"inversion_even_defect": float(np.max(np.abs(
                   candidate - even(candidate)))), "finite": bool(np.isfinite(candidate).all())}}
        report["corrections"].append(row)
        current = candidate
        if goal_met(after_rows, report["method"]["max_residual_target"]):
            break
    final_rows = stationary_rows(current, study_root)
    report["final"] = {"stationary_residuals": final_rows,
                       "translation": translation_diagnostics(current, study_root),
                       "verification": {"source_unchanged": sha256(source) == EXPECTED_SOURCE_SHA256,
                                        "field_changed_from_source": bool(not np.array_equal(current, field)),
                                        "cumulative_relative_change": float(np.linalg.norm(current - field) /
                                                                              max(np.linalg.norm(field), 1e-300)),
                                        "inversion_even_defect": float(np.max(np.abs(
                                            current - even(current)))),
                                        "finite": bool(np.isfinite(current).all())}}
    report["outcome"] = {"max_final_residual_5N": final_rows["5"]["max"],
                          "max_final_residual_7N": final_rows["7"]["max"],
                          "target_met": goal_met(final_rows, report["method"]["max_residual_target"]),
                          "neutrality_claim": False, "transfer_old_annulus": False}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--study-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        run(args.source, args.out, args.study_root)
    except Exception as error:
        print(f"translation polish stopped: {error}", file=sys.stderr)
        raise


if __name__ == "__main__":
    main()
