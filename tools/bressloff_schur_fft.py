"""Figure 38-124 pilot: zero-shift N33/M96 Schur actions without dense slope blocks."""
import argparse
import hashlib
import json
import os
from pathlib import Path

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np
from scipy import fft as spfft
from scipy.signal import resample
from scipy.sparse.linalg import LinearOperator, cg

try:
    from bressloff_angular_defect import physical_local
    from bressloff_angular_rate import BIAS, MU, Q, make_diagonal
    from bressloff_continuum import schedule
    from bressloff_exchange import response
    from bressloff_schur_action import exceptional_angular_basis, stationary_components
    import bressloff_schur_27 as installed_schur
except ModuleNotFoundError as exc:  # documented CLI supplies repo/tools on PYTHONPATH
    raise SystemExit("set PYTHONPATH=tools;repo/tools before running this study") from exc

N27_SHA256 = "569ad5d6609f79449f643dd993d4419327634b4861c675e63600cfe0904f020d"
N33_SHA256 = "b669eca76121b7f040fb23489553a571900d0b25243d2ed6285930f1387a9b6a"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def retained_indices(n):
    return np.mod(np.rint(np.fft.fftfreq(n) * n).astype(int), 2 * n)


def validate_field(field):
    value = np.asarray(field)
    if value.ndim != 3 or value.shape[0] != value.shape[1] or value.shape[2] != 96:
        raise ValueError("expected an N by N by 96 field")
    if not np.issubdtype(value.dtype, np.floating) or not np.isfinite(value).all():
        raise ValueError("field must be finite real floating point data")
    return value


def _kernel_from_slope(slope, n):
    """Return the 2N circulant kernel for the retained Fourier differences."""
    p = slope.shape[0]
    phi = spfft.fft2(slope, norm="forward").real
    kernel = np.zeros((2 * n, 2 * n), dtype=float)
    # Only differences in [-(N-1), N-1] occur between retained modes.
    for da in range(2 * n):
        sa = da if da < n else da - 2 * n
        for db in range(2 * n):
            sb = db if db < n else db - 2 * n
            if abs(sa) < n and abs(sb) < n:
                kernel[da, db] = phi[sa % p, sb % p]
    return kernel


def fft_product(slope, x, n):
    """Multiply retained Fourier coefficients by a slope using 2N FFTs."""
    p = slope.shape[0]
    if slope.shape != (p, p) or x.shape != (n, n):
        raise ValueError("slope must be square and x must have shape (n,n)")
    kernel = _kernel_from_slope(slope, n)
    retained = retained_indices(n)
    padded = np.zeros((2 * n, 2 * n), dtype=float)
    padded[np.ix_(retained, retained)] = x
    product = spfft.ifft2(spfft.fft2(kernel) * spfft.fft2(padded)).real
    return product[np.ix_(retained, retained)]


def direct_product(slope, x, n):
    """Independent 5N physical multiplication oracle."""
    p = slope.shape[0]
    retained = np.mod(np.rint(np.fft.fftfreq(n) * n).astype(int), p)
    padded = np.zeros((p, p), dtype=float)
    padded[np.ix_(retained, retained)] = x
    physical = spfft.ifft2(padded) * (p * p)
    out = spfft.fft2(slope * physical, norm="forward")
    return out[np.ix_(retained, retained)].real


class FftOperator:
    def __init__(self, field):
        field = validate_field(field)
        n, width, m = field.shape
        self.n, self.m, self.size = n, m, n * n
        self.field = field
        self.order = int(schedule(Q, n)["nodes"])
        if self.order <= 0 or self.order != int(schedule(Q, n)["nodes"]):
            raise ValueError("invalid aperture-node order")
        self.diagonal, self.local, _ = stationary_components(n)
        self.diagonal = make_diagonal(n, m, Q, (0.0, 0.0), self.order).reshape(self.size, m)
        self.local = physical_local(m)
        self.basis = exceptional_angular_basis(m)
        p = 5 * n
        lifted = resample(resample(field, p, axis=0), p, axis=1)
        self.slope = response(lifted, BIAS)[1]
        if self.slope.shape != (p, p, m) or not np.issubdtype(self.slope.dtype, np.floating):
            raise ValueError("response slope has invalid shape or dtype")
        if not np.isfinite(self.slope).all():
            raise ValueError("response slope is not finite")
        slope_fourier = spfft.fft2(self.slope, axes=(0, 1), norm="forward")
        reverse = np.mod(-np.arange(p), p)
        self.slope_symmetry_error = float(np.max(np.abs(
            slope_fourier - np.conjugate(slope_fourier[np.ix_(reverse, reverse, np.arange(m))]))))
        if self.slope_symmetry_error > 2e-12:
            raise ValueError("slope Fourier conjugate symmetry failed")
        self.lower, self.upper = float(self.slope.min()), float(self.slope.max())
        if self.lower <= 0:
            raise ValueError("slope must be positive")
        self.kernel_fft = np.stack([spfft.fft2(_kernel_from_slope(self.slope[:, :, angular], n))
                                    for angular in range(m)])

    def apply_spatial(self, x, angular):
        retained = retained_indices(self.n)
        padded = np.zeros((2 * self.n, 2 * self.n), dtype=float)
        padded[np.ix_(retained, retained)] = x
        product = spfft.ifft2(self.kernel_fft[angular] * spfft.fft2(padded)).real
        return product[np.ix_(retained, retained)]

    def S(self, x):
        value = np.asarray(x).reshape(self.size, self.m)
        out = np.empty_like(value)
        for angular in range(self.m):
            out[:, angular] = self.apply_spatial(value[:, angular].reshape(self.n, self.n), angular).ravel()
        return out

    def H(self, x):
        value = np.asarray(x).reshape(self.size, self.m)
        sx = self.S(value)
        return self.S(value - MU * (sx * self.diagonal + sx @ self.local))

    def high(self, x):
        value = np.asarray(x).reshape(self.size, self.m)
        return value - (value @ self.basis) @ self.basis.T


def _pause(work):
    work = Path(work).resolve()
    figure124 = work.parent
    candidates = (figure124 / "PAUSE", figure124.parent / "Figure38-123" / "PAUSE")
    for marker in candidates:
        if marker.exists():
            raise RuntimeError(f"PAUSE marker appeared: {marker}")


def lifted_column(op, column):
    if column < 0 or column >= 2 * op.size:
        raise ValueError("column outside retained exceptional basis")
    lifted = np.zeros((op.size, op.m), dtype=float)
    lifted[column // 2] = op.basis[:, column % 2]
    return lifted


class Physical5NOperator:
    """Independent 5N multiplication path used only for pilot cross-checks."""
    def __init__(self, op):
        self.n, self.m, self.size = op.n, op.m, op.size
        self.slope, self.diagonal, self.local, self.basis = op.slope, op.diagonal, op.local, op.basis

    def S(self, x):
        value = np.asarray(x).reshape(self.size, self.m)
        out = np.empty_like(value)
        for angular in range(self.m):
            out[:, angular] = direct_product(self.slope[:, :, angular],
                                             value[:, angular].reshape(self.n, self.n), self.n).ravel()
        return out

    def H(self, x):
        value = np.asarray(x).reshape(self.size, self.m)
        sx = self.S(value)
        return self.S(value - MU * (sx * self.diagonal + sx @ self.local))

    def high(self, x):
        value = np.asarray(x).reshape(self.size, self.m)
        return value - (value @ self.basis) @ self.basis.T


def solve_column(op, column):
    size, m = op.size, op.m
    lifted = lifted_column(op, column)
    rhs_value = op.high(op.H(lifted))
    linear = LinearOperator((size * m, size * m),
                            matvec=lambda z: op.high(op.H(op.high(z.reshape(size, m)))).ravel(), dtype=float)
    solution, info = cg(linear, rhs_value.ravel(), rtol=5e-12, atol=0.0, maxiter=160)
    if info != 0:
        raise ArithmeticError(f"high reconstruction CG failed: {info}")
    z = op.high(solution.reshape(size, m))
    return lifted, z, rhs_value


def _column(op, column):
    lifted, z, rhs_value = solve_column(op, column)
    residual = float(np.linalg.norm(op.high(op.H(z)) - rhs_value) / max(np.linalg.norm(rhs_value), 1e-300))
    image = op.H(lifted - z)
    return {"column": column, "relative_residual": residual,
            "schur_norm": float(np.linalg.norm(image @ op.basis)), "lifted": lifted, "z": z}


def run(source27, source33, work, out, columns=4):
    if columns != 4:
        raise ValueError("pilot checks exactly four columns")
    work = Path(work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    _pause(work)
    paths = {"N27": Path(source27), "N33": Path(source33)}
    expected = {"N27": N27_SHA256, "N33": N33_SHA256}
    fields = {}
    for label, path in paths.items():
        observed = sha256(path)
        if observed != expected[label]:
            raise ValueError(f"{label} source hash mismatch: {observed}")
        fields[label] = np.load(path, allow_pickle=False)
    rng = np.random.default_rng(380124)
    diagnostics = {}
    n27_fft = FftOperator(fields["N27"])
    n27_installed = installed_schur.N27FourierOperator(fields["N27"])
    vectors = rng.normal(size=(3, n27_fft.size, n27_fft.m))
    vector_errors = [float(np.linalg.norm(n27_installed.H(v) - n27_fft.H(v)) /
                           np.linalg.norm(n27_installed.H(v))) for v in vectors]
    n27_columns = [_column(n27_fft, i) for i in range(columns)]
    n27_column_errors = []
    for row in n27_columns:
        image = row["lifted"] - row["z"]
        installed_image = n27_installed.H(image)
        fft_image = n27_fft.H(image)
        n27_column_errors.append(float(np.linalg.norm(installed_image - fft_image) /
                                      np.linalg.norm(installed_image)))
    diagnostics["N27"] = {"installed_dense_H_vs_fft_relative_errors": vector_errors,
                          "installed_dense_schur_column_relative_errors": n27_column_errors,
                          "columns": [{key: value for key, value in row.items() if key not in ("lifted", "z")}
                                      for row in n27_columns],
                          "slope_range": [n27_fft.lower, n27_fft.upper],
                          "aperture_nodes": n27_fft.order,
                          "slope_fourier_symmetry_error": n27_fft.slope_symmetry_error}
    _pause(work)
    n33 = FftOperator(fields["N33"])
    n33_direct = Physical5NOperator(n33)
    n33_columns = [_column(n33, i) for i in range(columns)]
    expected_norms = [0.14089010212496683, 0.1466747723222474,
                      0.08610236870216227, 0.09129358430886975]
    direct_checks = []
    for index, row in enumerate(n33_columns):
        image = row["lifted"] - row["z"]
        fft_image = n33.H(image)
        direct_image = n33_direct.H(image)
        projected = direct_image @ n33.basis
        direct_checks.append({"column": index,
                              "direct_schur_norm": float(np.linalg.norm(projected)),
                              "expected_schur_norm": expected_norms[index],
                              "absolute_norm_error": float(abs(np.linalg.norm(projected) - expected_norms[index])),
                              "direct_vs_fft_H_relative_error": float(np.linalg.norm(direct_image - fft_image) /
                                                                        np.linalg.norm(direct_image)),
                              "projected_residual_relative_error": float(np.linalg.norm((direct_image - fft_image) @ n33.basis) /
                                                                           np.linalg.norm(projected))})
        if direct_checks[-1]["absolute_norm_error"] > 1e-10:
            raise ArithmeticError(f"N33 direct Schur norm mismatch at column {index}")
    diagnostics["N33"] = {"columns": [{key: value for key, value in row.items() if key not in ("lifted", "z")}
                                        for row in n33_columns],
                          "slope_range": [n33.lower, n33.upper], "aperture_nodes": n33.order,
                          "slope_fourier_symmetry_error": n33.slope_symmetry_error,
                          "direct_5n_checks": direct_checks}
    oracle_errors = []
    for seed, angular in enumerate((0, 47, 95)):
        sample = rng.normal(size=(n33.n, n33.n))
        fft_value = n33.apply_spatial(sample, angular)
        direct_value = direct_product(n33.slope[:, :, angular], sample, n33.n)
        oracle_errors.append(float(np.linalg.norm(fft_value - direct_value) / np.linalg.norm(direct_value)))
    diagnostics["N33"]["fft_vs_direct_5n_relative_errors"] = oracle_errors
    partner_checks = []
    k = np.rint(np.fft.fftfreq(n33.n) * n33.n).astype(int)
    inverse_index = np.asarray([np.flatnonzero(k == -value)[0] for value in k])
    partner_rows = {row["column"]: row for row in [_column(n33, i) for i in (2, 3, 64, 65)]}
    for left, right in ((2, 64), (3, 65)):
        left_image = partner_rows[left]["lifted"] - partner_rows[left]["z"]
        right_image = partner_rows[right]["lifted"] - partner_rows[right]["z"]
        left_grid = left_image.reshape(n33.n, n33.n, n33.m)[np.ix_(inverse_index, inverse_index)]
        right_projected = n33.H(right_image) @ n33.basis
        left_projected = n33.H(left_grid.reshape(n33.size, n33.m)) @ n33.basis
        errors = [float(np.linalg.norm(right_projected - sign * left_projected) /
                        np.linalg.norm(right_projected)) for sign in (1.0, -1.0)]
        partner_checks.append({"left": left, "right": right, "best_sign": (1.0, -1.0)[int(errors[1] < errors[0])],
                               "relative_errors_for_sign_plus_minus": errors,
                               "verified": min(errors) <= 1e-10})
    diagnostics["N33"]["inversion_partner_checks"] = partner_checks
    for grid in ("N27", "N33"):
        if not all(0 <= row["relative_residual"] < 1e-11 for row in diagnostics[grid]["columns"]):
            raise ArithmeticError("high-complement solve did not pass")
    if not all(row["verified"] and row["best_sign"] == 1 for row in partner_checks):
        raise ArithmeticError("inversion pairing failed")
    report = {"format": "bressloff-schur-fft-124-v1", "model_family": "bressloff_orientation_hypercolumn",
              "source_key": "bressloff-2001", "implementation_status": "pilot FFT zero-shift N33/M96 Schur columns",
              "public_claim_level": "finite numerical implementation diagnostic", "rights_status": "generated summary metrics only",
              "calibration_claim_allowed": False, "stability_claim_allowed": False, "q": Q, "mu": MU, "bias": BIAS,
              "sources": {label: {"path": f"Figure38-121/gap_scan/corrected-{label.lower()}-5n.npy",
                                   "shape": list(fields[label].shape), "sha256": sha256(path)} for label, path in paths.items()},
              "method": {"slope_blocks": "not formed", "circulant_grid": "2N", "oracle": "direct 5N physical multiplication",
                         "negative_index_wrap": "retained indices modulo 2N", "threads": 1,
                         "inversion_symmetry": "tested only for N33 columns 2/64 and 3/65; no mirroring used"},
              "diagnostics": diagnostics,
              "limits": ["Pilot only: no full N33 solve was run.", "Zero shift and finite N27/N33 grids only.",
                         "No calibration or stability claim is made.", "N27 dense blocks are diagnostic-only; N33 never forms them."],
              "reproducible_cli": "python tools/bressloff_schur_fft.py --source27 Figure38-121/gap_scan/corrected-n27-5n.npy --source33 Figure38-121/gap_scan/corrected-n33-5n.npy --work Figure38-124/schur_fft --out reports/bressloff-schur-fft.json --columns 4"}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (work / "status.txt").write_text(f"finished; pid={os.getpid()}; pilot_columns={columns}\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source27", type=Path, required=True)
    parser.add_argument("--source33", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--columns", type=int, default=4)
    args = parser.parse_args()
    run(args.source27, args.source33, args.work, args.out, args.columns)
