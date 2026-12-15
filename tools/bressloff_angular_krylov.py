"""One bounded full-eigenpair Krylov attempt for the Figure 38 M=96 field."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np
from scipy.fft import fft2, rfft2, irfft2
from scipy.sparse.linalg import LinearOperator, eigs, ArpackNoConvergence

import bressloff_sectors as sectors
import bressloff_wider as wider
from bressloff_angular_defect import spatial_lift
from bressloff_angular_rate import BIAS, MU, Q, SHIFT, ORDERS, response

N, M, P, ORDER = 243, 96, 729, 2273
SOURCE_SHA256 = "db3c70b01e8d393399619cb401d32633c3b8e1c051c51702ea368990a3476ab0"
SOURCE_GRID = {SOURCE_SHA256: 243,
               "67497e91750395a8a914a72879aed2fd7eb057da5d6413bdcdbbbf14636a00dd": 279}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class AngularKrylov:
    """Real retained-band operator, with the sectors.Field Toeplitz route."""
    identity_shift = 2.0

    def __init__(self, field, max_seconds=600):
        N = field.shape[0]
        P = 3*N
        if field.shape != (N, N, M) or field.dtype != np.float64 or not np.isfinite(field).all():
            raise ValueError(f"expected finite float64 {(N, N, M)} field")
        self.started = time.monotonic()
        self.max_seconds = max_seconds
        self.field = field
        inversion = sectors.b.even(field)
        self.inversion_defect = float(np.max(np.abs(field - inversion)))
        if self.inversion_defect > 1e-12:
            raise ArithmeticError(f"inversion defect {self.inversion_defect:.3e}")

        # Build slope Fourier coefficients one orientation at a time.
        # Retained modes span differences -(N-1)..N-1. Avoid aliasing
        # those differences into an N-wide array.
        coeff = np.empty((P, P, M), dtype=np.float64)
        max_imag = 0.0
        for k in range(M):
            lifted = spatial_lift(field[..., k], P)
            slope = response(lifted, BIAS)[1]
            z = fft2(slope, norm="forward")
            max_imag = max(max_imag, float(np.max(np.abs(z.imag))))
            coeff[..., k] = z.real
            if not np.all(slope > 0):
                raise ArithmeticError("non-positive response slope")
        self.slope_fft_imag_defect = max_imag
        if max_imag > 1e-12:
            raise ArithmeticError(f"slope FFT imaginary defect {max_imag:.3e}")

        # Reuse the numerical real Field.symbol implementation, then discard c.
        field_obj = object.__new__(sectors.Field)
        field_obj.c = coeff
        field_obj.cached = None
        self.ix, self.iy = sectors.indices(N, SHIFT[0]), sectors.indices(N, SHIFT[1])
        self.shape = (len(self.ix), len(self.iy), M)
        self.size, self.toeplitz = field_obj.symbol(self.shape)
        field_obj.c = None
        del coeff, field_obj

        h = SimpleNamespace(m=M, c=dict(angle=120, critical_q=Q, scale=1., cells=1))
        self.diagonal = wider.symbol(h, self.ix, self.iy, SHIFT, ORDERS.get(N, ORDER))
        from bressloff_angular_rate import physical_local
        self.local = physical_local(M)
        self.mu = MU

    def multiply(self, value):
        z = rfft2(value.transpose(2, 0, 1), s=self.size)
        z *= self.toeplitz
        out = irfft2(z, s=self.size, overwrite_x=True)
        return out[:, :self.shape[0], :self.shape[1]].transpose(1, 2, 0).copy()

    def action(self, value):
        result = np.empty_like(value)
        multiplied = self.multiply(value)
        for start in range(0, self.shape[0], 8):
            sl = slice(start, min(start + 8, self.shape[0]))
            result[sl] = self.mu * (multiplied[sl] @ self.local +
                                    multiplied[sl] * self.diagonal[sl])
        return result

    def apply(self, vector):
        if time.monotonic() - self.started > self.max_seconds:
            raise TimeoutError("Arnoldi time budget exhausted")
        value = vector.reshape(self.shape)
        # action is mu W D = J + I. Keep the extra identity used in the run.
        return ((self.identity_shift - 1.) * value + self.action(value)).ravel()


def translation_seed(field, shape):
    rng = np.random.default_rng(42)
    N = field.shape[0]
    ix,iy = sectors.indices(N, SHIFT[0]), sectors.indices(N, SHIFT[1])
    # Drop the common imaginary unit from the Fourier translation vector.
    seed = np.empty(shape)
    for k in range(M):
        coeff = fft2(field[...,k],norm="forward").real
        seed[...,k] = (ix[:,None]+.37*iy[None,:])*coeff[np.ix_(ix,iy)]
    return (seed + 1e-8*rng.standard_normal(shape)).ravel()


def verify_vector(field, vector, rate, order=None):
    """Check the centered Fourier vector in physical space, without Toeplitz convolution."""
    from bressloff_angular_rate import StreamedOperator
    from scipy.fft import ifft2, ifftshift
    if vector.shape != field.shape or not np.isfinite(vector).all() or not np.any(vector):
        raise ValueError("invalid Krylov vector")
    op = StreamedOperator(field, order=order)
    v = ifft2(ifftshift(vector, axes=(0, 1)), axes=(0, 1), norm="forward")
    band = op.slope_band(v)
    image = op.action_from_band(band, v)
    weight = ifft2(band, axes=(0, 1), norm="forward", overwrite_x=True)
    norm2 = np.vdot(weight, v).real
    quotient = np.vdot(weight, image) / norm2
    remainder = image - rate * v
    relative = np.linalg.norm(remainder) / np.linalg.norm(v)
    del image, weight
    weighted_remainder = ifft2(op.slope_band(remainder), axes=(0, 1), norm="forward", overwrite_x=True)
    weighted = np.sqrt(np.vdot(weighted_remainder, remainder).real / norm2)
    return dict(physical_residual=float(relative), metric_residual=float(weighted),
                metric_quotient=[float(quotient.real), float(quotient.imag)])


def run(source, output, report_path, max_seconds=600):
    source = Path(source)
    digest = sha256(source)
    if digest not in SOURCE_GRID:
        raise ValueError("input SHA-256 does not match assigned field")
    N = SOURCE_GRID[digest]
    field = np.load(source, allow_pickle=False)
    op = AngularKrylov(field, max_seconds=max_seconds)
    size = int(np.prod(op.shape))
    linear = LinearOperator((size, size), matvec=op.apply, dtype=float)
    seed = translation_seed(field, op.shape)
    seed /= np.linalg.norm(seed)
    status, values, vectors = "not_converged", [], []
    try:
        values, vectors = eigs(linear, k=1, which="LR", ncv=12, tol=2e-8, maxiter=80, v0=seed)
        status = "converged"
    except ArpackNoConvergence as exc:
        values, vectors = exc.eigenvalues, exc.eigenvectors
        status = "partial_arpack_no_convergence"
    except TimeoutError:
        status = "time_limit"
    row = None
    written = False
    inversion, imaginary = op.inversion_defect, op.slope_fft_imag_defect
    if len(values):
        index = int(np.argmax(values.real))
        value = complex(values[index])
        vector = np.asarray(vectors[:, index].real)
        vector /= np.linalg.norm(vector)
        shape = op.shape
        op.max_seconds = float("inf")  # verification is outside the iteration budget
        residual = float(np.linalg.norm(linear @ vector - value * vector))
        row = dict(eigenvalue_two_I_plus_J=[float(value.real), float(value.imag)],
                   shifted_rate=float(value.real - op.identity_shift), eigen_residual=residual,
                   vector_norm=float(np.linalg.norm(vector)))
        del linear, op, seed, vectors
        if status == "converged" and residual < 1e-7 and abs(value.imag) < 1e-12:
            check = verify_vector(field, vector.reshape(shape), row["shifted_rate"])
            row["independent_check"] = check
            if max(check["physical_residual"], check["metric_residual"]) >= 1e-7:
                status = "failed_physical_check"
            elif output is not None:
                with Path(output).open("wb") as stream:
                    np.save(stream, vector.reshape(shape), allow_pickle=False)
                row["vector_sha256"] = sha256(output)
                written = True
        elif status == "converged":
            status = "failed_real_residual_check"
    report = dict(format="bressloff-angular-krylov-v1", model_family="bressloff_orientation_hypercolumn",
                  source_key="bressloff-2001", implementation_status="bounded full M=96 angular Krylov attempt",
                  public_claim_level="conditional numerical diagnostic", rights_status="generated summary metrics only",
                  calibration_claim_allowed=False, stability_claim_allowed=False, status=status,
                  input=dict(file=source.name, sha256=digest, shape=[N, N, M], dtype="float64"),
                  n=N, m=M, p=3*N, q=Q, mu=MU, bias=BIAS, shift=list(SHIFT), aperture_nodes=ORDERS[N],
                  response_grid="3N", operator="real Fourier Toeplitz sectors.Field.symbol/multiply; 2I+J",
                  identity_shift=AngularKrylov.identity_shift,
                  inversion_defect=inversion, slope_fft_imaginary_defect=imaginary,
                  ncv=12, maxiter=80, seed="translation derivative Fourier-real combination + seeded noise",
                  eigenpair=row, output_written=written, iteration_budget_seconds=max_seconds,
                  evidence=["Input hash and shape were checked before construction.",
                            "Inversion and real-slope Fourier defects were checked fail-closed."],
                  unresolved_limits=["One bounded ARPACK attempt does not certify the full spectrum.",
                                    "No stability, continuum, or 0.1% matching claim follows.",
                                    "A non-converged partial Ritz value is not a resolved eigenpair."],
                  next_discriminating_step="Resolve the neighboring translation mode and bound the rest of the finite spectrum.",
                  reproducible_cli=f"python tools/bressloff_angular_krylov.py --input Figure38-115/m96-{N}.npy --out Figure38-115/krylov-{N}.npy --report replay/angular-krylov-{N}.json --max-seconds {max_seconds:g}")
    Path(report_path).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--max-seconds", type=float, default=600.)
    args = parser.parse_args()
    if len({p.resolve() for p in (args.input, args.out, args.report)}) != 3:
        parser.error("input, output vector and report must be distinct files")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    result = run(args.input, args.out, args.report, args.max_seconds)
    print(json.dumps({"status": result["status"], "eigenpair": result["eigenpair"]}))


if __name__ == "__main__":
    main()
