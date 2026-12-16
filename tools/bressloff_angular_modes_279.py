"""M=120 weak-Bloch angular modes on the pinned N=279 generated field.

This module owns the N=279/M=120 wrapper.  It reuses the accepted Fourier/Toeplitz
helpers but keeps an independent streamed physical-Jacobian check so that no
M=96 implementation is silently reused for verification.
"""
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
from scipy.fft import fft2, ifft2, ifftshift, rfft2, irfft2
from scipy.signal import resample
from scipy.sparse.linalg import ArpackNoConvergence, LinearOperator, eigs

import bressloff_sectors as sectors
import bressloff_wider as wider
from bressloff_angular_defect import retained_fft, spatial_lift
from bressloff_angular_rate import BIAS, MU, Q, SHIFT, ORDERS, physical_local, response
from bressloff_rate_budget import differences

N = 279
M = 120
P = 3 * N
ORDER = ORDERS[N]
IDENTITY_SHIFT = 2.0
RESIDUAL_TARGET = 1e-11
SOLVE_TIMEOUT_SECONDS = 3900.0


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def interpolate_axial_seed(seed, m=M):
    """Periodic scipy.signal.resample along orientation, then unit-normalize."""
    value = np.asarray(seed, dtype=np.float64)
    if value.ndim != 3 or value.shape[-1] != 96 or m != M:
        raise ValueError("expected a finite N-by-N-by-96 warm seed for N=279, M=120")
    if not np.isfinite(value).all() or not np.any(value):
        raise ValueError("warm seed must be finite and nonzero")
    result = resample(value, m, axis=2).astype(np.float64, copy=False)
    norm = np.linalg.norm(result)
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError("interpolated warm seed has invalid norm")
    return result / norm


def load_verified_field(path, result_path):
    path, result_path = Path(path), Path(result_path)
    metadata = json.loads(result_path.read_bytes())
    expected = metadata.get("output_sha256")
    actual = sha256(path)
    if not isinstance(expected, str) or expected != actual:
        raise ValueError("field result output_sha256 does not match field")
    if (metadata.get("aperture_nodes") != ORDER or metadata.get("n") != N or metadata.get("m") != M
            or metadata.get("p") != P or metadata.get("q") != Q or metadata.get("mu") != MU
            or metadata.get("bias") != BIAS or not metadata.get("output_written")
            or not 0 <= metadata.get("fresh_map_validation", {}).get("max", np.inf) <= 1e-12
            or not 0 <= metadata.get("five_n_check", {}).get("fresh_map_validation", {}).get("max",np.inf) <= 1e-12):
        raise ValueError("unverified N279 M120 field or mismatched parameters")
    field = np.load(path, allow_pickle=False)
    if field.shape != (N, N, M) or field.dtype != np.float64 or not np.isfinite(field).all():
        raise ValueError(f"expected finite float64 {(N, N, M)} field")
    return field, actual, metadata


def validate_centered_vector(field, vector):
    vector = np.asarray(vector)
    if vector.shape != field.shape or vector.dtype.kind not in "fc" or not np.isfinite(vector).all():
        raise ValueError("vector must be finite and match centered field shape")
    if not np.any(vector):
        raise ValueError("vector must be nonzero")
    return vector


class AngularModes279:
    """Real retained-band 2I+J operator with a streamed N=279 check."""

    def __init__(self, field, max_seconds=SOLVE_TIMEOUT_SECONDS):
        if field.shape != (N, N, M) or field.dtype != np.float64 or not np.isfinite(field).all():
            raise ValueError(f"expected finite float64 {(N, N, M)} field")
        self.started = time.monotonic()
        self.max_seconds = float(max_seconds)
        self.field = field
        inversion = sectors.b.even(field)
        self.inversion_defect = float(np.max(np.abs(field - inversion)))
        if self.inversion_defect > 1e-12:
            raise ArithmeticError(f"inversion defect {self.inversion_defect:.3e}")
        coeff = np.empty((P, P, M), dtype=np.float64)
        max_imag = 0.0
        for k in range(M):
            slope = response(spatial_lift(field[..., k], P), BIAS)[1]
            if not np.all(slope > 0):
                raise ArithmeticError("non-positive response slope")
            transformed = fft2(slope, norm="forward")
            max_imag = max(max_imag, float(np.max(np.abs(transformed.imag))))
            coeff[..., k] = transformed.real
        self.slope_fft_imaginary_defect = max_imag
        if max_imag > 1e-12:
            raise ArithmeticError(f"slope FFT imaginary defect {max_imag:.3e}")
        self.ix, self.iy = sectors.indices(N, SHIFT[0]), sectors.indices(N, SHIFT[1])
        self.shape = (len(self.ix), len(self.iy), M)
        field_obj = object.__new__(sectors.Field)
        field_obj.c, field_obj.cached = coeff, None
        self.size, self.toeplitz = field_obj.symbol(self.shape)
        field_obj.c = None
        del coeff, field_obj
        h = SimpleNamespace(m=M, c=dict(angle=120, critical_q=Q, scale=1., cells=1))
        self.diagonal = wider.symbol(h, self.ix, self.iy, SHIFT, ORDER)
        self.local = physical_local(M)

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
            result[sl] = MU * (multiplied[sl] @ self.local + multiplied[sl] * self.diagonal[sl])
        return result

    def apply(self, vector):
        if time.monotonic() - self.started > self.max_seconds:
            raise TimeoutError("solver time budget exhausted")
        value = vector.reshape(self.shape)
        return ((IDENTITY_SHIFT - 1.) * value + self.action(value)).ravel()


class PhysicalModes279:
    """Independent physical-space Jacobian, with spatial axes explicitly (0,1)."""

    def __init__(self, field):
        self.field = field
        self.local = physical_local(M)
        self.diagonal = wider.symbol(SimpleNamespace(m=M, c=dict(angle=120, critical_q=Q, scale=1., cells=1)),
                                     np.rint(np.fft.fftfreq(N) * N),
                                     np.rint(np.fft.fftfreq(N) * N), SHIFT, ORDER)

    def slope_band(self, value):
        if value.shape != (N, N, M):
            raise ValueError("physical vector has wrong shape")
        output = np.zeros_like(value, dtype=complex)
        for k in range(M):
            base = spatial_lift(self.field[..., k], P)
            lifted = spatial_lift(value[..., k], P)
            slope = response(base, BIAS)[1]
            output[..., k] = retained_fft(slope * lifted, N)
        return output

    def action_from_band(self, band, value):
        image = np.empty_like(band)
        for start in range(0, N, 8):
            sl = slice(start, min(start + 8, N))
            image[sl] = MU * (self.diagonal[sl] * band[sl] + band[sl] @ self.local)
        image = ifft2(image, axes=(0, 1), norm="forward", overwrite_x=True)
        return image - value


def verify_vector(field, vector, rate):
    vector = validate_centered_vector(field, vector)
    physical = ifft2(ifftshift(vector, axes=(0, 1)), axes=(0, 1), norm="forward")
    operator = PhysicalModes279(field)
    band = operator.slope_band(physical)
    image = operator.action_from_band(band, physical)
    weight = ifft2(band, axes=(0, 1), norm="forward", overwrite_x=True)
    norm2 = np.vdot(weight, physical).real
    if not np.isfinite(norm2) or norm2 <= 0:
        raise ArithmeticError("slope metric is not positive")
    remainder = image - rate * physical
    physical_residual = np.linalg.norm(remainder) / np.linalg.norm(physical)
    weighted_remainder = ifft2(operator.slope_band(remainder), axes=(0, 1), norm="forward", overwrite_x=True)
    metric_residual = np.sqrt(np.vdot(weighted_remainder, remainder).real / norm2)
    quotient = np.vdot(weight, image) / norm2
    return {"physical_residual": float(physical_residual), "metric_residual": float(metric_residual),
            "metric_quotient": [float(quotient.real), float(quotient.imag)]}


def d_inner(a, b, d_a=None):
    """Real response-slope inner product, optionally using precomputed D*a."""
    return float(np.vdot(d_a if d_a is not None else a, b).real)


def projected_apply(apply, saved, d_saved, denom, value):
    """Apply A followed by D-orthogonal projection away from ``saved``."""
    raw = apply(value) if callable(apply) else apply.apply(value)
    coefficient = d_inner(saved, raw, d_saved) / denom
    return raw - coefficient * saved


def validate_sidecar(document, vector_path):
    """Reject sidecars that do not identify a verified, hashed mode."""
    pair = document.get("eigenpair")
    check = None if not isinstance(pair, dict) else pair.get("independent_check")
    if (document.get("status") != "converged" or not document.get("output_written")
            or not isinstance(pair, dict) or not isinstance(pair.get("vector_sha256"), str)
            or not isinstance(check, dict) or not np.isfinite(check.get("metric_residual", np.nan))
            or not 0 <= check["metric_residual"] < RESIDUAL_TARGET
            or not 0 <= check.get("physical_residual", np.inf) < RESIDUAL_TARGET
            or sha256(vector_path) != pair["vector_sha256"]):
        raise ValueError("sidecar has no verified eigenpair")
    return pair


def load_verified_reference(document_path, vector_path, role):
    """Verify a M=96 warm vector against either a sidecar or aggregate report."""
    document = json.loads(Path(document_path).read_bytes())
    vector_path = Path(vector_path)
    digest = sha256(vector_path)
    pair = document.get("eigenpair")
    if isinstance(pair, dict) and document.get("output_written"):
        validate_sidecar(document, vector_path)
        return pair
    run = document.get("runs", {}).get(str(N))
    if role == "neighbor" and isinstance(document.get("saved_mode"), dict):
        saved = document["saved_mode"]
        pair = document.get("eigenpair")
        if (isinstance(pair, dict) and document.get("status") == "converged"
                and saved.get("sha256") == digest and saved.get("file") == vector_path.name
                and pair.get("vector_sha256") == digest):
            return pair
    if role == "first" and isinstance(run, dict):
        if run.get("vector_sha256") != digest or run.get("vector") != vector_path.name:
            raise ValueError("first warm vector hash does not match aggregate report")
        return {"shifted_rate": run["rate"],
                "independent_check": {"metric_residual": run["metric_residual"]},
                "vector_sha256": digest}
    raise ValueError(f"unrecognized or unverified {role} warm reference report")


def _row(field, op, linear, values, vectors):
    index = int(np.argmax(values.real))
    value = complex(values[index])
    vector = np.asarray(vectors[:, index].real, dtype=np.float64)
    vector /= np.linalg.norm(vector)
    op.max_seconds = float("inf")
    residual = float(np.linalg.norm(linear @ vector - value * vector))
    row = {"eigenvalue_two_I_plus_J": [float(value.real), float(value.imag)],
           "shifted_rate": float(value.real - IDENTITY_SHIFT), "eigen_residual": residual,
           "vector_norm": float(np.linalg.norm(vector))}
    row["independent_check"] = verify_vector(field, vector.reshape(op.shape), row["shifted_rate"])
    return row, vector.reshape(op.shape)


def _solve_first(field, op, seed, max_seconds):
    linear = LinearOperator((int(np.prod(op.shape)),) * 2, matvec=op.apply, dtype=float)
    status, values, vectors = "not_converged", np.empty(0, complex), np.empty((linear.shape[0], 0))
    try:
        values, vectors = eigs(linear, k=1, which="LR", ncv=12, tol=2e-12, maxiter=1000, v0=seed)
        status = "converged"
    except ArpackNoConvergence as exc:
        values, vectors, status = exc.eigenvalues, exc.eigenvectors, "partial_arpack_no_convergence"
    except TimeoutError:
        status = "time_limit"
    row, vector = (None, None) if not len(values) else _row(field, op, linear, values, vectors)
    return status, row, vector


def _solve_neighbor(field, op, first, warm, max_seconds):
    saved = np.asarray(first, dtype=np.float64).ravel().copy()
    saved /= np.linalg.norm(saved)
    d_saved = op.multiply(saved.reshape(op.shape)).ravel()
    denom = d_inner(saved, saved, d_saved)
    if not np.isfinite(denom) or denom <= 0:
        raise ArithmeticError("first-mode D norm is not positive")
    def apply(value):
        return projected_apply(op.apply, saved, d_saved, denom, value)
    linear = LinearOperator((saved.size, saved.size), matvec=apply, dtype=float)
    seed = interpolate_axial_seed(warm).ravel()
    seed -= d_inner(saved, seed, d_saved) / denom * saved
    seed_norm = np.linalg.norm(seed)
    if not np.isfinite(seed_norm) or seed_norm <= 0:
        raise ValueError("neighbor warm seed vanishes after D projection")
    seed /= seed_norm
    status, values, vectors = "not_converged", np.empty(0, complex), np.empty((saved.size, 0))
    try:
        values, vectors = eigs(linear, k=1, which="LR", ncv=12, tol=2e-12, maxiter=1000, v0=seed)
        status = "converged"
    except ArpackNoConvergence as exc:
        values, vectors, status = exc.eigenvalues, exc.eigenvectors, "partial_arpack_no_convergence"
    except TimeoutError:
        status = "time_limit"
    if not len(values):
        return status, None, None
    index = int(np.argmax(values.real))
    value = complex(values[index])
    vector = np.asarray(vectors[:, index].real, dtype=np.float64)
    vector -= d_inner(saved, vector, d_saved) / denom * saved
    vector /= np.linalg.norm(vector)
    op.max_seconds = float("inf")
    projected_residual = float(np.linalg.norm(linear @ vector - value * vector))
    unprojected = op.apply(vector) - value * vector
    unprojected_residual = float(np.linalg.norm(unprojected))
    d_vector = op.multiply(vector.reshape(op.shape)).ravel()
    orthogonality = abs(d_inner(saved, vector, d_saved)) / np.sqrt(denom * d_inner(vector, vector, d_vector))
    row = {"eigenvalue_two_I_plus_J": [float(value.real), float(value.imag)],
           "shifted_rate": float(value.real - IDENTITY_SHIFT), "projected_residual": projected_residual,
           "original_full_unprojected_residual": unprojected_residual,
           "d_weighted_orthogonality": float(orthogonality), "saved_mode_d_norm": float(denom),
           "neighbor_mode_d_norm": float(d_inner(vector, vector, d_vector)),
           "vector_norm": float(np.linalg.norm(vector)),
           "independent_check": verify_vector(field, vector.reshape(op.shape), float(value.real - IDENTITY_SHIFT))}
    return status, row, vector.reshape(op.shape)


def run(field_path, field_result, warm_path, output_dir, report_path, old_report, neighbor_warm,
        neighbor_report, max_seconds=SOLVE_TIMEOUT_SECONDS):
    field_path, field_result, warm_path, output_dir, report_path, old_report = map(Path,
        (field_path, field_result, warm_path, output_dir, report_path, old_report))
    field, field_hash, field_metadata = load_verified_field(field_path, field_result)
    old_pair = load_verified_reference(old_report, warm_path, "first")
    warm = np.load(warm_path, allow_pickle=False)
    if warm.shape != (N, N, 96) or warm.dtype != np.float64 or not np.isfinite(warm).all():
        raise ValueError("first warm vector must be finite float64 N-by-N-by-96")
    neighbor_warm = Path(neighbor_warm)
    neighbor_pair = load_verified_reference(neighbor_report, neighbor_warm, "neighbor")
    neighbor_seed = np.load(neighbor_warm, allow_pickle=False)
    if neighbor_seed.shape != (N, N, 96) or neighbor_seed.dtype != np.float64 or not np.isfinite(neighbor_seed).all():
        raise ValueError("neighbor warm vector must be finite float64 N-by-N-by-96")
    op = AngularModes279(field, max_seconds=max_seconds)
    status, row, vector = _solve_first(field, op, interpolate_axial_seed(warm).ravel(), max_seconds)
    first_path = output_dir / "first-279.npy"
    if row is not None and status == "converged" and max(row["eigen_residual"],
        row["independent_check"]["physical_residual"], row["independent_check"]["metric_residual"]) < RESIDUAL_TARGET:
        output_dir.mkdir(parents=True, exist_ok=True)
        np.save(first_path, vector, allow_pickle=False)
        row["vector_sha256"] = sha256(first_path)
        output_written = True
    else:
        output_written = False
        if status == "converged":
            status = "failed_residual_target"
    comparison = None if row is None else differences(old_pair["shifted_rate"], row["shifted_rate"],
                                                      old_pair["independent_check"]["metric_residual"],
                                                      row["independent_check"]["metric_residual"])
    first_sidecar = {"format": "bressloff-angular-modes-279-first-v1", "status": status,
                     "output_written": output_written, "n": N, "m": M, "eigenpair": row,
                     "input_sha256": field_hash, "comparison_to_m96": comparison}
    if output_written:
        (output_dir / "first-279.json").write_text(json.dumps(first_sidecar, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        validate_sidecar(first_sidecar, first_path)
    neighbor_status, neighbor_row, neighbor_vector = "blocked_first_mode_unresolved", None, None
    neighbor_written = False
    neighbor_comparison = None
    neighbor_path = output_dir / "neighbor-279.npy"
    neighbor_sidecar = {"format": "bressloff-angular-modes-279-neighbor-v1", "status": neighbor_status,
                        "output_written": False, "n": N, "m": M, "eigenpair": None,
                        "input_sha256": field_hash}
    if output_written:
        op.started, op.max_seconds = time.monotonic(), max_seconds
        neighbor_status, neighbor_row, neighbor_vector = _solve_neighbor(field, op, vector, neighbor_seed, max_seconds)
        if neighbor_row is not None and neighbor_status == "converged" and max(
                neighbor_row["projected_residual"], neighbor_row["original_full_unprojected_residual"],
                neighbor_row["independent_check"]["physical_residual"], neighbor_row["independent_check"]["metric_residual"],
                neighbor_row["d_weighted_orthogonality"]) < RESIDUAL_TARGET:
            np.save(neighbor_path, neighbor_vector, allow_pickle=False)
            neighbor_row["vector_sha256"] = sha256(neighbor_path)
            neighbor_written = True
            neighbor_comparison = differences(neighbor_pair["shifted_rate"], neighbor_row["shifted_rate"],
                                              neighbor_pair["independent_check"]["metric_residual"],
                                              neighbor_row["independent_check"]["metric_residual"])
            neighbor_status = "converged"
        elif neighbor_status == "converged":
            neighbor_status = "failed_residual_target"
        neighbor_sidecar = {"format": "bressloff-angular-modes-279-neighbor-v1", "status": neighbor_status,
                            "output_written": neighbor_written, "n": N, "m": M, "eigenpair": neighbor_row,
                            "input_sha256": field_hash, "warm_start_sha256": sha256(neighbor_warm),
                            "comparison_to_m96": neighbor_comparison}
        if neighbor_written:
            (output_dir / "neighbor-279.json").write_text(json.dumps(neighbor_sidecar, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            validate_sidecar(neighbor_sidecar, neighbor_path)
    report = {"format": "bressloff-angular-modes-279-v1", "model_family": "bressloff_orientation_hypercolumn",
              "source_key": "bressloff-2001", "implementation_status": "M=120 N=279 weak Bloch rate refinement",
              "public_claim_level": "conditional numerical diagnostic", "rights_status": "generated summary metrics only",
              "calibration_claim_allowed": False, "stability_claim_allowed": False, "status": status,
              "input": {"file": field_path.name, "sha256": field_hash, "field_result": field_result.name,
                        "field_output_sha256": field_metadata["output_sha256"], "shape": list(field.shape), "dtype": "float64"},
              "n": N, "m": M, "p": P, "q": Q, "mu": MU, "bias": BIAS, "shift": list(SHIFT),
              "aperture_nodes": ORDER, "tol": 2e-12, "ncv": 12, "maxiter": 1000, "timeout_seconds": max_seconds,
              "operator": "real centered Fourier Toeplitz sectors.Field.symbol/multiply; 2I+J",
              "independent_check": "streamed physical Jacobian with spatial axes (0,1); retained slope metric",
              "inversion_defect": op.inversion_defect, "slope_fft_imaginary_defect": op.slope_fft_imaginary_defect,
              "warm_start": {"file": warm_path.name, "sha256": sha256(warm_path), "method": "scipy.signal.resample axis=2, normalized"},
              "first": first_sidecar, "neighbor": neighbor_sidecar,
              "eigenpair": row, "output_written": output_written, "comparison_to_m96": comparison,
              "neighbor_status": neighbor_status, "neighbor_output_written": neighbor_written,
              "evidence": ["Field sidecar output_sha256 and array validity were checked before construction.",
                           "M=120 real centered vector and M=120 physical Jacobian were checked independently."],
              "unresolved_limits": ["The calculation targets two modes on one sampled field and leaves spectral ordering open.",
                                    "The 0.1% comparison is unresolved unless the residual interval classification is above or below.",
                                    "No continuum, stability, calibration, or historical-state claim follows."],
              "next_discriminating_step": "Test angular sensitivity on a wider retained spatial band.",
              "reproducible_cli": "python tools/bressloff_angular_modes_279.py --field Figure38-119/angular_279/m120-279.npy --field-result Figure38-119/angular_279/result.json --warm Figure38-116/angular_polish/tight-279.npy --out-dir Figure38-119/angular_modes_279 --report replay/angular-modes-279.json --old-report reports/bressloff-angular-polish.json --neighbor-warm Figure38-117/neighbor_budget/neighbor-279-tight.npy --neighbor-report reports/bressloff-neighbor-budget.json --max-seconds 3900"}
    report_path.parent.mkdir(parents=True, exist_ok=True)
    (output_dir / "neighbor-279.json").write_text(json.dumps(neighbor_sidecar, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (output_dir / "first-279.json").write_text(json.dumps(first_sidecar, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--field", type=Path, required=True)
    parser.add_argument("--field-result", type=Path, required=True)
    parser.add_argument("--warm", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--old-report", type=Path, required=True)
    parser.add_argument("--neighbor-warm", type=Path, required=True)
    parser.add_argument("--neighbor-report", type=Path, required=True)
    parser.add_argument("--max-seconds", type=float, default=SOLVE_TIMEOUT_SECONDS)
    args = parser.parse_args()
    if args.max_seconds <= 0 or len({p.resolve() for p in (args.field, args.field_result, args.warm, args.report)}) != 4:
        parser.error("invalid timeout or colliding input/output paths")
    result = run(args.field, args.field_result, args.warm, args.out_dir, args.report, args.old_report,
                 args.neighbor_warm, args.neighbor_report, args.max_seconds)
    print(json.dumps({"status": result["status"], "eigenpair": result["eigenpair"]}))


if __name__ == "__main__":
    main()
