"""Fixed-field N33/M96 translation-origin decomposition (no stationary solve)."""
import argparse
import hashlib
import importlib
import json
import os
import sys
from pathlib import Path

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np

N, M, MU = 33, 96, 0.9953930048807454
BIAS = 0.01
SOURCE_SHA256 = "b669eca76121b7f040fb23489553a571900d0b25243d2ed6285930f1387a9b6a"


def pad_single_hat(value, p):
    """Embed signed Fourier coefficients with forward-normalized transforms."""
    n = value.shape[0]
    if n % 2 == 0 or value.shape != (n, n) or p < n:
        raise ValueError("expected an odd square coefficient grid with p >= n")
    ids = np.rint(np.fft.fftfreq(n) * n).astype(int) % p
    out = np.zeros((p, p), dtype=complex)
    out[np.ix_(ids, ids)] = value
    return out


def fourier_translation_basis(value):
    """Return Q,R for signed-k translation columns in Fourier coordinates."""
    value = np.asarray(value, float)
    spectrum = np.fft.fft2(value, axes=(0, 1), norm="forward")
    scale = max(float(np.max(np.abs(spectrum))), 1.0)
    if np.max(np.abs(spectrum.imag)) > 1e-12 * scale:
        raise ValueError("field Fourier coefficients have non-negligible imaginary part")
    u = spectrum.real
    k = np.rint(np.fft.fftfreq(value.shape[0]) * value.shape[0])
    columns = np.column_stack([(k[:, None, None] * u).ravel(),
                               (k[None, :, None] * u).ravel()])
    q, r = np.linalg.qr(columns, mode="reduced")
    if np.linalg.matrix_rank(r) != 2:
        raise ValueError("translation generators are not independent")
    return q, r, spectrum


def transform_pair(pair, r):
    return np.asarray(pair) @ np.linalg.inv(np.asarray(r))


def k_apply_hat(coeff, diagonal, local):
    coeff = np.asarray(coeff)
    diagonal = np.asarray(diagonal)
    local = np.asarray(local)
    if coeff.ndim == 4:
        return diagonal[..., None] * coeff + np.einsum("...mr,mn->...nr", coeff, local)
    return diagonal * coeff + coeff @ local


def pause_guard(work):
    root = Path(work).resolve()
    base = next((candidate for candidate in (root, *root.parents)
                 if (candidate / "Figure38-124").exists()), root.parents[1])
    markers = (base / "Figure38-123" / "PAUSE", base / "Figure38-124" / "PAUSE",
               base / "Figure38-125" / "PAUSE")
    for marker in markers:
        if marker.exists():
            raise RuntimeError(f"PAUSE marker appeared: {marker}")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def run(source, work, repo_tools):
    pause_guard(work)
    repo_tools = str(Path(repo_tools).resolve())
    if repo_tools not in sys.path:
        sys.path.insert(0, repo_tools)
    schur = importlib.import_module("bressloff_schur_33")
    from bressloff_exchange import response
    field = np.load(source, allow_pickle=False)
    if field.shape != (N, N, M) or digest(source) != SOURCE_SHA256:
        raise ValueError("source field shape or verified SHA256 mismatch")
    op = schur.N33FourierOperator(field, shift=(0.0, 0.0))
    t_flat, r_basis, spectrum = fourier_translation_basis(field)
    n2m = N * N * M
    t_hat = t_flat.reshape(N, N, M, 2)
    gram = r_basis.T @ r_basis
    signed_k = np.rint(np.fft.fftfreq(N) * N)

    def sample_slope(field_hat, vectors_hat, p):
        slopes = np.empty((p, p, M), dtype=float)
        for angle in range(M):
            base = np.fft.ifft2(pad_single_hat(field_hat[..., angle], p), norm="forward").real
            slopes[..., angle] = response(base, BIAS)[1]
        result = np.empty((N, N, M, vectors_hat.shape[-1]), dtype=complex)
        for col in range(vectors_hat.shape[-1]):
            for angle in range(M):
                perturb = np.fft.ifft2(pad_single_hat(vectors_hat[..., angle, col], p), norm="forward")
                product_hat = np.fft.fft2(slopes[..., angle] * perturb, norm="forward")
                result[..., angle, col] = product_hat[np.ix_(signed_k.astype(int) % p,
                                                              signed_k.astype(int) % p)]
        return result, slopes

    def k_hat(value):
        return k_apply_hat(value, op.diagonal.reshape(N, N, M), op.local)

    def s_apply(value, slopes, p):
        result = np.empty_like(value, dtype=complex)
        ids = signed_k.astype(int) % p
        for col in range(value.shape[-1]):
            for angle in range(M):
                perturb = np.fft.ifft2(pad_single_hat(value[..., angle, col], p), norm="forward")
                product_hat = np.fft.fft2(slopes[..., angle] * perturb, norm="forward")
                result[..., angle, col] = product_hat[np.ix_(ids, ids)]
        return result

    records = []
    for p in (3 * N, 5 * N, 7 * N, 9 * N):
        pause_guard(work)
        f_hat = np.empty((N, N, M), dtype=complex)
        from bressloff_exchange import response
        for angle in range(M):
            base = np.fft.ifft2(pad_single_hat(spectrum.real[..., angle], p), norm="forward").real
            f_hat[..., angle] = np.fft.fft2(response(base, BIAS)[0], norm="forward")[np.ix_(signed_k.astype(int) % p,
                                                                                         signed_k.astype(int) % p)]
        st, slopes = sample_slope(spectrum.real, t_hat, p)
        d_f_raw = np.stack((signed_k[:, None, None] * f_hat, signed_k[None, :, None] * f_hat), axis=-1)
        d_u_raw = np.stack((signed_k[:, None, None] * spectrum.real, signed_k[None, :, None] * spectrum.real), axis=-1)
        d_f = transform_pair(d_f_raw, r_basis)
        d_u = transform_pair(d_u_raw, r_basis)
        minus_df = d_u - MU * k_hat(d_f)
        defect = MU * k_hat(d_f - st)
        minus_j = d_u - MU * k_hat(st)
        closure = np.sqrt(np.sum(np.abs(minus_j - (minus_df + defect)) ** 2, axis=(0, 1, 2))).real.tolist()
        h_vectors = s_apply(minus_j, slopes, p)
        projected_minus_df = np.real(np.tensordot(t_flat.T, s_apply(minus_df, slopes, p).reshape(n2m, 2), axes=(1, 0)))
        projected_defect = np.real(np.tensordot(t_flat.T, s_apply(defect, slopes, p).reshape(n2m, 2), axes=(1, 0)))
        h_flat = h_vectors.reshape(n2m, 2)
        block = np.real(t_flat.T @ h_flat)
        block = (block + block.T) / 2.0
        residual = h_flat - t_flat @ (t_flat.T @ h_flat)
        closure_values = [float(x) for x in closure]
        if max(closure_values) > 1e-12:
            raise ArithmeticError("translation decomposition closure exceeded 1e-12")
        alias_projected_norm = float(np.linalg.norm(projected_defect, 2))
        eigenvalues = np.linalg.eigvalsh(block)
        if np.linalg.norm(block - projected_minus_df - projected_defect, 2) > 1e-14:
            raise ArithmeticError("projected translation block did not recombine")
        row = {"response_grid": p, "translation_convention": "signed k; common i suppressed; T=Q",
               "fourier_imag_guard": float(np.max(np.abs(spectrum.imag))), "translation_gram": gram.tolist(),
               "signed_translation_block_H": block.tolist(), "ordinary_translated_block_H": block.tolist(),
               "block_eigenvalues": eigenvalues.tolist(),
               "projected_minus_DF": projected_minus_df.tolist(), "projected_nonlinear_defect": projected_defect.tolist(),
               "projected_nonlinear_defect_spectral_norm": alias_projected_norm,
               "raw_generator_norms": [float(np.linalg.norm(r_basis[:, i])) for i in range(2)],
               "raw_H_generator_norms": [float(np.linalg.norm(h_flat @ r_basis[:, i])) for i in range(2)],
               "stationary_residual_derivative_norms": [float(np.linalg.norm(minus_df[:, :, :, i])) for i in range(2)],
               "nonlinear_sampling_defect_norms": [float(np.linalg.norm(defect[:, :, :, i])) for i in range(2)],
               "minus_J_translation_norms": [float(np.linalg.norm(minus_j[:, :, :, i])) for i in range(2)],
               "decomposition_closure_norms": closure_values,
               "projected_residual_out_of_translation_span": [float(np.linalg.norm(residual[:, i])) for i in range(2)],
               "projected_residual_out_of_translation_span_spectral_norm": float(np.linalg.svd(residual, compute_uv=False)[0]),
               "H_imag_norms": [float(np.linalg.norm(h_vectors[..., i].imag)) for i in range(2)]}
        if p == 5 * N:
            direct = []
            for col in range(2):
                direct_value = op.H(t_hat[..., col].reshape(N * N, M)).reshape(N, N, M)
                direct.append(float(np.linalg.norm(direct_value - h_vectors[..., col])))
            if max(direct) > 1e-14:
                raise ArithmeticError("Fourier and resampled actions disagree at 5N")
            row["direct_N33FourierOperator_H_action_error"] = direct
        records.append(row)
    return {"format": "bressloff-translation-origin-v1", "model_family": "bressloff_orientation_hypercolumn",
            "source_key": "bressloff-2001", "implementation_status": "complete fixed-field streamed decomposition",
            "public_claim_level": "finite conditional numerical diagnostic", "rights_status": "generated summary metrics only",
            "calibration_claim_allowed": False, "stability_claim_allowed": False, "n": N, "m": M, "mu": MU,
            "source": {"path": "Figure38-121/gap_scan/corrected-n33-5n.npy", "sha256": digest(source), "shape": list(field.shape)},
            "margin_comparison": {"assumed_margin": 5e-12, "interpretation": "diagnostic comparison only; margin not changed"},
            "basis": "raw translation columns G=Q R, projections use Q, raw norms use G",
            "records": records, "limits": ["Same N33/M96 stationary field at every response grid; no new stationary solve.",
            "Ordinary H blocks and residual decompositions are not eigenvalue sign proofs.", "No continuum or global stability claim."],
            "reproducible_cli": "python tools/bressloff_translation_origin.py --source Figure38-121/gap_scan/corrected-n33-5n.npy --work Figure38-125/translation_origin --repo-tools tools --out reports/bressloff-translation-origin.json"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--repo-tools", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.source, args.work, args.repo_tools)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
