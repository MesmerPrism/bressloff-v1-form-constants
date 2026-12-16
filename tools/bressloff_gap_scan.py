"""Matrix-free generalized (H,S) zero-shift gap scan for Figure 38.

The physical operator is J=-I+mu*D*S and H=-S*J.  No dense N>21 block is
formed.  Stationary fields are regenerated from the canonical N243 field by
the repository's read-only correction routine and are archived in gap_scan.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np
from scipy.sparse.linalg import LinearOperator, eigs

from bressloff_angular_correct import retained_fft, spatial_lift, rhs
from bressloff_angular_rate import BIAS, MU, Q, response, make_diagonal
from bressloff_angular_defect import physical_local
from bressloff_schur_action import correct_field, periodize_even, stationary_components

CANONICAL_SHA256 = "db3c70b01e8d393399619cb401d32633c3b8e1c051c51702ea368990a3476ab0"
EXPECTED_N21_SHA256 = "6e07fe178c6fac89faf689cf6b87624a2e9a9a60b086a9d2b0a1847a77b66b63"
EXPECTED_N21_RATE_120 = 0.0012671301375964423
M = 96
SEED = 380121


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def metric_apply(field, value, p):
    out = np.empty_like(value, dtype=complex)
    for k in range(M):
        lifted = spatial_lift(value[..., k], p)
        out[..., k] = np.fft.ifft2(
            retained_fft(field[..., k] * lifted, value.shape[0]),
            axes=(0, 1), norm="forward")
    return out


class GeneralizedOperator:
    def __init__(self, field):
        self.field = np.asarray(field, dtype=float)
        self.n, _, self.m = self.field.shape
        if self.m != M or self.field.shape[:2] != (self.n, self.n):
            raise ValueError("expected N-by-N-by-96 field")
        self.p = 5 * self.n
        self.local = physical_local(M)
        self.diagonal = make_diagonal(self.n, M, Q, (0.0, 0.0),
                                      int(stationary_components(self.n)[2]))
        self.slope = np.empty((self.p, self.p, M), dtype=float)
        for k in range(M):
            lifted = spatial_lift(self.field[..., k], self.p)
            self.slope[..., k] = response(lifted, BIAS)[1]
        if not np.isfinite(self.slope).all() or np.min(self.slope) <= 0:
            raise ValueError("invalid positive slope field")
        self.size = self.n * self.n * M

    def S(self, value):
        return metric_apply(self.slope, value.reshape(self.field.shape), self.p)

    def D(self, value):
        x = value.reshape(self.field.shape)
        band = np.fft.fft2(x, axes=(0, 1), norm="forward")
        return np.fft.ifft2(self.diagonal * band + band @ self.local,
                            axes=(0, 1), norm="forward")

    def J(self, value):
        x = value.reshape(self.field.shape)
        sx = self.S(x)
        return (-x + MU * self.D(sx)).ravel()

    def H(self, value):
        x = value.reshape(self.field.shape)
        return (-self.S(self.J(x))).ravel()

    def linear_j(self):
        return LinearOperator((self.size, self.size), matvec=self.J,
                              dtype=np.complex128)


def defects(field):
    diagonal, local, _ = stationary_components(field.shape[0])
    out = {}
    for factor in (5, 7):
        value = rhs(field, field.shape[0], factor * field.shape[0], Q, MU, BIAS,
                    diagonal, local)
        out[str(factor)] = {"max": float(np.max(np.abs(value))),
                            "rms": float(np.sqrt(np.mean(value * value))),
                            "finite": bool(np.isfinite(value).all())}
    return out


def translation_vectors(field):
    coeff = np.fft.fft2(field, axes=(0, 1), norm="forward")
    k = np.rint(np.fft.fftfreq(field.shape[0]) * field.shape[0])
    tx = np.fft.ifft2(1j * k[:, None, None] * coeff, axes=(0, 1), norm="forward").real
    ty = np.fft.ifft2(1j * k[None, :, None] * coeff, axes=(0, 1), norm="forward").real
    return [tx.ravel(), ty.ravel()]


def metric_orthonormalize(columns, apply_metric, tolerance=1.0e-12):
    """Orthonormalize columns in a positive metric, without phase choices."""
    columns = np.asarray(columns, dtype=complex)
    if columns.ndim != 2 or columns.shape[1] == 0:
        raise ValueError("columns must be a nonempty two-dimensional array")
    metric_columns = np.column_stack([apply_metric(columns[:, i]).ravel()
                                      for i in range(columns.shape[1])])
    gram = columns.conj().T @ metric_columns
    gram = (gram + gram.conj().T) / 2.0
    eigenvalues, vectors = np.linalg.eigh(gram)
    scale = max(float(np.max(np.abs(eigenvalues))), 1.0)
    if not np.isfinite(eigenvalues).all() or eigenvalues[0] <= tolerance * scale:
        raise ArithmeticError("translation/eigenvector plane is singular in the S metric")
    inverse_sqrt = (vectors * (eigenvalues ** -0.5)) @ vectors.conj().T
    orthonormal = columns @ inverse_sqrt
    error = np.linalg.norm(orthonormal.conj().T @
                           np.column_stack([apply_metric(orthonormal[:, i]).ravel()
                                            for i in range(orthonormal.shape[1])]) -
                           np.eye(columns.shape[1]))
    if not np.isfinite(error) or error > 1.0e-9:
        raise ArithmeticError("S-metric orthonormalization failed")
    return orthonormal, gram, eigenvalues


def principal_cosines(left, right, apply_metric):
    """Phase-invariant principal cosines between two S-orthonormal planes."""
    left = np.asarray(left, dtype=complex)
    right = np.asarray(right, dtype=complex)
    if left.ndim != 2 or right.ndim != 2 or left.shape[0] != right.shape[0]:
        raise ValueError("planes must have equal row dimensions")
    metric_right = np.column_stack([apply_metric(right[:, i]).ravel()
                                    for i in range(right.shape[1])])
    values = np.linalg.svd(left.conj().T @ metric_right, compute_uv=False)
    if not np.isfinite(values).all():
        raise ArithmeticError("principal cosine calculation failed")
    return np.sort(np.clip(values.real, 0.0, 1.0))[::-1]


def scan(field, seed=SEED):
    op = GeneralizedOperator(field)
    rng = np.random.default_rng(seed)
    v0 = rng.standard_normal(op.size)
    v0 /= np.linalg.norm(v0)
    shifted = LinearOperator((op.size, op.size),
                             matvec=lambda x: 2.0 * x + op.J(x),
                             dtype=np.complex128)
    values, vectors = eigs(shifted, k=6, which="LR", v0=v0.astype(complex),
                           ncv=24, tol=2.0e-10, maxiter=1600)
    rates = -(values - 2.0)
    order = np.argsort(rates.real)
    values, vectors, rates = values[order], vectors[:, order], rates[order]
    if not np.isfinite(values).all() or not np.isfinite(vectors).all():
        raise ArithmeticError("eigensolver returned non-finite values")
    if np.max(np.abs(rates[:4].imag)) > 1.0e-7:
        raise ArithmeticError("first four generalized rates are not numerically real")
    translations = translation_vectors(field)
    translation_matrix = np.column_stack(translations)
    translation_q, translation_gram, translation_metric_eigenvalues = metric_orthonormalize(
        translation_matrix, op.S)
    numerical_q, numerical_gram, numerical_metric_eigenvalues = metric_orthonormalize(
        vectors[:, :2], op.S)
    cosines = principal_cosines(translation_q, numerical_q, op.S)
    translation_residuals = [float(np.linalg.norm(op.J(t)) / np.linalg.norm(t))
                             for t in translations]
    if max(translation_residuals) > 1.0e-6:
        raise ArithmeticError("translation derivatives do not have near-zero J residuals")
    if cosines[0] < 0.9 or cosines[1] < 0.9:
        raise ArithmeticError("numerical first plane missed the translation plane")
    rows = []
    for idx in range(4):
        vec = vectors[:, idx]
        jres = np.linalg.norm(op.J(vec) + rates[idx] * vec) / np.linalg.norm(vec)
        hres = np.linalg.norm(op.H(vec) - rates[idx] * op.S(vec).ravel()) / np.linalg.norm(vec)
        rows.append({"index": idx, "rate": [float(rates[idx].real), float(rates[idx].imag)],
                     "shifted_eigenvalue": [float(values[idx].real), float(values[idx].imag)],
                     "j_residual": float(jres), "h_minus_rate_s_residual": float(hres),
                     "real_part_norm_ratio": float(np.linalg.norm(vec.real)/np.linalg.norm(vec))})
    if rows[2]["rate"][0] <= 0.0:
        raise ArithmeticError("third generalized rate has unexpected non-positive sign")
    raw = vectors[:, 2].real
    if np.linalg.norm(raw) < 1e-12:
        raw = vectors[:, 2].imag
    mode = raw.reshape(field.shape)
    inv = np.roll(mode[::-1, ::-1], (1, 1), (0, 1))
    even = 0.5 * (mode + inv)
    odd = 0.5 * (mode - inv)
    fft = np.fft.fft2(mode, axes=(0, 1), norm="forward")
    energy = np.sum(np.abs(fft) ** 2, axis=2)
    k = np.rint(np.fft.fftfreq(op.n) * op.n).astype(int)
    flat = np.argsort(energy.ravel())[::-1][:10]
    top = [{"kx": int(k[i // op.n]), "ky": int(k[i % op.n]),
            "energy_fraction": float(energy.ravel()[i] / max(energy.sum(), 1e-300))}
           for i in flat]
    # Keep the 3-vector Ritz calculation explicit and small, with physical blocks.
    bfields = [translations[0].reshape(field.shape), translations[1].reshape(field.shape), mode]
    sg = np.array([[np.vdot(a, op.S(b)).real for b in bfields] for a in bfields])
    hg = np.array([[np.vdot(a, -op.S(op.J(b))).real for b in bfields] for a in bfields])
    from scipy.linalg import eigh
    ritz = eigh((hg + hg.T)/2, (sg + sg.T)/2, check_finite=True)[0]
    weighted_vectors = np.column_stack([op.S(vectors[:, i]).ravel() for i in range(4)])
    weighted_gram = vectors[:, :4].conj().T @ weighted_vectors
    ritz_upper = float(np.max(ritz))
    if not np.isfinite(ritz_upper) or abs(ritz_upper - rows[2]["rate"][0]) > 1.0e-7:
        raise ArithmeticError("three-vector Ritz bound does not match third rate")
    return {"operator_dimension": op.size, "eigenvalue_method": "scipy.sparse.linalg.eigs on 2I+J, which=LR; no shift-invert",
            "seed": seed, "eigenpairs": rows, "weighted_orthogonality":
            [[[float(x.real), float(x.imag)] for x in row] for row in weighted_gram],
            "translation_j_residuals": translation_residuals,
            "translation_metric_gram": [[[float(x.real), float(x.imag)] for x in row]
                                         for row in translation_gram],
            "translation_metric_eigenvalues": translation_metric_eigenvalues.tolist(),
            "numerical_first_plane_metric_gram": [[[float(x.real), float(x.imag)] for x in row]
                                                   for row in numerical_gram],
            "numerical_first_plane_metric_eigenvalues": numerical_metric_eigenvalues.tolist(),
            "translation_plane_principal_cosines": cosines.tolist(),
            "third_mode": {"parity_even_fraction": float(np.vdot(even, even).real / np.vdot(mode, mode).real),
                           "parity_odd_fraction": float(np.vdot(odd, odd).real / np.vdot(mode, mode).real),
                           "spatial_frequency_top10": top,
                           "rate": rows[2]["rate"]},
            "three_vector_ritz_upper_bound": ritz_upper,
            "three_vector_ritz_values": ritz.tolist(),
            "three_vector_basis": "two Fourier translation derivatives plus real third eigs mode",
            "comparison_0015": {"threshold": 0.0015, "third_rate_real": rows[2]["rate"][0],
                                 "rising_or_falling_vs_threshold": "above" if rows[2]["rate"][0] > .0015 else "below"}}


def make_field(source, n, work, pause):
    source_field = np.load(source, allow_pickle=False)
    if source_field.shape != (243, 243, M) or sha256(source) != CANONICAL_SHA256:
        raise ValueError("source is not the canonical N243/M96 field")
    if pause.exists():
        raise RuntimeError("PAUSE marker present")
    initial = periodize_even(__import__("scipy.signal").signal.resample(
        __import__("scipy.signal").signal.resample(source_field, n, axis=0), n, axis=1))
    initial_sha256 = hashlib.sha256(np.ascontiguousarray(initial).tobytes()).hexdigest()
    target = work / f"corrected-n{n}-5n.npy"
    corrected, history = correct_field(initial, work / "status.txt", pause, max_steps=160, factor=5)
    d = defects(corrected)
    if max(d["5"]["max"], d["7"]["max"]) >= 1e-11:
        raise ArithmeticError(f"stationary defect too large: {d}")
    replay = work / f".replay-n{n}-5n.npy"
    np.save(replay, corrected, allow_pickle=False)
    replay_sha256 = sha256(replay)
    if target.exists() and sha256(target) != replay_sha256:
        replay.unlink()
        raise ArithmeticError(f"independent replay hash differs for N{n}")
    if not target.exists():
        replay.replace(target)
    else:
        replay.unlink()
    return target, history, d, {"source_sha256": sha256(source),
                                "initial_sha256": initial_sha256,
                                "corrected_sha256": replay_sha256,
                                "correction_iterations": max(len(history) - 1, 0)}


def run(source_root, work, out):
    work.mkdir(parents=True, exist_ok=True)
    pause = work.parent / "PAUSE"
    source = Path(source_root) / "m96-243.npy"
    if not source.exists():
        raise FileNotFoundError(source)
    result = {"format": "bressloff-gap-scan-v1", "model_family": "bressloff_orientation_hypercolumn",
              "source_key": "bressloff-2001", "implementation_status": "bounded generalized zero-shift gap scan",
              "public_claim_level": "conditional finite-grid numerical diagnostic", "rights_status": "generated summary metrics only",
              "calibration_claim_allowed": False, "stability_claim_allowed": False,
              "q": Q, "mu": MU, "bias": BIAS, "orientations": M, "shift": [0.0, 0.0],
              "canonical_source": {"path": "Figure38-115/m96-243.npy", "sha256": sha256(source)},
              "fields": {}, "rows": [], "comparison_limit": "N99 M48 96-node filter gap is a different finite model; comparison only, no inference.",
              "limits": ["No dense WIDER N>21 block was formed.", "Finite N21/N27/N33 generalized rates do not establish calibration or stability.", "N27/N33 are generated corrections from canonical N243, not independent continuum limits."]}
    for n in (21, 27, 33):
        if pause.exists(): raise RuntimeError("PAUSE marker appeared")
        path, history, d, provenance = make_field(source, n, work, pause)
        field = np.load(path, allow_pickle=False)
        if provenance["corrected_sha256"] != sha256(path):
            raise ArithmeticError(f"stored field hash changed for N{n}")
        result["fields"][str(n)] = {"path": f"Figure38-121/gap_scan/{path.name}", "shape": list(field.shape),
                                    "sha256": sha256(path), "stationary_5n_7n": d,
                                    "correction_iterations": provenance["correction_iterations"],
                                    "provenance": provenance}
        result["rows"].append({"n": n, "field": result["fields"][str(n)], "scan": scan(field)})
    result["third_rate_trend"] = [{"n": row["n"], "third_rate": row["scan"]["third_mode"]["rate"][0],
                                   "relative_to_0.0015": row["scan"]["third_mode"]["rate"][0] - .0015}
                                  for row in result["rows"]]
    n21 = result["fields"]["21"]
    if n21["sha256"] != EXPECTED_N21_SHA256:
        raise ArithmeticError("N21 replay does not match the confirmed 1.20 field")
    n21_rate = result["rows"][0]["scan"]["third_mode"]["rate"][0]
    result["matching_1_20"] = {"expected_n21_field_sha256": EXPECTED_N21_SHA256,
                                "observed_n21_field_sha256": n21["sha256"],
                                "prior_report_third_generalized_rate": EXPECTED_N21_RATE_120,
                                "replayed_third_rate": n21_rate,
                                "rate_difference": n21_rate - EXPECTED_N21_RATE_120,
                                "qualification": "same corrected N21 field; rate comparison is an independent eigs replay"}
    result["reproducible_cli"] = "$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:PYTHONPATH='tools'; python tools/bressloff_gap_scan.py --source-root Figure38-115 --work Figure38-121/gap_scan --out reports/bressloff-gap-scan.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (work / "status.txt").write_text(
        f"finished; pid={os.getpid()}; iterations=3; results=verified; report=reports/bressloff-gap-scan.json\n",
        encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.source_root, args.work, args.out)
