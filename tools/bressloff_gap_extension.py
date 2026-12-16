"""Matrix-free generalized (H,S) zero-shift gap extension for Figure 38.

The physical operator is J=-I+mu*D*S and H=-S*J.  No dense N>21 block is
formed.  Stationary fields are regenerated from the canonical N243 field by
the correction routine and are archived in gap_extension.
"""
import argparse
import copy
import hashlib
import json
import os
import shutil
from pathlib import Path

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np
from scipy.signal import resample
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
    def __init__(self, field, response_nodes=None, response_oversampling_factor=5):
        self.field = np.asarray(field, dtype=float)
        self.n, _, self.m = self.field.shape
        if self.m != M or self.field.shape[:2] != (self.n, self.n):
            raise ValueError("expected N-by-N-by-96 field")
        if response_nodes is None:
            if response_oversampling_factor not in (5, 7):
                raise ValueError("response oversampling factor must be 5 or 7")
            response_nodes = response_oversampling_factor * self.n
        if response_nodes < self.n:
            raise ValueError("response grid must not be smaller than the state grid")
        self.response_nodes = int(response_nodes)
        self.response_oversampling_factor = self.response_nodes // self.n
        self.p = self.response_nodes
        self.local = physical_local(M)
        self.diagonal = make_diagonal(self.n, M, Q, (0.0, 0.0),
                                      int(stationary_components(self.n)[2]))
        self.slope = np.empty((self.response_nodes, self.response_nodes, M), dtype=float)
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


def scan(field, seed=SEED, response_oversampling_factor=5, return_mode=False):
    op = GeneralizedOperator(field, response_oversampling_factor=response_oversampling_factor)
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
    result = {"operator_dimension": op.size, "response_nodes": op.response_nodes,
            "response_oversampling_factor": response_oversampling_factor,
            "eigenvalue_method": "scipy.sparse.linalg.eigs on 2I+J, which=LR; no shift-invert",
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
    if return_mode:
        return result, mode
    return result


def centered_fourier_pad(value, target_n):
    """Pad a real spatial field by centered Fourier insertion."""
    value = np.asarray(value)
    n = value.shape[0]
    if value.ndim != 3 or value.shape[1] != n or target_n < n:
        raise ValueError("expected a square field and a larger target grid")
    spectrum = np.fft.fftshift(np.fft.fft2(value, axes=(0, 1), norm="ortho"), axes=(0, 1))
    padded = np.zeros((target_n, target_n, value.shape[2]), dtype=complex)
    start = (target_n - n) // 2
    padded[start:start + n, start:start + n] = spectrum
    return np.fft.ifft2(np.fft.ifftshift(padded, axes=(0, 1)), axes=(0, 1), norm="ortho").real


def absolute_padded_cosine(left, right):
    """Return a phase-invariant cosine after centered Fourier padding."""
    target = max(left.shape[0], right.shape[0])
    left_pad = centered_fourier_pad(left, target).ravel().astype(complex)
    right_pad = centered_fourier_pad(right, target).ravel().astype(complex)
    denominator = np.linalg.norm(left_pad) * np.linalg.norm(right_pad)
    if not np.isfinite(denominator) or denominator <= 0:
        raise ArithmeticError("mode has zero or non-finite padded norm")
    return float(abs(np.vdot(left_pad, right_pad)) / denominator)


def response_resampling_sensitivity(field, mode, scan_rate):
    """Audit angular diagonal order at fixed 7N spatial response samples."""
    n = field.shape[0]
    spatial_response_nodes = 7 * n
    scheduled_order = int(stationary_components(n)[2])
    increased_order = scheduled_order + 50
    mode = np.asarray(mode, dtype=float)
    mode = mode / np.linalg.norm(mode)

    def lift(value, points):
        return resample(resample(value, points, axis=0), points, axis=1)

    lifted_field = lift(field, spatial_response_nodes)
    lifted_mode = lift(mode, spatial_response_nodes)
    slope = response(lifted_field, BIAS)[1]
    sv = lift(lifted_mode * slope, n)
    fft = np.fft.fft2(sv, axes=(0, 1))
    checks = {}
    for label, angular_order in (("scheduled", scheduled_order),
                                 ("scheduled_plus_50", increased_order)):
        diagonal = make_diagonal(n, M, Q, (0.0, 0.0), angular_order)
        w = mode - MU * np.fft.ifft2(
            diagonal * fft + fft @ physical_local(M), axes=(0, 1)).real
        rate = np.vdot(sv, w) / np.vdot(sv, mode)
        residual = np.linalg.norm(w - rate * mode)
        checks[label] = {"angular_order": angular_order,
                         "angular_nodes": angular_order,
                         "rate": [float(rate.real), float(rate.imag)],
                         "eigen_residual": float(residual)}
    scheduled_rate = checks["scheduled"]["rate"][0]
    increased_rate = checks["scheduled_plus_50"]["rate"][0]
    result = {"grid": int(n), "field_and_mode_fixed": True,
              "spatial_response_nodes": spatial_response_nodes,
              "spatial_response_sampling": "same 7N samples in both checks",
              "angular_sensitivity": "scheduled diagonal order versus scheduled plus 50 angular nodes",
              "scan_third_rate": float(scan_rate),
              "scheduled": checks["scheduled"],
              "scheduled_plus_50": checks["scheduled_plus_50"],
              "scheduled_minus_scan_rate": scheduled_rate - scan_rate,
              "angular_rate_change": increased_rate - scheduled_rate,
              "rate_change_acceptance": 1.0e-10,
              "eigen_residual_acceptance": 1.0e-9,
              "resampling_method": "scipy.signal.resample in both spatial axes",
              "field_drift_excluded": True}
    if abs(result["scheduled_minus_scan_rate"]) >= result["rate_change_acceptance"]:
        raise ArithmeticError("scheduled angular audit disagrees with scan rate")
    if abs(result["angular_rate_change"]) >= result["rate_change_acceptance"]:
        raise ArithmeticError("angular-order rate changed beyond acceptance")
    if max(checks["scheduled"]["eigen_residual"],
           checks["scheduled_plus_50"]["eigen_residual"]) >= result["eigen_residual_acceptance"]:
        raise ArithmeticError("angular-order residual exceeds acceptance")
    return result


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
    corrected, history = correct_field(initial, work / "status.txt", pause, max_steps=200, factor=5)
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


def _archive_file(archive_root, record):
    return Path(archive_root) / Path(record["path"]).name


def portable_work_label(work):
    figure_root = next(candidate for candidate in (work.resolve(), *work.resolve().parents)
                       if candidate.name == "Figure38-122")
    return work.resolve().relative_to(figure_root.parent)


def replay_archived_scan(report_input, archive_root, work, out):
    """Explicitly replay archived fields and modes without an eigensolve."""
    report = copy.deepcopy(json.loads(Path(report_input).read_text(encoding="utf-8")))
    work.mkdir(parents=True, exist_ok=True)
    (work / "status.txt").write_text(
        f"running; pid={os.getpid()}; iterations=0; results=explicit_replay\n", encoding="utf-8")
    modes = {}
    for row in report["rows"]:
        n = int(row["n"])
        field_record = report["fields"][str(n)]
        source_field = _archive_file(archive_root, field_record)
        source_mode = _archive_file(archive_root, field_record["third_mode"])
        if sha256(source_field) != field_record["sha256"] or sha256(source_mode) != field_record["third_mode"]["sha256"]:
            raise ArithmeticError(f"archive hash mismatch for N{n}")
        target_field = work / source_field.name
        target_mode = work / source_mode.name
        if source_field.resolve() != target_field.resolve():
            shutil.copyfile(source_field, target_field)
        if source_mode.resolve() != target_mode.resolve():
            shutil.copyfile(source_mode, target_mode)
        modes[n] = np.load(target_mode, allow_pickle=False)
        work_label = portable_work_label(work)
        field_record["path"] = str(work_label / target_field.name).replace("\\", "/")
        field_record["third_mode"]["path"] = str(work_label / target_mode.name).replace("\\", "/")
        row["scan"]["response_nodes"] = 5 * n
    report["format"] = "bressloff-gap-extension-v1"
    report["response_oversampling_schedule"] = {
        "stationary_correction_spatial_response": "5N",
        "stationary_check_spatial_response": "7N",
        "angular_sensitivity_spatial_response": "fixed 7N",
        "angular_sensitivity": "scheduled angular order versus scheduled plus 50 angular nodes"}
    report["response_resampling_sensitivity"] = {
        str(n): response_resampling_sensitivity(
            np.load(work / f"corrected-n{n}-5n.npy", allow_pickle=False), modes[n],
            report["rows"][i]["scan"]["third_mode"]["rate"][0])
        for i, n in enumerate((33, 39, 45))}
    report["replay_cli"] = "python tools/bressloff_gap_extension.py --source-root Figure38-115 --work Figure38-122/gap_extension/replay_check --out Figure38-122/gap_extension/replay_check/bressloff-gap-extension.json --replay-report reports/bressloff-gap-extension.json --replay-archive-root Figure38-122/gap_extension"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (work / "status.txt").write_text(
        f"finished; pid={os.getpid()}; iterations=0; results=verified-explicit-replay; report={out.name}\n",
        encoding="utf-8")
    return report


def run(source_root, work, out):
    work.mkdir(parents=True, exist_ok=True)
    pause = work.parent / "PAUSE"
    source = Path(source_root) / "m96-243.npy"
    if not source.exists():
        raise FileNotFoundError(source)
    grid_values = (33, 39, 45)
    result = {"format": "bressloff-gap-extension-v1", "model_family": "bressloff_orientation_hypercolumn",
              "source_key": "bressloff-2001", "implementation_status": "bounded generalized zero-shift gap extension",
              "public_claim_level": "conditional finite-grid numerical diagnostic", "rights_status": "generated summary metrics only",
              "calibration_claim_allowed": False, "stability_claim_allowed": False,
              "q": Q, "mu": MU, "bias": BIAS, "orientations": M, "shift": [0.0, 0.0],
              "response_oversampling_schedule": {"stationary_correction_spatial_response": "5N",
                                                  "stationary_check_spatial_response": "7N",
                                                  "angular_sensitivity_spatial_response": "fixed 7N",
                                                  "angular_sensitivity": "scheduled angular order versus scheduled plus 50 angular nodes"},
              "canonical_source": {"path": "Figure38-115/m96-243.npy", "sha256": sha256(source)},
              "control": {"n": 33, "source": "canonical N243 regenerated with factor=5 correction"},
              "fields": {}, "rows": [],
              "limits": ["No dense WIDER N>21 block was formed.",
                         "N33/N39/N45 generalized rates are finite-grid diagnostics and do not establish calibration or stability.",
                         "Centered Fourier-padding cosines compare mode shapes and are not continuum convergence tests.",
                         "The N99 M48 96-node filter gap is a different finite model and is not inferred here."]}
    modes = {}
    work_label = portable_work_label(work)
    for index, n in enumerate(grid_values, start=1):
        if pause.exists():
            raise RuntimeError("PAUSE marker appeared")
        (work / "status.txt").write_text(
            f"running; pid={os.getpid()}; iterations={index - 1}; results=correcting N{n}\n", encoding="utf-8")
        path, history, d, provenance = make_field(source, n, work, pause)
        field = np.load(path, allow_pickle=False)
        if provenance["corrected_sha256"] != sha256(path):
            raise ArithmeticError(f"stored field hash changed for N{n}")
        scan_result, mode = scan(field, return_mode=True)
        mode_path = work / f"third-mode-n{n}.npy"
        np.save(mode_path, mode, allow_pickle=False)
        mode_hash = sha256(mode_path)
        if not np.array_equal(np.load(mode_path, allow_pickle=False), mode):
            raise ArithmeticError(f"stored mode changed for N{n}")
        field_record = {"path": f"{work_label.as_posix()}/{path.name}", "shape": list(field.shape),
                        "sha256": sha256(path), "stationary_5n_7n": d,
                        "correction_iterations": provenance["correction_iterations"],
                        "provenance": provenance,
                        "third_mode": {"path": f"{work_label.as_posix()}/{mode_path.name}",
                                       "shape": list(mode.shape), "sha256": mode_hash}}
        result["fields"][str(n)] = field_record
        modes[n] = mode
        result["rows"].append({"n": n, "field": field_record, "scan": scan_result})
    result["mode_tracking"] = []
    for left_n, right_n in zip(grid_values, grid_values[1:]):
        result["mode_tracking"].append({"from_n": left_n, "to_n": right_n,
                                         "absolute_centered_fourier_padded_cosine": absolute_padded_cosine(modes[left_n], modes[right_n])})
    result["mode_tracking_to_n33"] = [{"n": n, "absolute_centered_fourier_padded_cosine": absolute_padded_cosine(modes[33], modes[n])}
                                       for n in grid_values]
    result["response_oversampling_schedule"] = {
        "stationary_correction_spatial_response": "5N",
        "stationary_check_spatial_response": "7N",
        "angular_sensitivity_spatial_response": "fixed 7N",
        "angular_sensitivity": "scheduled angular order versus scheduled plus 50 angular nodes"}
    result["response_resampling_sensitivity"] = {
        str(n): response_resampling_sensitivity(
            np.load(work / f"corrected-n{n}-5n.npy", allow_pickle=False), modes[n],
            result["rows"][i]["scan"]["third_mode"]["rate"][0])
        for i, n in enumerate(grid_values)}
    result["third_rate_trend"] = [{"n": row["n"], "third_rate": row["scan"]["third_mode"]["rate"][0],
                                   "relative_to_0.0015": row["scan"]["third_mode"]["rate"][0] - .0015}
                                  for row in result["rows"]]
    result["reproducible_cli"] = "$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:PYTHONPATH='tools'; python tools/bressloff_gap_extension.py --source-root Figure38-115 --work Figure38-122/gap_extension --out reports/bressloff-gap-extension.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (work / "status.txt").write_text(
        f"finished; pid={os.getpid()}; iterations={len(grid_values)}; results=verified; report=reports/bressloff-gap-extension.json\n",
        encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--replay-report", type=Path)
    parser.add_argument("--replay-archive-root", type=Path)
    args = parser.parse_args()
    if (args.replay_report is None) != (args.replay_archive_root is None):
        parser.error("--replay-report and --replay-archive-root must be supplied together")
    if args.replay_report is not None:
        replay_archived_scan(args.replay_report, args.replay_archive_root, args.work, args.out)
    else:
        run(args.source_root, args.work, args.out)
