"""Streamed two-dimensional response-form bound for the M96 weak-shift pair.

The production calculation keeps only 2x2 matrices and per-basis high-tail
energies.  It never constructs the 3N Jacobian.  The Schur inequality used is
``L - B* H^-1 B >= L - ||c||^2 I``; ``c`` is a Cauchy bound on each
column of the high residual.  Thus the two-dimensional complex span is
handled together, while the complementary low space remains explicitly
unresolved.
"""
import argparse
import hashlib
import json
import os
import tempfile
import zipfile
from pathlib import Path

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np
from scipy.linalg import eigvalsh
from bressloff_exchange import response

Q = 1.0036017573926368
MU = 0.9953930048807454
BIAS = 0.01
SHIFT = (0.009003755154396532, 0.004017676080134898)
CUTOFF = 99
EXPECTED_FIELDS = {
    243: "db3c70b01e8d393399619cb401d32633c3b8e1c051c51702ea368990a3476ab0",
    279: "67497e91750395a8a914a72879aed2fd7eb057da5d6413bdcdbbbf14636a00dd",
}
EXPECTED_TIGHT = {
    243: "fc13eb940003ea68b6364042a77f7db3f9f1c32d206c3be29048d6b3f5fc2d53",
    279: "bdef38ad11891bb7877854c19addb73d0fca7db00d6dd7d39a3eb799ec8e2316",
}
EXPECTED_NEIGHBOR = {
    243: "ae997216fa698d48d3fd0b0575b525fa5ecdb216f6fd0627b260b976d8098a47",
    279: "27b65afd5ab9cf78969f2294242e765ec5fe9d1ab2d0a268ca0941715b86317b",
}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def high_mask(n, cutoff=CUTOFF):
    """High mask in native FFT order, matching the centered rate convention."""
    k = np.rint(np.fft.fftfreq(n) * n).astype(int)
    return (np.abs(k[:, None]) > cutoff) | (np.abs(k[None, :]) > cutoff)


def high_margin(n, schedule_error):
    k = np.rint(np.fft.fftfreq(n) * n).astype(int)
    i, j = k[:, None] + SHIFT[0], k[None, :] + SHIFT[1]
    radius = Q * np.sqrt(i * i - i * j + j * j)
    high = high_mask(n)
    if not high.any():
        raise ValueError("empty high mask")
    tau = (.2 * np.sqrt(2 / np.pi) / np.sqrt(radius[high] ** 2 - 64)
           + .3 * np.exp(-32) + schedule_error + .2 * np.exp(-50))
    gamma_high = 1 - BIAS ** 2 - MU * (1.00000001 + tau)
    if np.any(gamma_high <= 0) or not np.isfinite(gamma_high).all():
        raise ValueError("nonpositive high response margin")
    gamma = np.ones_like(radius)
    gamma[high] = gamma_high
    return high, gamma, radius, float(gamma_high.min()), float(gamma_high.max())


def weighted_high_gram(bases, gamma, cutoff=CUTOFF):
    """Compute native-order weighted high Gram from centered coefficient bases."""
    if len(bases) != 2 or any(np.asarray(v).ndim != 3 for v in bases):
        raise ValueError("expected two coefficient bases")
    n = bases[0].shape[0]
    if any(v.shape != (n, n, bases[0].shape[2]) for v in bases) or gamma.shape != (n, n):
        raise ValueError("mismatched coefficient or gamma shapes")
    native = [np.fft.ifftshift(v, axes=(0, 1)) for v in bases]
    high = high_mask(n, cutoff)
    return np.array([[np.sum(np.conj(native[i][high]) * native[j][high] /
                             gamma[high, None]) for j in range(2)] for i in range(2)],
                     dtype=complex)


def _lift_centered(x, p):
    """Embed centered Fourier coefficients at integer indices, then ifft."""
    n = x.shape[0]
    if x.shape[:2] != (n, n) or p < 3 * n:
        raise ValueError("expected centered square coefficients and a 3N grid")
    source = np.fft.ifftshift(x, axes=(0, 1))
    out = np.zeros((p, p), dtype=complex)
    native = np.rint(np.fft.fftfreq(n) * n).astype(int)
    target = np.mod(native, p)
    out[np.ix_(target, target)] = source
    return np.fft.ifft2(out, norm="forward")


def _lift_physical(x, p):
    """Lift an N-grid physical field through its native Fourier coefficients."""
    return _lift_centered(np.fft.fftshift(np.fft.fft2(x, norm="forward")), p)


def streamed_response_gram(field, bases, schedule_error):
    """Return G=<lift(v),S lift(w)> and high weighted energies.

    The loop is by orientation; at most two lifted basis channels, their
    response products, and FFT scratch are live at once.
    """
    n, _, m = field.shape
    p = 3 * n
    if field.shape != (n, n, 96) or len(bases) != 2:
        raise ValueError("expected M96 field and two bases")
    high, gamma, _, gmin, gmax = high_margin(n, schedule_error)
    kp = np.rint(np.fft.fftfreq(p) * p).astype(int)
    high3 = (np.abs(kp[:, None]) > CUTOFF) | (np.abs(kp[None, :]) > CUTOFF)
    gram = np.zeros((2, 2), dtype=complex)
    high_gram = np.zeros((2, 2), dtype=complex)
    weighted = np.zeros((2, 2), dtype=float)
    for angle in range(m):
        base = _lift_physical(field[..., angle], p).real
        slope = response(base, BIAS)[1]
        lifted = [_lift_centered(v[..., angle], p) for v in bases]
        z = [slope * v for v in lifted]
        coeff = [np.fft.fft2(x, norm="forward") for x in z]
        for i in range(2):
            for j in range(2):
                gram[i, j] += np.vdot(lifted[i], z[j]) / (p * p)
                high_gram[i, j] += np.vdot(coeff[i][high3], coeff[j][high3])
        del base, slope, lifted, z, coeff
    gram = (gram + gram.conj().T) / 2
    high_gram = (high_gram + high_gram.conj().T) / 2
    if np.min(np.linalg.eigvalsh(gram).real) <= 0:
        raise ValueError("singular or invalid response Gram")
    return gram, high_gram, weighted, (gmin, gmax)


def schur_span_bound(gram, rates, residuals, high_vectors, gamma, slope_floor):
    """Bound the full complex span, including cross terms, by a 2x2 Schur form."""
    gram = np.asarray(gram, complex)
    rates = np.asarray(rates, float)
    residuals = np.asarray(residuals, float)
    high_vectors = np.asarray(high_vectors, complex)
    gamma = np.asarray(gamma, float)
    if (gram.shape != (2, 2) or np.any(rates >= 0) or np.any(residuals < 0)
            or high_vectors.shape != (2, 2) or gamma.ndim != 2
            or slope_floor <= 0):
        raise ValueError("invalid span inputs")
    gamma_min = float(gamma.min())
    if gamma_min <= 0 or np.any(~np.isfinite(gram)) or np.any(~np.isfinite(high_vectors)):
        raise ValueError("invalid high margin")
    nominal = -(gram @ np.diag(rates) + np.diag(rates) @ gram) / 2
    lam_max = float(np.max(np.linalg.eigvalsh(gram).real))
    residual_bound = np.sqrt(lam_max) * np.sqrt(np.sum(np.real(np.diag(gram)) * residuals ** 2))
    c = np.abs(rates) * np.sqrt(np.maximum(0., np.real(np.diag(high_vectors))))
    c += np.sqrt(np.real(np.diag(gram))) * residuals / np.sqrt(gamma_min * slope_floor)
    # The column-wise Cauchy bound is ||c||^2 ||x||^2, hence a scalar identity.
    penalty_scalar = float(np.vdot(c, c).real)
    lower_form = nominal - (residual_bound + penalty_scalar) * np.eye(2)
    lower = eigvalsh(lower_form, gram)[0]
    upper = eigvalsh(nominal + (residual_bound + penalty_scalar) * np.eye(2), gram)[-1]
    return dict(gram_real=gram.real.tolist(), gram_imag=gram.imag.tolist(),
                nominal_form_real=nominal.real.tolist(), nominal_form_imag=nominal.imag.tolist(),
                high_column_bounds=c.tolist(), residual_bound=float(residual_bound),
                penalty_scalar=float(penalty_scalar), generalized_lower=float(lower),
                generalized_upper=float(upper), cross_term=[float(gram[0, 1].real), float(gram[0, 1].imag)])


def manufactured_schur():
    """Exact dense complex regression with mixed and opposite columns."""
    g = np.array([[1., .2 + .1j], [.2 - .1j, 1.3]])
    low = np.array([[.8, .12 - .03j], [.12 + .03j, .7]])
    b = np.array([[.1 + .02j, -.04], [.03, -.08 + .01j]])
    high = np.diag([.5, .7])
    exact = low - b.conj().T @ np.linalg.solve(high, b)
    c = np.linalg.norm(b, axis=0) / np.sqrt(.5)
    bound = low - np.vdot(c, c).real * np.eye(2)
    return float(eigvalsh(bound, g)[0]), float(eigvalsh(exact, g)[0])


def _extract(zip_path, work):
    with zipfile.ZipFile(zip_path) as archive:
        for n in ("angular_polish/tight-243.npy", "angular_polish/tight-279.npy",
                  "angular_neighbor/neighbor-243.npy", "angular_neighbor/neighbor-279.npy"):
            target = work / Path(n).name
            target.write_bytes(archive.read(n))
    return work


def row(n, fields, vectors, report):
    fpath = fields / f"m96-{n}.npy"
    if digest(fpath) != EXPECTED_FIELDS[n]:
        raise ValueError(f"field SHA mismatch for N={n}")
    field = np.load(fpath, allow_pickle=False)
    bases = [np.load(vectors / f"tight-{n}.npy", allow_pickle=False),
             np.load(vectors / f"neighbor-{n}.npy", allow_pickle=False)]
    if any(x.shape != (n, n, 96) or not np.isfinite(x).all() for x in [field, *bases]):
        raise ValueError("invalid field or vector data")
    if any(abs(np.linalg.norm(x) - 1) > 1e-10 for x in bases):
        raise ValueError("basis vectors are not unit normalized")
    if digest(vectors / f"tight-{n}.npy") != EXPECTED_TIGHT[n]:
        raise ValueError(f"tight vector SHA mismatch for N={n}")
    if digest(vectors / f"neighbor-{n}.npy") != EXPECTED_NEIGHBOR[n]:
        raise ValueError(f"neighbor vector SHA mismatch for N={n}")
    orders = {243: 2273, 279: 2617}
    transfer = report["transfer"][str(n)]
    gram, high_gram, _, margins = streamed_response_gram(field, bases, transfer["schedule_error"])
    gamma = high_margin(n, transfer["schedule_error"])[1]
    high_weighted = weighted_high_gram(bases, gamma)
    rates = np.array([report["polish"][str(n)]["rate"], report["neighbor"][str(n)]["rate"]])
    residuals = np.array([report["polish"][str(n)]["metric_residual"], report["neighbor"][str(n)]["metric_residual"]])
    bound = schur_span_bound(gram, rates, residuals, high_weighted, gamma, transfer["slope_floor"])
    return dict(n=n, p=3*n, m=96, field_sha256=digest(fpath), rates=rates.tolist(), metric_residuals=residuals.tolist(),
                vector_sha256=[digest(vectors / f"tight-{n}.npy"), digest(vectors / f"neighbor-{n}.npy")],
                response_gram_real=gram.real.tolist(), response_gram_imag=gram.imag.tolist(),
                response_gram_diagonal=gram.diagonal().real.tolist(), high_z_gram=high_gram.real.tolist(),
                high_weighted_gram_real=high_weighted.real.tolist(), high_weighted_gram_imag=high_weighted.imag.tolist(),
                slope_floor=transfer["slope_floor"], schedule_error=transfer["schedule_error"],
                high_margin={"min": margins[0], "max": margins[1]}, **bound)


def run(fields, archive, out):
    report = {"polish": {}, "neighbor": {}, "transfer": {}}
    root = Path(__file__).resolve().parents[1] / "reports"
    for key, name in (("polish", "bressloff-angular-polish.json"), ("neighbor", "bressloff-angular-neighbor.json")):
        data = json.loads((root / name).read_bytes())
        if key == "polish":
            report[key] = data["runs"]
        else:
            report[key]["243"] = data["eigenpair"]["independent_check"]
            report[key]["243"].update(rate=data["eigenpair"]["shifted_rate"], metric_residual=data["eigenpair"]["independent_check"]["metric_residual"])
            fine = json.loads((root / "bressloff-angular-neighbor-fine.json").read_bytes())["eigenpair"]["independent_check"]
            report[key]["279"] = dict(fine, rate=json.loads((root / "bressloff-angular-neighbor-fine.json").read_bytes())["eigenpair"]["shifted_rate"], metric_residual=fine["metric_residual"])
    transfer = json.loads((root / "bressloff-mode-transfer.json").read_bytes())
    report["transfer"] = {str(r["n"]): r for r in transfer["rows"]}
    schedule = json.loads((root / "bressloff-translation-form.json").read_bytes())
    for r in schedule["rows"]:
        report["transfer"][str(r["n"])] ["schedule_error"] = r["schedule_error"]
    with tempfile.TemporaryDirectory(prefix="mixed-plane-", dir=out.parent) as temp:
        vectors = _extract(archive, Path(temp))
        rows = [row(n, fields, vectors, report) for n in (243, 279)]
    result = dict(format="bressloff-mixed-plane-v1", model_family="bressloff_orientation_hypercolumn",
                  source_key="bressloff-2001", implementation_status="frequency-dependent streamed 2D complex response-form Schur bound",
                  public_claim_level="finite-band conditional diagnostic", rights_status="generated summary metrics only",
                  calibration_claim_allowed=False, stability_claim_allowed=False, cutoff=CUTOFF,
                  shift=list(SHIFT), rows=rows,
                  manufactured_exact_schur={"bound_lower": manufactured_schur()[0], "exact_lower": manufactured_schur()[1]},
                  scope="Two-dimensional complex span of the polished and neighboring M96 responses; all retained high completions in the 3N response calculation.",
                  evidence=["3N response Gram and high Gram are streamed orientation by orientation.",
                            "Frequency-dependent high margins are applied before the 2x2 Schur penalty.",
                            "Verified 1.16 metric residuals are included in each high-residual column bound."],
                  unresolved=["Complementary low space is not bounded and no spectral ordering follows.",
                              "The response uses a 3N grid and the aperture uses finite quadrature.",
                              "Floating point inequalities are not directed-rounded."],
                  extension_thresholds={"sufficient_condition": "lambda_min(L_low)-||C||_2^2/gamma_high > 0, with the same response metric and residual allowance"},
                  reproducible_cli="$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:PYTHONPATH='tools'; python tools/bressloff_mixed_plane.py --fields Figure38-115 --archive Figure38-116.zip --out Figure38-117/mixed_plane/report.json",
                  next_discriminating_step="Measure a certified low-complement block norm/margin on the same 3N aperture; do not extend this plane result to the remaining low space.")
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fields", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not args.archive.is_file() or not args.fields.is_dir():
        parser.error("fields directory and Figure38-116 archive are required")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    run(args.fields, args.archive, args.out)
