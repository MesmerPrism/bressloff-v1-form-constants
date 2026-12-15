"""Translation generators of the corrected one-cell field at fixed Fourier cutoff."""
import argparse
import io
import json
from pathlib import Path
from zipfile import ZipFile

import bressloff_oversample_stability as spec
from bressloff_oversample_stability import b, pad
import numpy as np
from scipy.fft import fft2, irfft, irfft2, rfft, rfft2


N, M = 99, 48
SAMPLES = (198, 297, 396)
DENSE = 1188
AXES = (0, 1)


def chunks(a):
    # One orientation at the largest grid. No full-size padded field is stored.
    size = min(4, max(1, 600000//a.p**2))
    for k in range(0, a.h.m, size):
        yield slice(k, k+size)


def derivative(u, axis):
    n = u.shape[axis]
    shape = [1, 1, 1]
    shape[axis] = n//2+1
    symbol = 1j*np.arange(n//2+1).reshape(shape)
    return irfft(symbol*rfft(u, axis=axis), n=n, axis=axis)


def translate(u, offset):
    n = u.shape[0]
    x = np.rint(np.fft.fftfreq(n)*n)
    y = np.arange(n//2+1)
    phase = np.exp(1j*(x[:, None]*offset[0]+y[None, :]*offset[1]))
    return irfft2(phase[:, :, None]*rfft2(u, axes=AXES), s=(n, n), axes=AXES)


def lift(u, p):
    n = u.shape[0]
    r = n//2
    coeff = rfft2(u, axes=AXES, norm="forward")
    padded = np.zeros((p, p//2+1, u.shape[2]), dtype=complex)
    padded[:r+1, :r+1] = coeff[:r+1]
    padded[-r:, :r+1] = coeff[-r:]
    return irfft2(padded, s=(p, p), axes=AXES, norm="forward", overwrite_x=True)


def project(a, y):
    return irfft2(a.spectrum(y), s=(a.h.n,)*2, axes=AXES, norm="forward")


def sample(a, u, directions=()):
    g = np.empty_like(u)
    weighted = [np.empty_like(u) for _ in directions]
    for k in chunks(a):
        y = np.tanh(lift(u[:, :, k], a.p))
        den = 1.-a.h.bias*y
        g[:, :, k] = project(a, y/den)
        if directions:
            slope = (1-y*y)/(den*den)
            for v, out in zip(directions, weighted):
                out[:, :, k] = project(a, slope*lift(v[:, :, k], a.p))
            del slope
        del y, den
    return g, weighted


def generator(a, u):
    du = [derivative(u, i) for i in AXES]
    g, weighted = sample(a, u, du)
    f = a.mu*a.h.apply(g)-u
    jdu = [a.mu*a.h.apply(w)-v for w, v in zip(weighted, du)]
    df = [derivative(f, i) for i in AXES]
    alias = [a.mu*a.h.apply(weighted[i]-derivative(g, i)) for i in AXES]
    return f, du, jdu, df, alias, weighted


def fold(coeff, p, n):
    """Alias sum from an independently sampled response on a multiple of p."""
    q = coeff.shape[0]
    if q % p or p < n or n % 2 == 0:
        raise ValueError("Need a nested response grid and odd retained bandwidth")
    copies = q//p
    frequency = np.rint(np.fft.fftfreq(q)*q)
    if q % 2 == 0:
        frequency[q//2] = 0.  # cosine interpolation of the self-conjugate bin
    x = np.rint(np.fft.fftfreq(n)*n).astype(int)
    y = np.arange(n//2+1)
    offsets = p*np.arange(copies)[:, None]
    ix, iy = (x+offsets) % q, (y+offsets) % q
    z = coeff[np.ix_(ix.ravel(), iy.ravel())].reshape(copies, n, copies, y.size, -1)
    dx = (frequency[ix]-x)[:, :, None, None, None]
    dy = (frequency[iy]-y)[None, None, :, :, None]
    return [irfft2(1j*np.sum(z*d, axis=(0, 2)), s=(n, n), axes=AXES, norm="forward")
            for d in (dx, dy)]


def alias_estimates(dense, u, grids):
    sums = {p: [np.empty_like(u) for _ in AXES] for p in grids}
    for k in chunks(dense):
        y = np.tanh(lift(u[:, :, k], dense.p))
        y /= 1.-dense.h.bias*y
        z = fft2(y, axes=AXES, norm="forward")
        for p in grids:
            for out, value in zip(sums[p], fold(z, p, dense.h.n)):
                out[:, :, k] = value
        del y, z
    for pair in sums.values():
        for i in AXES:
            pair[i] = dense.mu*dense.h.apply(pair[i])
    return sums


def shift_test(a, u, f, offset):
    v = translate(u, offset)
    shifted = a.mu*a.h.apply(sample(a, v)[0])-v
    commutator = shifted-translate(f, offset)
    return dict(radians=list(offset), shifted_residual=float(abs(shifted).max()),
                commutator_max=float(abs(commutator).max()),
                commutator_rms=float(np.sqrt(np.mean(commutator**2))))


def inner(left, right):
    return np.array([[np.vdot(v, w) for w in right] for v in left])


def projection(a, u, du, weighted, jdu, df, alias):
    # G = <L du, D L du>. The Cholesky basis matches the two-column
    # QR of sqrt(D) L du up to column signs and a common normalization.
    gram = inner(du, weighted)
    change = np.linalg.inv(np.linalg.cholesky(gram).T)

    def matrix(v):
        return change.T@inner(weighted, v)@change

    j = matrix(jdu)
    rates = np.linalg.eigvalsh((j+j.T)/2)
    norms = np.zeros((2, 2))
    for k in chunks(a):
        y = np.tanh(lift(u[:, :, k], a.p))
        root = np.sqrt(1-y*y)/(1-a.h.bias*y)
        actions = [root*lift(v[:, :, k], a.p) for v in jdu]
        norms += inner(actions, actions)
        del actions, root, y
    residuals = np.sqrt(np.diag(change.T@norms@change))*a.h.n/a.p
    return dict(rates=rates.tolist(), residuals=residuals.tolist(), projected_j=j.tolist(),
                projected_df=matrix(df).tolist(), projected_alias=matrix(alias).tolist())


def measure(a, u, estimate=None):
    f, du, jdu, df, alias, weighted = generator(a, u)
    axes = []
    for i in AXES:
        denom = np.linalg.norm(du[i])

        def relative(v):
            return float(np.linalg.norm(v)/denom)

        row = dict(jdu=relative(jdu[i]), df=relative(df[i]), alias=relative(alias[i]),
                   closure=relative(jdu[i]-df[i]-alias[i]))
        if estimate is not None:
            row.update(folded_alias=relative(estimate[i]),
                       fold_error=relative(estimate[i]-alias[i]))
        axes.append(row)
    tr = projection(a, u, du, weighted, jdu, df, alias)
    del du, jdu, df, alias, weighted
    step = 2*np.pi/a.p
    offsets = dict(grid=(step, -step), quarter_x=(step/4, 0.), half_x=(step/2, 0.),
                   quarter_y=(0., step/4), half_y=(0., step/2),
                   mixed=(np.pi/np.sqrt(2.), np.pi/np.sqrt(3.)))
    shifts = {k: shift_test(a, u, f, angle) for k, angle in offsets.items()}
    return dict(p=a.p, residual=float(abs(f).max()), axes=axes, shifts=shifts, **tr)


def reference():
    report = json.loads((b.ROOT/"reports/bressloff-oversample-stability.json").read_bytes())
    if (report["format"], report["n"], report["m"], report["excess"], report["kernel"],
            report["bias"]) != ("bressloff-oversample-stability-v1", N, M, .1, "finite", .01):
        raise ValueError("Unexpected stability reference")
    return {r["p"]: r for r in report["rows"] if r["name"] == "restart"}


def load_state(path, p):
    name = f"restart-{p}.npy"
    if path.is_dir():
        return np.load(path/name, allow_pickle=False)
    with ZipFile(path) as source:
        return np.load(io.BytesIO(source.read(name)), allow_pickle=False)


def validate(h, u, row, ref):
    if (u.shape != h.mode.shape or u.dtype != np.float64 or not np.isfinite(u).all()
            or b.relative(b.even(u), u) > 1.e-12 or not row["residual"] < 5.e-12):
        raise ValueError("Invalid corrected restart field")
    x, y, z = h.waves.real@u.ravel()/u.size
    obs = dict(x=float(x), native_y=float((y+z)/2), y=float(abs(y+z)/2),
               ratio=float(2*x/abs(y+z)), mode_rms=b.mode_rms(u))
    spec.check_reference(obs, ref["field"])
    return obs


def compare(row, ref):
    def gap(left, right):
        return float(np.max(np.abs(np.subtract(left, right))))

    tr = ref["translations"]
    modes = sorted(ref["full"][:2], key=lambda r: r["rate"])
    rates = [r["rate"] for r in modes]
    return dict(rates=tr["rates"], residuals=tr["residuals"],
                projection_error=gap(tr["rates"], row["rates"]),
                residual_error=gap(tr["residuals"], row["residuals"]),
                full_rates=rates, signs=[r["sign"] for r in modes],
                translation_shares=[r["translation_share"] for r in modes],
                projection_to_full_gap=gap(row["rates"], rates))


def report(path, h, records):
    refs = reference()
    matched = []
    for p in SAMPLES:
        row = records[p, p]
        obs = validate(h, load_state(path, p), row, refs[p])
        errors = compare(row, refs[p])
        if max(errors["projection_error"], errors["residual_error"]) > 1.e-13:
            raise ArithmeticError("Inconsistent archived translation diagnostics")
        matched.append(dict(row, field=obs, archive=errors))
    fixed = [records[SAMPLES[-1], p] for p in (*SAMPLES, DENSE)]
    return dict(format="bressloff-translations-v1", model_family="bressloff_orientation_hypercolumn",
                source_key="bressloff-2001", source_url="https://doi.org/10.1098/rstb.2000.0769",
                implementation_status="translation generators and finite response alias sums",
                public_claim_level="conditional numerical diagnostic", calibration_claim_allowed=False,
                rights_status="generated summary metrics only", n=N, m=M, kind="even",
                bias=.01, kernel="finite", cell_degrees=120, excess=.10,
                reference="bressloff-oversample-stability-v1", name="restart",
                fixed_source_p=SAMPLES[-1], alias_sum_samples=DENSE, rate_order="ascending",
                axis_norm="Euclidean norm divided by norm of native spatial derivative",
                projection_metric="response slope on the sampled grid",
                matched=matched, fixed=fixed)


def study(path):
    h = b.Hexagon("even", N, M)
    dense = pad.Padded(h, DENSE)
    records = {}
    for source in SAMPLES:
        u = load_state(path, source)
        grids = SAMPLES if source == SAMPLES[-1] else (source,)
        estimates = alias_estimates(dense, u, grids)
        if source == SAMPLES[-1]:
            grids = (*grids, DENSE)
        for p in grids:
            print("source", source, "samples", p, flush=True)
            records[source, p] = measure(pad.Padded(h, p), u, estimates.pop(p, None))
    return report(path, h, records)


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(data, indent=2, allow_nan=False)+"\n").encode())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--states", required=True, type=Path, help="Corrected restart directory or ZIP")
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    write(args.out, study(args.states))
