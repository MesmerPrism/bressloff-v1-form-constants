"""Full-field local stability of the 10% solutions on a single periodic cell."""
import argparse
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import bressloff_arc_refinement as refinement
import bressloff_beyond as b
from bressloff_emergence import step
import numpy as np
from scipy.fft import fft, ifft
from scipy.sparse.linalg import LinearOperator, eigsh


EXCESS = .10
DT, STEPS, SIZE = .125, 32, 1.e-5
SEED = 42
NAMES = ("lower", "restart", "returned")
MIRRORS = ((85, "mirror"), (99, "mirror"))
ROUTE = {81: "arc", 85: "arc", 93: "four", 97: "four", 99: "shifted"}


def linearize(h, u, mu):
    slope = b.response(u, h.bias)[1]
    if not (slope > 0).all():
        raise ValueError("A positive response slope is required")
    scale = np.sqrt(slope)

    def apply(v):
        x = scale*v.reshape(u.shape)
        return (mu*scale*h.apply(x)).ravel()-v.ravel()

    return LinearOperator((u.size, u.size), matvec=apply, dtype=float), scale


def translations(u, scale):
    vectors = []
    for axis in (0, 1):
        n = u.shape[axis]
        shape = [1, 1, 1]
        shape[axis] = n
        k = (np.fft.fftfreq(n)*n).reshape(shape)
        gradient = ifft(fft(u, axis=axis)*(1j*k), axis=axis).real
        vectors.append((scale*gradient).ravel())
    q, r = np.linalg.qr(np.stack(vectors, axis=1))
    if np.linalg.matrix_rank(r) != 2:
        raise ValueError("Missing translation direction")
    return q


def leading(h, u, mu, even_only=False):
    jac, scale = linearize(h, u, mu)
    operator = jac
    if even_only:
        # Restrict to joint spatial inversion evenness. Shift the unused
        # orthogonal complement to -2 and check against the full Jacobian.
        def restrict(x):
            y = b.even(x.reshape(u.shape)).ravel()
            return b.even((jac@y).reshape(u.shape)).ravel()-2*(x-y)

        operator = LinearOperator(jac.shape, matvec=restrict, dtype=float)
    rates, vectors = eigsh(operator, which="LA", k=1, ncv=24, tol=1.e-9,
                           v0=np.random.default_rng(SEED).standard_normal(u.size))
    v, rate = vectors[:, 0], rates[0]
    err = np.linalg.norm(jac@v-rate*v)
    if not err < 1.e-9:
        raise ArithmeticError("Unresolved eigenpair")
    q = translations(u, scale)
    shift = q.T@v
    witness = v-q@shift
    if np.linalg.norm(witness) < 1.e-6:
        raise ArithmeticError("Leading vector is too close to translation")
    witness /= np.linalg.norm(witness)
    out = dict(leading_rate=float(rate), eigen_residual=float(err),
               translation_share=float(shift@shift),
               translation_residuals=[float(np.linalg.norm(jac@t)) for t in q.T],
               projected_rayleigh=float(witness@(jac@witness)),
               inversion_even_share=float(np.linalg.norm(b.even(v.reshape(u.shape)))**2))
    return out, v.reshape(u.shape)/scale


def growth(h, u, mu, direction, rate):
    perturbation = direction*(SIZE/abs(direction).max())
    pair = np.stack((u+perturbation, u-perturbation))
    before = np.linalg.norm(pair[0]-pair[1])
    for _ in range(STEPS):
        pair = step(pair, (h.local, h.diag), mu, DT, h.bias)
    factor = np.linalg.norm(pair[0]-pair[1])/before
    observed = np.log(factor)/(STEPS*DT)
    expected = np.log1p(rate*DT+.5*(rate*DT)**2)/DT
    return dict(factor=float(factor), observed_rate=float(observed),
                midpoint_rate=float(expected), rate_error=float(abs(observed-expected)))


def check_reference(actual, expected):
    for k in ("excess", "x", "y", "ratio", "mode_rms"):
        if not np.isclose(actual[k], expected[k], atol=1.e-10, rtol=1.e-8):
            raise ValueError(f"Different source solution in {k}")


def analyze(h, u, even_only):
    mu = h.c["critical_mu"]*(1+EXCESS)
    spectral, direction = leading(h, u, mu, even_only)
    trial = growth(h, u, mu, direction, spectral["leading_rate"])
    if not trial["rate_error"] < 1.e-8:
        raise ArithmeticError("Perturbation growth disagrees with midpoint prediction")
    return dict(**spectral, growth=trial)


def evaluate(h, u, name, reference):
    if u.shape != h.mode.shape or u.dtype != np.float64 or not np.isfinite(u).all():
        raise ValueError("Expected finite float64 field on specified grid")
    if b.relative(b.even(u), u) > 1.e-12:
        raise ValueError("Expected the archived inversion center")
    observe = refinement.shifted_observation if "native_y" in reference else b.observe
    row = observe(h, u, EXCESS)
    check_reference(row, reference)
    full, even = analyze(h, u, False), analyze(h, u, True)
    if even["leading_rate"] > full["leading_rate"]+1.e-9 or even["translation_share"] > 1.e-12:
        raise ArithmeticError("Inconsistent inversion-even restriction")
    return dict(n=h.n, name=name, ratio=row["ratio"], mode_rms=row["mode_rms"],
                residual=row["residual"], **full, even=even)


def references():
    arc = json.loads((b.ROOT/"reports/bressloff-arc.json").read_bytes())
    grid = json.loads((b.ROOT/"reports/bressloff-arc-grid.json").read_bytes())
    fine = json.loads((b.ROOT/"reports/bressloff-arc-refinement.json").read_bytes())
    mirror = json.loads((b.ROOT/"reports/bressloff-arc-mirror.json").read_bytes())
    for data in (arc, grid, fine, mirror):
        if (data["m"], data["bias"], data["kind"], data["kernel"]) != (48, .01, "even", "finite"):
            raise ValueError("Unexpected source model")
    expected = {(n, name): arc[label]["equal_gain"][name]
                for n, label in ((81, "main"), (85, "fine")) for name in NAMES}
    last, = [g for g in grid["grids"] if g["n"] == 99]
    for route, n in (("four", 93), ("four", 97), ("shifted", 99)):
        target, = [g for g in fine[route] if g["n"] == n]
        for name in NAMES:
            trial = target[name]
            if not (trial and trial["solved"]):
                raise ValueError(f"Missing reference solution for {route} {name} on {n}")
            expected[n, name] = trial["field"]
    expected[99, "direct"] = last["lower"]["field"]
    for n, name in MIRRORS:
        target, = [g for g in mirror["rows"] if g["n"] == n]
        expected[n, name] = target["field"]
    return expected


def filename(n, name):
    if name == "mirror":
        return f"mirror-returned-{n}.npy"
    prefix = "" if n in (81, 85) or name == "direct" else ("shifted-" if n == 99 else "four-")
    return f"{prefix}{name}-{n}.npy"


def load_fields(path, keys):
    if path is None:
        with TemporaryDirectory() as folder:
            refinement.study(None, Path(folder))
            return load_fields(Path(folder), keys)
    if path.is_dir():
        return {key: np.load(path/filename(*key), allow_pickle=False) for key in keys}
    with ZipFile(path) as source:
        return {key: np.load(io.BytesIO(source.read(filename(*key))), allow_pickle=False)
                for key in keys}


def sources(path, mirrors=None):
    expected = references()
    fields = load_fields(path, [key for key in expected if key not in MIRRORS])
    if mirrors is None:
        from bressloff_arc_mirror import mirror_state
        for n, name in MIRRORS:
            fields[n, name] = mirror_state(fields[n, "returned"])
    else:
        fields.update(load_fields(mirrors, MIRRORS))
    for (n, name), row in expected.items():
        yield n, name, fields[n, name], row


def study(inputs):
    rows = []
    h = None
    for n, name, u, reference in inputs:
        if h is None or h.n != n:
            h = b.Hexagon("even", n, 48)
        row = evaluate(h, u, name, reference)
        print(n, name, row["leading_rate"], row["even"]["leading_rate"], flush=True)
        rows.append(row)
    return report(rows)


def report(rows):
    results = []
    for row in rows:
        n, name = row["n"], row["name"]
        route = name if name in ("direct", "mirror") else ROUTE[n]
        results.append(dict(row, route=route))
    return dict(format="bressloff-arc-stability-v1",
                model_family="bressloff_orientation_hypercolumn",
                source_key="bressloff-2001", source_url="https://doi.org/10.1098/rstb.2000.0769",
                implementation_status="unrestricted linearization of small-wave solutions",
                public_claim_level="conditional numerical diagnostic", calibration_claim_allowed=False,
                rights_status="generated summary metrics only", m=48, kind="even", bias=.01,
                kernel="finite", cell_degrees=120, arm="small", excess=EXCESS,
                references=["bressloff-arc-v1", "bressloff-arc-grid-v1",
                            "bressloff-arc-refinement-v1", "bressloff-arc-mirror-v1"],
                seed=SEED, dt=DT, steps=STEPS, max_perturbation=SIZE, rows=results)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--states", type=Path, help="Optional refinement ZIP or directory of fields")
    cli.add_argument("--mirrors", type=Path, help="Optional ZIP or directory of corrected reflections")
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    data = study(sources(args.states, args.mirrors))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes((json.dumps(data, indent=2, allow_nan=False)+"\n").encode())
