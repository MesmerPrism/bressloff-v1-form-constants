"""Unequal stationary triads of the shifted logistic model on a 120-degree cell."""
import argparse
import json
from pathlib import Path

from bressloff_hexagon import Hexagon
from bressloff_exchange import Roll, response
from bressloff_emergence import step
import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres


CASES = (
    ("even", 17, 24, (.1, .15, .2, .25, .3, .4, .45, .5, .55, .6, .65, .67, .68, .69,
                      .7, .75, .8, .9, .95, .99, 1.01, 1.05, 1.1, 1.15, 1.2, 1.25, 1.3,
                      1.4, 1.5, 1.75)),
    ("even", 19, 48, (.25, .4, .5, .65, .7, .9, 1.1, 1.25)),
    ("bulk", 17, 24, (.9, .95, 1.05, 1.1, 1.25, 1.5, 2., 4., 8., 16.)),
)


def even(z):
    return .5*(z+np.roll(z[::-1, ::-1], (1, 1), axis=(0, 1)))


def probe(h, z, direction, gain, predicted):
    dz = direction*(1.e-5/abs(direction).max())
    pair = np.stack([z+dz, z-dz])
    for _ in range(64):
        pair = step(pair, (h.local, h.diag), gain, 1., h.bias)
    observed = float(np.log(np.linalg.norm(pair[0]-pair[1])/(2*np.linalg.norm(dz)))/64)
    if not abs(observed-predicted) < 1.e-8:
        raise ArithmeticError("Nonlinear perturbation differs from linearized rate")
    return dict(observed=observed, predicted=predicted, absolute_error=abs(observed-predicted),
                steps=64, dt=1., amplitude=1.e-5)


def compare(h, excess):
    roll = Roll("even", h.n, h.m).evaluate(h.bias, excess)
    hexagon = h.evaluate(excess)
    return dict(hexagon_rate=hexagon["leading_rate"], roll_rate=roll["transverse_rate"])


def solve(h, ratio):
    """Solve for the field and excess together with X = ratio * (Y+Z)/2."""
    if not (np.isfinite(ratio) and ratio > 0. and ratio != 1.):
        raise ValueError("Expected positive unequal amplitudes")
    if h.c["kind"] == "bulk":
        x = h.eta/h.d
        y = x/ratio
        excess = h.a*x*x+(2*h.a+h.d)*y*y
    else:
        # Predictor fitted to exploratory solves. Each point must satisfy
        # the original equation and the ratio constraint independently.
        y = .01275*(1+.12*(1/ratio-1) if ratio < 1 else 1+.35*(ratio-1)**2)
        x = ratio*y
        excess = h.a*x*x+(2*h.a+h.d)*y*y
    z = (2*np.array([x, y, y])@h.waves.real).reshape(h.mode.shape)
    border = np.array([1., -.5*ratio, -.5*ratio])@h.waves.real
    border *= .01/np.linalg.norm(border)
    history = []
    mu = h.c["critical_mu"]
    for _ in range(18):
        gain = mu*(1+excess)
        f, slope = response(z, h.bias)
        col = mu*h.apply(f).ravel()
        rhs = np.r_[(1+excess)*col-z.ravel(), -border@z.ravel()]
        history.append(float(abs(rhs).max()))
        if history[-1] < 5.e-14:
            break
        scale = .01/np.linalg.norm(col)

        def action(v):
            u = even(v[:-1].reshape(z.shape))
            a = v[:-1]-gain*h.apply(slope*u).ravel()-col*(scale*v[-1])
            return np.r_[a, border@u.ravel()]

        op = LinearOperator((z.size+1,)*2, matvec=action, dtype=float)
        d, code = gmres(op, rhs, rtol=1.e-9, atol=1.e-14, restart=120, maxiter=10)
        if code:
            raise ArithmeticError(f"Unresolved Newton step {code} at {history}")
        z = even(z+d[:-1].reshape(z.shape))
        excess += scale*d[-1]
    else:
        raise ArithmeticError(f"No convergence {history}")
    amps = h.waves.real@z.ravel()/z.size
    if min(amps) < .00001 or abs(amps[1]-amps[2]) > 1e-8:
        raise ArithmeticError(f"Lost branch at {amps}")
    if ratio == .5:
        rates, direction = h.spectrum(gain, z, slope, with_direction=True)
        rates["probe"] = probe(h, z, direction, gain, rates["leading_rate"])
    else:
        rates = h.spectrum(gain, z, slope)
    if h.c["kind"] == "even" and ratio in (.25, .5, .9, 1.1):
        rates.update(compare(h, float(excess)))
    return dict(kind=h.c["kind"], n=h.n, m=h.m, ratio=ratio, excess=float(excess),
                amplitudes=amps.tolist(), residual=history[-1], steps=len(history)-1, **rates)


def report(rows):
    return dict(format="bressloff-rectangle-v1", model_family="bressloff_orientation_hypercolumn",
                source_key="bressloff-2001", implementation_status="unequal positive logistic triads",
                public_claim_level="conditional fixed-cell stability diagnostic",
                rights_status="generated summary metrics only", calibration_claim_allowed=False,
                source_url="https://doi.org/10.1098/rstb.2000.0769",
                kernel="finite", bias=.01, excess="mu/mu_c - 1", time="decay time units",
                normalization="unit RMS angular modes, z = gamma*a/2",
                domain="one 120-degree periodic cell, bulk is scalar p=0 truncation",
                ratio="first amplitude divided by mean of second and third",
                exploratory_failures=[
                    dict(kind="even", n=17, ratios=[2., 2.5, 3.], reason="Newton iteration limit"),
                    dict(kind="bulk", n=17, ratios=[.8, .85], reason="Newton iteration limit")],
                rows=rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    path = cli.parse_args().out
    results = []
    for kind, n, m, ratios in CASES:
        sheet = Hexagon(kind, n, m)
        for r in ratios:
            row = solve(sheet, r)
            print(kind, n, r, row["excess"], row["leading_rate"], flush=True)
            results.append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(report(results), indent=2, allow_nan=False)+"\n").encode())
