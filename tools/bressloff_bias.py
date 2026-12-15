"""Response-offset sensitivity for three contoured branches on one 120° cell."""
import argparse
from functools import lru_cache
import json
from pathlib import Path

from bressloff_hexagon import Hexagon
from bressloff_exchange import Roll, coefficients, response
from bressloff_rectangle import even
from bressloff_emergence import build, setup
import numpy as np
from scipy.fft import irfft2, rfft2
from scipy.sparse.linalg import LinearOperator, gmres


OFFSETS = (0., .001, .01, .04, .1)
BRACKETS = {
    .25: ((.00007, .00008), (.00215, .00225)),
    .50: ((.0011, .0012), (.025, .030)),
}


def sheet(n, m, kernel, bias):
    """Include the centered tanh limit as a separate zero-triad control."""
    if not 0. <= bias <= .1:
        raise ValueError("Offset outside the tested range")
    h = Hexagon("even", n, m, kernel, bias or .01)
    if bias == 0.:
        # Hexagon initializes for positive eta. Its kernel is independent of
        # bias. Replace every response-dependent quantity by its exact limit.
        c = coefficients("even", m, kernel, q=h.c["critical_q"])
        h.bias = h.eta = 0.
        h.a, h.d = c["self_constant"], c["gap_constant"]
        h.total = 3*h.a+2*h.d
    return h


@lru_cache(maxsize=4)
def inverse_blocks(n, m, kernel):
    """Linear complement inverse, setting the critical eigenvalue to one."""
    c = setup("even", 120, n=n, m=m, kernel=kernel)
    local, diag = build(c)
    lam, vec = np.linalg.eigh(c["critical_mu"]*(local+np.eye(m)*diag[..., None]))
    critical = abs(lam-1.) < 1e-10
    if critical.sum() != 4 or lam[~critical].max() >= 1.:
        raise ArithmeticError("Unexpected critical shell")
    lam[critical] = 0.
    return (vec/(1.-lam[..., None, :]))@vec.swapaxes(-1, -2)


def solve(h, ratio):
    """Newton for shape w, log scale s and excess e with X(w)=ratio, (Y+Z)(w)=2."""
    if h.c["kind"] != "even" or ratio <= 0. or ratio == 1. or not np.isfinite(ratio):
        raise ValueError("Expected an unequal positive contoured triad")
    w = (2*np.array([ratio, 1., 1.])@h.waves.real).reshape(h.mode.shape)
    border = h.waves.real[[0, 1]].copy()
    border[1] = .5*(border[1]+h.waves.real[2])
    target = np.array([ratio, 1.])
    mu = h.c["critical_mu"]
    inv = inverse_blocks(h.n, h.m, h.c["kernel"])

    def precondition(x):
        coeff = rfft2(x, axes=(0, 1))
        sol = np.einsum("xyij,xyj->xyi", inv, coeff)
        return irfft2(sol, s=(h.n, h.n), axes=(0, 1))

    def apply_inverse(v):
        return np.r_[precondition(v[:-2].reshape(w.shape)).ravel(), v[-2:]]

    pre = LinearOperator((w.size+2,)*2, matvec=apply_inverse, dtype=float)
    # Predictor only. Both amplitudes are constrained throughout the iteration
    # so the zero field cannot satisfy the normalized shape equations.
    scale = np.cbrt(.0066**3+(.011+.0017/ratio)**3*h.bias/.011)
    s = np.log(scale)
    excess = (h.a*(ratio**2+2)+h.d)*scale**2
    initial = response(scale*w, h.bias)[0]/scale-w
    w += precondition(initial)-initial
    for iteration in range(18):
        y = np.exp(s)
        z = w*y
        f, slope = response(z, h.bias)
        gain = mu*(1+excess)
        ce = mu*h.apply(f/y).ravel()
        cs = gain*h.apply(slope*w-f/y).ravel()
        rhs = np.r_[(1+excess)*ce-w.ravel(), target-border@w.ravel()/w.size]
        if abs(rhs).max() < 5e-13:
            if y < 1e-4 or excess <= 0.:
                raise ArithmeticError("Lost positive branch")
            return z, float(excess), iteration
        se = .02/np.linalg.norm(ce)
        ss = .02/np.linalg.norm(cs)

        def action(v):
            u = even(v[:-2].reshape(w.shape))
            c = v[:-2]-gain*h.apply(slope*u).ravel()-ce*(se*v[-2])-cs*(ss*v[-1])
            return np.r_[c, border@u.ravel()/u.size]

        jac = LinearOperator((w.size+2,)*2, matvec=action, dtype=float)
        delta, status = gmres(jac, rhs, M=pre, rtol=1e-9, atol=1e-13, restart=60, maxiter=10)
        if status:
            raise ArithmeticError("Unresolved stationary Newton step")
        # Bound the fractional scale change when far from the solution.
        step = 1./max(1., abs(ss*delta[-1])/.35)
        w = even(w+step*delta[:-2].reshape(w.shape))
        excess += step*se*delta[-2]
        s += step*ss*delta[-1]
    raise ArithmeticError("Unresolved normalized shape")


def compare(h, roll, ratio):
    """All three spectra at the excess selected by the prescribed shape."""
    if any(h.c[k] != roll.c[k] for k in ("kind", "kernel", "n", "m", "critical_q")):
        raise ValueError("Mismatched roll control")
    z, e, steps = solve(h, ratio)
    f, slope = response(z, h.bias)
    gain = h.c["critical_mu"]*(1+e)
    residual = float(abs(gain*h.apply(f)-z).max())
    amps = h.waves.real@z.ravel()/z.size
    if residual > 1e-12 or min(amps) <= 0. or abs(amps[1]-amps[2]) > 1e-8:
        raise ArithmeticError("Unresolved unequal triad")
    shape = h.spectrum(gain, z, slope)
    hexagon = h.evaluate(e)
    single = roll.evaluate(h.bias, e)
    return dict(kernel=h.c["kernel"], n=h.n, m=h.m, bias=h.bias, ratio=ratio,
                excess=e, amplitudes=amps.tolist(), steps=steps, residual=residual,
                leading_rate=shape["leading_rate"], shape_rates=shape["rates"],
                hexagon_rate=hexagon["leading_rate"], roll_rate=single["transverse_rate"],
                roll_paired_rate=single["paired_rate"],
                max_translation_rate=max(map(abs, shape["translation_rates"]
                                             +hexagon["translation_rates"]+[single["translation_rate"]])),
                max_eigen_residual=max(shape["eigen_residual"], hexagon["eigen_residual"]),
                max_control_residual=max(hexagon["residual"], single["residual"]))


def report():
    rows = []
    crossings = []
    for kernel in ("finite", "wrapped"):
        for n, m in ((15, 24), (17, 48)):
            roll = Roll("even", n, m, kernel)
            for ratio, (shape, equal) in BRACKETS.items():
                by_bias = {}
                for b in sorted((*OFFSETS, *shape, *equal)):
                    h = sheet(n, m, kernel, b)
                    row = compare(h, roll, ratio)
                    rows.append(row)
                    by_bias[b] = row
                    print(kernel, n, ratio, b, row["leading_rate"], flush=True)
                for rate, pair in (("leading_rate", shape), ("hexagon_rate", equal)):
                    rates = [by_bias[b][rate] for b in pair]
                    if rates[0]*rates[1] >= 0.:
                        raise ArithmeticError("Lost sign bracket")
                    crossings.append(dict(kernel=kernel, n=n, m=m, ratio=ratio,
                                          rate=rate, bracket=list(pair), rates=rates))
    return dict(format="bressloff-bias-v1", model_family="bressloff_orientation_hypercolumn",
                source_key="bressloff-2001", implementation_status="shifted logistic offset sensitivity",
                public_claim_level="conditional fixed-cell stability diagnostic",
                rights_status="generated summary metrics only", calibration_claim_allowed=False,
                source_url="https://doi.org/10.1098/rstb.2000.0769",
                bias="tanh(gamma*zeta/2)", excess="mu/mu_c - 1", time="decay time units",
                normalization="unit RMS angular modes, z = gamma*a/2",
                domain="one 120-degree periodic cell, contoured",
                ratio="first amplitude divided by mean of second and third",
                common_biases=list(OFFSETS), rows=rows, crossings=crossings)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    path = cli.parse_args().out
    data = report()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(data, indent=2, allow_nan=False)+"\n").encode())
