"""Positive-triad hexagon stability for Figure 38 on one periodic cell."""
import argparse
import json
import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from scipy.fft import fft, ifft, irfft2, rfft2
from scipy.optimize import brentq
from scipy.sparse.linalg import LinearOperator, eigsh, gmres

from bressloff_emergence import build, setup, star
from bressloff_exchange import coefficients, response


class Hexagon:
    def __init__(self, kind, n, m, kernel="finite", bias=.01):
        if n % 2 == 0:
            raise ValueError("Use odd spatial grids")
        self.c = setup(kind, 120, n=n, m=m, kernel=kernel)
        m = self.c["m"]
        self.n, self.m, self.bias = n, m, bias
        self.local, self.diag = build(self.c)
        c = coefficients(kind, m, kernel, q=self.c["critical_q"])
        self.a = c["self_constant"]+bias**2*c["self_bias_squared"]
        self.d = c["gap_constant"]+bias**2*c["gap_bias_squared"]
        self.eta = bias*c["eta_per_bias"]
        self.total = 3*self.a+2*self.d
        if self.eta <= 0. or self.total <= 0.:
            raise ValueError("Need a saturating positive-triad branch")
        x, y = 2*np.pi*np.indices((n, n))/n
        waves = [np.exp(1j*(i*x+j*y))[:, :, None]*v*np.sqrt(m)
                 for i, j, v, _ in star(self.c)]
        self.waves = np.array(waves).reshape(3, -1)
        self.mode = 2*sum(waves).real

    def cubic(self, e):
        r = (self.eta+np.sqrt(self.eta**2+4*self.total*e))/(2*self.total)
        rates = dict(common=self.eta*r-2*self.total*r*r, phase=-3*self.eta*r,
                     difference=2*r*(self.d*r-self.eta))
        return dict(cubic_amplitude=float(r), cubic_rate=float(max(rates.values())), **rates)

    def apply(self, z):
        return z @ self.local + irfft2(rfft2(z, axes=(0, 1))*self.diag,
                                       s=(self.n, self.n), axes=(0, 1))

    def solve(self, gain, radius):
        def even(v):
            return .5*(v+np.roll(v[::-1, ::-1], (1, 1), axis=(0, 1)))

        z = radius*self.mode
        for _ in range(12):
            f, slope = response(z, self.bias)
            error = gain*self.apply(f)-z
            residual = float(abs(error).max())
            if residual < 5e-14:
                return z, slope, residual

            def op(x):
                return x-gain*self.apply(slope*even(x.reshape(z.shape))).ravel()

            jac = LinearOperator((z.size, z.size), matvec=op, dtype=float)
            step, status = gmres(jac, error.ravel(), rtol=1e-9, atol=1e-14,
                                 restart=90, maxiter=10)
            if status:
                raise ArithmeticError("Unresolved stationary step")
            z = even(z+step.reshape(z.shape))
        raise ArithmeticError("Newton failed")

    def spectrum(self, gain, z, slope, with_direction=False):
        scale = np.sqrt(slope)

        def op(x):
            return (gain*scale*self.apply(scale*x.reshape(z.shape))).ravel()

        tr = []
        for axis in (0, 1):
            dims = [1, 1, 1]
            dims[axis] = self.n
            k = (np.fft.fftfreq(self.n)*self.n).reshape(dims)
            dz = ifft(fft(z, axis=axis)*(1j*k), axis=axis).real
            tr.append((dz*scale).ravel())
        translations = np.linalg.qr(np.stack(tr, axis=1))[0]
        jac = LinearOperator((z.size, z.size), matvec=lambda x: op(x)-x, dtype=float)
        rates, vectors = eigsh(jac, k=7, which="LA", ncv=40, tol=1e-10,
                               v0=np.random.default_rng(42).standard_normal(z.size))
        overlap = np.sum((translations.T@vectors)**2, axis=0)
        mask = overlap > .99
        if mask.sum() != 2 or rates[0] > -1e-5:
            raise ArithmeticError(f"Unresolved translations {overlap} at {rates}")
        index = np.flatnonzero(~mask)[-1]
        state = vectors[:, index]/scale.ravel()
        y = self.waves.conj()@state
        factor = 2./(z.size*(state@state))
        error = max(np.linalg.norm(op(v)-(1+value)*v) for v, value in zip(vectors.T, rates))
        if error > 1e-9:
            raise ArithmeticError("Unresolved eigenpair")
        row = dict(leading_rate=float(rates[index]), translation_rates=rates[mask].tolist(),
                    rates=rates[~mask][::-1].tolist(), eigen_residual=float(error),
                    translation_residual=float(max(np.linalg.norm(op(t)-t) for t in translations.T)),
                    difference_share=float(factor*np.sum((y.real-y.real.mean())**2)),
                    common_share=float(factor*3*y.real.mean()**2),
                    phase_share=float(factor*3*y.imag.mean()**2))
        return (row, state.reshape(z.shape)) if with_direction else row

    def evaluate(self, excess):
        pred = self.cubic(excess)
        gain = self.c["critical_mu"]*(1.+excess)
        z, slope, residual = self.solve(gain, pred["cubic_amplitude"])
        amps = self.waves.real@z.ravel()/z.size
        if amps.min() < .5*pred["cubic_amplitude"] or np.ptp(amps) > .001*amps.mean():
            raise ArithmeticError(f"Lost equal positive amplitudes {amps}")
        return dict(kind=self.c["kind"], kernel=self.c["kernel"], n=self.n, m=self.m,
                    bias=self.bias, excess=excess, q=self.c["critical_q"],
                    amplitude=float(amps.mean()), relative_spread=float(np.ptp(amps)/amps.mean()),
                    residual=residual, **pred, **self.spectrum(gain, z, slope))


def report():
    roll = Path(__file__).resolve().parents[1]/"reports/bressloff-exchange.json"
    roots = [r for r in json.loads(roll.read_bytes())["crossings"] if r["n"] == 33]
    rows, crossings = [], []
    for r in roots:
        scalar = r["kind"] == "bulk"
        lower, upper = (.002, .003) if scalar else (.0005, .001)
        for n, m in (((21, 24), (25, 24)) if scalar else ((17, 24), (19, 48))):
            h = Hexagon(r["kind"], n, m, r["kernel"], r["bias"])
            cache = {}

            def at(e):
                if e not in cache:
                    cache[e] = h.evaluate(e)
                return cache[e]

            for e in (.0001, r["excess"], .0005, .001, .002, .003) if scalar else (
                    .0001, r["excess"], .0005, .001):
                rows.append(dict(**at(e), at_roll_crossing=e == r["excess"]))
            root = brentq(lambda e: at(e)["leading_rate"], lower, upper, xtol=2e-8)
            center = at(root)
            if center["difference_share"] < .99 or abs(center["leading_rate"]) > 2e-9:
                raise ArithmeticError("Unresolved amplitude crossing")
            cubic = (h.total-h.d)*(h.eta/h.d)**2 if h.d > 0 else None
            crossings.append(dict(**center, bracket=[lower, upper], cubic_crossing=cubic))
            print(r["kind"], r["kernel"], n, root, flush=True)
    return dict(format="bressloff-hexagon-v1", model_family="bressloff_orientation_hypercolumn",
                source_key="bressloff-2001", implementation_status="positive-triad logistic hexagon spectrum",
                public_claim_level="conditional fixed-cell stability diagnostic",
                rights_status="generated summary metrics only", calibration_claim_allowed=False,
                source_url="https://doi.org/10.1098/rstb.2000.0769",
                bias="tanh(gamma*zeta/2)", excess="mu/mu_c - 1", time="decay time units",
                normalization="unit RMS angular modes, z = gamma*a/2",
                domain="one 120-degree periodic cell, bulk is scalar p=0 truncation",
                rows=rows, crossings=crossings)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    path = cli.parse_args().out
    data = report()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(data, indent=2, allow_nan=False)+"\n").encode())
