"""Figure 38 diagnostic using stationary rolls of the shifted logistic field."""
import argparse
import json
import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.sparse.linalg import LinearOperator, eigsh, gmres

from bressloff_emergence import lateral, local, setup, spread, star, wave


def response(x, bias):
    """Eq. 2.2 with z = gamma*a/2, bias = tanh(gamma*zeta/2), unit slope at zero."""
    y = np.tanh(x)
    den = 1.-bias*y
    return y/den, (1.-y*y)/den**2


def coefficients(kind, m, kernel="finite", ratio=.4, broad=3., q=None, inhibition=1.):
    """Cubic normal form in orthogonal projection coordinates, unit RMS modes."""
    if kind not in ("bulk", "even") or (kind == "even" and (m < 3 or m % 3)):
        raise ValueError("The angular grid must represent 120-degree rotations")
    m = 1 if kind == "bulk" else m
    base = local(m, kernel)
    offsets, weights = spread()
    angles = np.arange(m)[:, None]*np.pi/m+offsets
    if kind == "bulk":
        if (ratio, broad, inhibition) != (.4, 3., 1.):
            raise ValueError("Scalar control uses the Figure 18 convention")

    def symbol(x, y):
        if kind == "bulk":
            return base+lateral(kind, m, x, y)
        t = .5*(x*np.cos(angles)+y*np.sin(angles))**2
        h = (np.exp(-t)-inhibition*np.exp(-broad**2*t)) @ weights
        return base+np.diag(.5*ratio*h)

    if q is None:
        peak = minimize_scalar(lambda x: -np.linalg.eigvalsh(symbol(x, 0.))[-1],
                               bounds=(.05, 3.), method="bounded", options={"xatol": 1e-10})
        q = float(peak.x)
    vals, vecs = np.linalg.eigh(symbol(q, 0.))
    top = vals[-1]
    u = vecs[:, -1]*np.sqrt(m)
    if u @ np.cos(2*np.pi*np.arange(m)/m) < 0:
        u *= -1
    if not np.allclose(u, u[(-np.arange(m)) % m], atol=1e-8):
        raise ArithmeticError("Leading mode is not reflection-even")
    v, w = np.roll(u, 2*m//3), np.roll(u, m//3)
    gaps = []

    def feedback(i, j, f):
        mat = symbol(q*(i-.5*j), q*np.sqrt(.75)*j)/top
        lam, vec = np.linalg.eigh(mat)
        if (i, j) == (1, 1):
            # k1+k2 = -k3. The critical component contributes to the triad.
            if abs(lam[-1]-1.) > 1e-9:
                raise ArithmeticError("Critical shell mismatch")
            lam[-1] = 0.
        gaps.append(1.-lam.max())
        if gaps[-1] < 1e-7:
            raise ArithmeticError("Missing spectral separation")
        return vec @ (lam/(1.-lam)*(vec.T@f))

    a = np.mean(u**4)
    d = 2*np.mean((u*v)**2)-a
    self_term = 2*np.mean(u*u*(2*feedback(0, 0, u*u)+feedback(2, 0, u*u)))
    cross = 4*np.mean(u*u*feedback(0, 0, v*v)
                      +u*v*(feedback(1, 1, u*v)+feedback(1, -1, u*v)))
    return dict(kind=kind, kernel=kernel, m=m, ratio=ratio, broad=broad, inhibition=inhibition,
                q=q, self_constant=float(a), self_bias_squared=float(-3*a-self_term),
                gap_constant=float(d), gap_bias_squared=float(-3*d+self_term-cross),
                self_feedback=float(self_term), cross_feedback=float(cross),
                eta_per_bias=float(2*np.mean(u*v*w)), minimum_intermediate_gap=float(min(gaps)))


class Roll:
    """One periodic cell, roll along the first reciprocal vector."""
    def __init__(self, kind, n, m, kernel="finite"):
        if kind not in ("even", "bulk") or n % 2 == 0:
            raise ValueError("Use odd spatial grids and the even or scalar branch")
        self.c = setup(kind, 120, n=n, m=m, kernel=kernel)
        m = self.c["m"]
        self.n, self.m = n, m
        self.local = local(m, kernel)
        self.indices = np.rint(np.fft.fftfreq(n)*n)
        self.diag = np.array([[lateral(kind, m, *wave(self.c, i, j))
                               for i in self.indices] for j in range(n//2+1)])
        self.x = 2*np.pi*np.arange(n)/n
        u, v, w = [s[2]*np.sqrt(m) for s in star(self.c)]
        self.mode = 2*np.cos(self.x[:, None])*u
        self.a = float(np.mean(u**4))
        self.d = float(2*np.mean((u*v)**2)-self.a)
        self.triple = float(np.mean(u*v*w))
        self.coeff = coefficients(kind, m, kernel, q=self.c["critical_q"])
        self.ceiling = np.array([max(np.linalg.eigvalsh(self.local+np.diag(d))[-1]
                                     for d in block) for block in self.diag])

    def apply(self, x):
        diag = self.diag[0]
        return x @ self.local + np.fft.ifft(np.fft.fft(x, axis=0)*diag, axis=0).real

    def solve(self, gain, bias, amplitude):
        """Newton in the reflection-even subspace removes the arbitrary phase."""
        z = amplitude*self.mode
        for _ in range(16):
            f, df = response(z, bias)
            error = gain*self.apply(f)-z
            residual = float(np.max(abs(error)))
            if residual < 5e-14:
                if np.mean(z*self.mode) < amplitude:
                    raise ArithmeticError("Lost nonzero branch")
                return z, df, residual

            def op(x):
                u = x.reshape(z.shape)
                u = .5*(u+np.roll(u[::-1], 1, axis=0))
                return x-gain*self.apply(df*u).ravel()

            jac = LinearOperator((z.size, z.size), matvec=op, dtype=float)
            step, status = gmres(jac, error.ravel(), rtol=1e-10, atol=1e-15, restart=80)
            if status:
                raise ArithmeticError("Unresolved stationary step")
            z += step.reshape(z.shape)
            z = .5*(z+np.roll(z[::-1], 1, axis=0))
        raise ArithmeticError("Newton failed")

    def rates(self, gain, slope, j, z):
        """Leading eigenvalues of sqrt(slope) K sqrt(slope) on transverse index j."""
        # A roll is even in x, so its slope's Fourier convolution is real.
        index = np.arange(self.n)
        conv = np.fft.fft(np.sqrt(slope), axis=0).real/self.n
        mat = conv[(index[:, None]-index) % self.n]

        def scale(u):
            return np.einsum("ijk,jk->ik", mat, u)

        def op(x):
            u = scale(x.reshape(slope.shape))
            return scale(u @ self.local + u*self.diag[j]).ravel()

        def largest(remove=None):
            def projected(x):
                if remove is None:
                    return op(x)
                y = op(x-remove*(remove@x))
                return y-remove*(remove@y)

            matrix = LinearOperator((slope.size, slope.size), matvec=projected, dtype=float)
            seed = 42 if remove is None else 73
            values, vecs = eigsh(matrix, k=1, which="LA", tol=1e-12,
                                 v0=np.random.default_rng(seed).standard_normal(slope.size))
            value, v = values[0], vecs[:, 0]
            if np.linalg.norm(op(v)-value*v) > 1e-10:
                raise ArithmeticError("Unresolved eigenpair")
            return float(gain*value-1.), v

        if j == 0:
            tr = scale(self.indices[:, None]*np.fft.fft(z, axis=0).real).ravel()
            tr /= np.linalg.norm(tr)
            rate, vec = largest()
            if abs(vec@tr) < .99:
                raise ArithmeticError("Lost translation identity")
            return largest(vec)[0], rate, float(np.linalg.norm(gain*op(tr)-tr))
        rate, vec = largest()
        if j == 1:
            return rate, largest(vec)[0]
        return rate

    def evaluate(self, bias, excess):
        a = self.a+self.coeff["self_bias_squared"]*bias**2
        if not (np.isfinite(excess) and excess > 0. and a > 0.):
            raise ValueError("Expected positive excess and supercritical roll")
        gain = self.c["critical_mu"]*(1.+excess)
        radius = np.sqrt(excess/self.a)
        cubic = -self.d*radius**2+abs(2*bias*self.triple)*radius
        z, slope, residual = self.solve(gain, bias, radius)
        other, translation, tr_error = self.rates(gain, slope, 0, z)
        leading, paired = self.rates(gain, slope, 1, z)
        for j in range(2, len(self.diag)):
            if gain*slope.max()*self.ceiling[j]-1. > other:
                other = max(other, self.rates(gain, slope, j, z))
        r = np.sqrt(excess/a)
        d = self.d+self.coeff["gap_bias_squared"]*bias**2
        corrected = -d*r*r+abs(2*bias*self.triple)*r
        return dict(kind=self.c["kind"], kernel=self.c["kernel"], n=self.n, m=self.m,
                    bias=bias, excess=excess, q=self.c["critical_q"],
                    amplitude=float(np.mean(z*self.mode)/2), residual=residual,
                    cubic_rate=float(cubic), corrected_rate=float(corrected),
                    transverse_rate=leading, paired_rate=paired,
                    translation_rate=translation, translation_residual=tr_error, other_rate=other)


def crossing(roll, bias=.01):
    scalar = roll.c["kind"] == "bulk"
    key = "transverse_rate" if scalar else "paired_rate"
    lo, hi = (.0003, .0005) if scalar else (.0001, .001)
    root = brentq(lambda e: roll.evaluate(bias, e)[key], lo, hi, xtol=2e-12)
    row = roll.evaluate(bias, root)
    if abs(row[key]) > 1e-10:
        raise ArithmeticError("Unresolved crossing")
    row.update(branch="leading" if scalar else "paired", bracket=[lo, hi])
    return row


def report():
    cases = [("even", "finite"), ("even", "wrapped"), ("bulk", "finite")]
    coeff = [coefficients(kind, m, kernel) for kind, kernel in cases
             for m in ((24, 48, 96) if kind == "even" else (1,))]
    alt = [coefficients("even", 48, ratio=r) for r in (.001, .01, .05, .1, .2, .6, .8)]
    alt += [coefficients("even", 48, inhibition=t) for t in (.12, .15, .2, .3, .4, .5, .75, .9)]
    alt += [coefficients("even", 48, q=q) for q in (1., 1.013)]
    w1 = np.exp(-2*np.radians(20.)**2)-np.exp(-2*np.radians(60.)**2)
    alt.append(coefficients("even", 48, "wrapped", ratio=float(.35/w1), broad=1.5))
    rows, roots = [], []
    for kind, kernel in cases:
        scalar = kind == "bulk"
        for n, m in ((17, 24), (33, 48)):
            roll = Roll(kind, n, m, kernel)
            roots.append(crossing(roll))
            biases = (.01,) if scalar else (0., .01, .1)
            samples = (.0001, .0003, .0005, .001) if scalar else (1e-6, 1e-5, .0001, .001, .005, .01)
            for b in biases:
                for e in samples:
                    rows.append(roll.evaluate(b, e))
    return dict(format="bressloff-exchange-v1", model_family="bressloff_orientation_hypercolumn",
                source_key="bressloff-2001", implementation_status="full logistic roll and cubic feedback",
                public_claim_level="conditional fixed-cell stability diagnostic",
                rights_status="generated summary metrics only", calibration_claim_allowed=False,
                source_url="https://doi.org/10.1098/rstb.2000.0769",
                bias="tanh(gamma*zeta/2)", excess="mu/mu_c - 1", time="decay time units",
                normalization="unit RMS angular modes, z = gamma*a/2",
                domain="one 120-degree periodic cell, bulk is scalar p=0 truncation",
                coefficients=coeff, alternatives=alt, rows=rows, crossings=roots)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    path = cli.parse_args().out
    data = report()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(data, indent=2, allow_nan=False)+"\n").encode())
