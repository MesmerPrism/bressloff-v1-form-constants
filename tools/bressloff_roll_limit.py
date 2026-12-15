"""Extend the logistic roll past onset while tracking separate disturbance blocks."""
import argparse
import json
import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from scipy.fft import fft, ifft
from scipy.linalg import solve
from scipy.optimize import brentq, minimize_scalar
from scipy.sparse.linalg import LinearOperator, eigsh

from bressloff_emergence import lateral, local, setup, wave
from bressloff_exchange import response


BIAS = .01


class Sheet:
    def __init__(self, n, m, sign=1, offset=0.):
        if n%2 == 0 or sign not in (-1, 1) or offset not in (0., .5):
            raise ValueError("Use odd spatial grids and one of two reflection centers")
        self.c = setup("even", 120, n=n, m=m, kernel="finite")
        self.n, self.m, self.sign = n, m, sign
        self.i = np.rint(np.fft.fftfreq(n)*n).astype(int)
        self.angles = np.minimum(np.arange(m), m-int(2*offset)-np.arange(m))
        self.offset = offset
        self.local = local(m, "finite")
        self.diagonal = {}
        if offset:
            def at(q):
                return -np.linalg.eigvalsh(self.local+np.diag(self.lateral(q, 0.)))[-1]
            peak = minimize_scalar(at, bounds=(.05, 3.), method="bounded",
                                   options={"xatol": 1e-10})
            self.c.update(critical_q=float(peak.x), critical_mu=float(-1./peak.fun))
        self.mu = self.c["critical_mu"]
        phi = (np.arange(m)+offset)*np.pi/m
        top = self.local+np.diag(self.lateral(self.c["critical_q"], 0.))
        u = np.linalg.eigh(top)[1][:, -1]
        self.u = u*np.sign(u@np.cos(2*phi))*np.sqrt(m)
        self.v, self.w = np.roll(self.u, 2*m//3), np.roll(self.u, m//3)
        x = np.arange(n)*2*np.pi/n
        self.mode = 2*sign*np.cos(x[:, None])*self.u
        self.p, self.q = n//2+1, m//2+1-int(2*offset)
        # Restrict K to fields even in the spatial phase and axial angle.
        # Each pair of reflected columns contributes once per distinct sample.
        ang = self.local[:self.q, :self.q].copy()
        for i in range(self.q, m):
            ang[:, self.angles[i]] += self.local[:self.q, i]
        a = np.kron(np.eye(self.p), ang).reshape(self.p, self.q, self.p, self.q)
        weights = ifft(self.block(0), axis=0).real
        idx = np.arange(self.p)
        for j in range(self.q):
            part = weights[idx[:, None]-idx, j]
            part[:, 1:] += weights[idx[:, None]+idx[1:], j]
            a[:, j, :, j] += part
        self.folded = a.reshape(self.p*self.q, -1)

    def lateral(self, x, y):
        delta = self.offset*np.pi/self.m
        xp = x*np.cos(delta)+y*np.sin(delta)
        yp = y*np.cos(delta)-x*np.sin(delta)
        return lateral("even", self.m, xp, yp)

    def block(self, j):
        if j not in self.diagonal:
            self.diagonal[j] = np.array([self.lateral(*wave(self.c, i, j))
                                         for i in self.i])
        return self.diagonal[j]

    def apply(self, z):
        return z@self.local+ifft(fft(z, axis=0)*self.block(0), axis=0).real

    def stationary(self, e, start=None):
        if start is None:
            start = self.mode*np.sqrt(e/np.mean(self.u**4))
        y = start[:self.p, :self.q].flatten()
        gain = self.mu*(1+e)
        for _ in range(16):
            f, slope = response(y, BIAS)
            err = gain*(self.folded@f)-y
            if abs(err).max() < 5e-14:
                z = y.reshape(self.p, self.q)[abs(self.i[:, None]), abs(self.angles)]
                if np.mean(z*self.mode)/2 < .001:
                    raise ArithmeticError("Lost roll")
                return z
            jac = -gain*self.folded*slope
            jac.flat[::len(y)+1] += 1.
            y += solve(jac, err, assume_a="gen", check_finite=False)
        raise ArithmeticError(f"Unresolved Newton step {e}")

    def spectrum(self, z, e, j, count, axial_odd=False):
        gain = self.mu*(1+e)
        scale = np.sqrt(response(z, BIAS)[1])
        d = self.block(j)
        # The stationary field is even in x. Multiplication in x is a real
        # circular convolution on the complex Fourier coefficients.
        def multiply(v, s):
            return fft(s*ifft(v, axis=0), axis=0).real

        if axial_odd and j != 0:
            raise ValueError("This reflection sector requires j=0")

        def action(x):
            u = x.reshape(z.shape)
            if axial_odd:
                # Exclude translation at the axial crossing by taking the
                # angular-odd, spatially odd sector. The complement sees -I.
                u = .5*(u-u[:, (-np.arange(self.m)-int(2*self.offset)) % self.m])
                u = .5*(u-u[(-np.arange(self.n)) % self.n])
            y = multiply(u, scale)
            return gain*multiply(y@self.local+d*y, scale).ravel()-x

        a = LinearOperator((z.size, z.size), matvec=action, dtype=float)
        rates, vectors = eigsh(a, k=count, which="LA", tol=1e-11, ncv=max(32, 3*count),
                               v0=np.random.default_rng(42).standard_normal(z.size))
        err = max(np.linalg.norm(action(v)-r*v) for v, r in zip(vectors.T, rates))
        if err > 1e-9:
            raise ArithmeticError("Unresolved eigensystem")
        vec = vectors[:, ::-1].T.reshape(count, *z.shape)
        return rates[::-1], vec, float(err)

    def measure(self, z, e):
        gain = self.mu*(1+e)
        f, slope = response(z, BIAS)
        residual = float(abs(gain*self.apply(f)-z).max())
        if residual > 1e-12:
            raise ArithmeticError("Full stationary equation failed")
        main, p, a = self.spectrum(z, e, 1, 2)
        axial, v, b = self.spectrum(z, e, 0, 6)
        second, _, c = self.spectrum(z, e, 2, 1)
        scale = np.sqrt(slope)
        tr = fft(ifft(self.i[:, None]*fft(z, axis=0), axis=0)*scale, axis=0).real
        tr /= np.linalg.norm(tr)
        similarity = np.sum(v*tr, axis=(1, 2))**2
        index = int(np.argmax(similarity))
        resolved = bool(similarity[index] > .99)
        axial_rate = float(np.delete(axial, index)[0] if resolved else axial[0])
        # A right eigenvector of K D is K sqrt(D) p up to normalization.
        # Avoid dividing by slopes near zero at large gain.
        scaled = fft(ifft(p, axis=1)*scale, axis=1).real
        state = scaled@self.local+self.block(1)*scaled
        weights = np.sum(state**2, axis=(1, 2))*2*self.m
        y, w = state[:, 0]@self.v, state[:, 1]@self.w
        positive = (y+self.sign*w)**2/weights
        negative = (y-self.sign*w)**2/weights
        return dict(n=self.n, m=self.m, sign=self.sign, offset=self.offset, excess=e, gain=gain,
                    minimum_abs_field=float(abs(z).min()), peak_slope=float(slope.max()),
                    maximum_spatial_jump=float(abs(z-np.roll(z, 1, axis=0)).max()),
                    amplitude=float(np.mean(z*self.mode)/2), residual=residual,
                    transverse_rate=float(main[0]), paired_rate=float(main[1]),
                    positive_share=float(positive[0]), negative_share=float(negative[0]),
                    paired_positive_share=float(positive[1]), paired_negative_share=float(negative[1]),
                    translation_rate=float(axial[index]) if resolved else None,
                    translation_overlap=float(similarity[index]),
                    axial_rate=axial_rate, second_rate=float(second[0]),
                    axial_top=float(axial[0]), eigen_residual=max(a, b, c))


GAINS = (.01, .012, .02, .03, .04, .05, .06, .07, .08, .09, .1, .11, .12, .15,
         .2, .3, .5, .75, 1., 1.5, 2., 2.5, 3., 4., 5., 6., 8., 10., 12.)


def roll_path(sheet, end):
    fields = {}
    z = None
    for e in GAINS:
        if e > end:
            break
        z = sheet.stationary(e, z)
        fields[e] = z
    return fields


def secondary(sheet, fields, j):
    lo, hi = (.01, .012) if j == 0 else (.06, .07)

    def rate(e):
        z = sheet.stationary(e, fields[lo])
        return float(sheet.spectrum(z, e, j, 1, axial_odd=(j == 0))[0][0])

    root = brentq(rate, lo, hi, xtol=2e-10)
    z = sheet.stationary(root, fields[lo])
    f = response(z, BIAS)[0]
    return dict(n=sheet.n, m=sheet.m, sign=sheet.sign, block=j, excess=root,
                rates=[rate(lo), rate(hi)], bracket=[lo, hi], root_rate=rate(root),
                residual=float(abs(sheet.mu*(1+root)*sheet.apply(f)-z).max()),
                transverse_rate=float(sheet.spectrum(z, root, 1, 1)[0][0]))


def apparent(sheet, fields):
    """Test every nonnegative transverse block at an apparent shifted-grid crossing."""
    lo, hi = {24: (3., 4.), 48: (6., 8.), 72: (10., 12.)}[sheet.m]

    def at(e):
        t = (e-lo)/(hi-lo)
        return sheet.stationary(e, (1.-t)*fields[lo]+t*fields[hi])

    def rate(e):
        return float(sheet.spectrum(at(e), e, 1, 1)[0][0])

    root = brentq(rate, lo, hi, xtol=1e-9)
    z = at(root)
    row = sheet.measure(z, root)
    def pair(e):
        return sheet.spectrum(at(e), e, 1, 2)[0]

    paired_root = brentq(lambda e: pair(e)[1], root-.01, root, xtol=1e-9)
    first, second = pair(paired_root)
    higher = [sheet.spectrum(z, root, j, 1) for j in range(3, sheet.p)]
    others = [row["axial_top"], row["paired_rate"], row["second_rate"]]
    others.extend(float(result[0][0]) for result in higher)
    row.update(bracket=[lo, hi], paired_excess=paired_root, paired_root_rate=float(second),
               leading_at_paired=float(first), side_excesses=[root-.001, root+.001],
               side_rates=[rate(root-.001), rate(root+.001)], all_other_rates=others,
               max_remaining_rate=max(others),
               max_higher_residual=max(t[2] for t in higher))
    return row


def report():
    rows, roots, apparent_roots, repeats = [], [], [], []
    primary = ((41, 24, 1, 4.), (81, 48, 1, 2.), (129, 24, 1, .2), (81, 48, -1, .2))
    for n, m, sign, end in primary:
        sheet = Sheet(n, m, sign)
        fields = roll_path(sheet, end)
        roots.extend(secondary(sheet, fields, j) for j in (0, 2))
        for e, z in fields.items():
            if e in (.01, .012, .02, .04, .06, .08, .1, .12, .2, .5, 1., 2., 3., 4.):
                rows.append(sheet.measure(z, e))
        if n == 41:
            # Repeat with half gain increments to check branch consistency.
            previous = 0.
            w = fields[.01]
            for e, z in fields.items():
                if previous:
                    w = sheet.stationary(.5*(previous+e), w)
                    w = sheet.stationary(e, w)
                    repeats.append(dict(excess=e, relative_l2=float(
                        np.linalg.norm(w-z)/np.linalg.norm(z))))
                previous = e
        print("primary", n, m, sign, flush=True)
    for m in (48, 72):
        sheet = Sheet(41, m)
        fields = roll_path(sheet, 4.)
        rows.extend(sheet.measure(fields[e], e) for e in (.01, .2, 1., 2., 3., 4.))
    for n, m in ((41, 24), (81, 24), (41, 48), (41, 72)):
        sheet = Sheet(n, m, offset=.5)
        fields = roll_path(sheet, {24: 4., 48: 8., 72: 12.}[m])
        apparent_roots.append(apparent(sheet, fields))
        for e in (.01, .2, 1., 2., 3., 4., 6., 8., 10., 12.):
            if e in fields:
                rows.append(sheet.measure(fields[e], e))
        print("shift", n, m, apparent_roots[-1]["excess"], flush=True)
    return dict(format="bressloff-roll-limit-v1", model_family="bressloff_orientation_hypercolumn",
                source_key="bressloff-2001", implementation_status="extended logistic roll spectrum",
                public_claim_level="conditional fixed-cell stability diagnostic",
                rights_status="generated summary metrics only", calibration_claim_allowed=False,
                source_url="https://doi.org/10.1098/rstb.2000.0769",
                bias=BIAS, excess="mu/mu_c - 1", time="decay time units",
                normalization="unit RMS angular modes, z = gamma*a/2",
                domain="one 120-degree periodic cell, finite local kernel, even contoured",
                offset="angular offset in bins", sign="spatial reflection center",
                rows=rows, secondary_crossings=roots, apparent_crossings=apparent_roots,
                half_step_comparison=repeats)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    path = cli.parse_args().out
    data = report()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(data, indent=2, allow_nan=False)+"\n").encode())
