"""Stationary two-wave branch and full linearized spectrum on a periodic 120° cell."""
import argparse
import json
import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from scipy.fft import fft, ifft, rfft2, irfft2
from scipy.optimize import brentq
from scipy.sparse.linalg import LinearOperator, eigsh, gmres

from bressloff_emergence import build, setup, star


class Sheet:
    def __init__(self, kind, n, m, excess, kernel="wrapped", offset=0., scale=1.):
        if kind not in ("odd", "even") or n % 2 or excess <= 0.:
            raise ValueError("Need a contoured even-sized cell above onset")
        if not np.isfinite(scale) or scale <= 0.:
            raise ValueError("Invalid spatial frequency scale")
        self.c = setup(kind, 120, n=n, m=m, kernel=kernel, scale=scale)
        self.kernel = build(self.c)
        self.mu = self.c["critical_mu"]*(1.+excess)
        self.shape = (n, n, m)
        self.size = n*n*m
        self.n = n
        if offset not in (0., .5):
            raise ValueError("Inversion must map the grid to itself")
        self.offset = offset
        self.axes = list(star(self.c))
        u, v, _ = [s[2]*np.sqrt(m) for s in self.axes]
        a = float(np.mean(u**4))
        g = float(np.mean((u*v)**2))
        # Detuning changes the linear growth of the allowed wave at fixed gain.
        growth = excess if scale == 1. else self.mu*self.axes[0][3]-1.
        if growth <= 0.:
            raise ValueError("The chosen wave does not grow at this gain")
        self.radius = np.sqrt(growth/((1.+growth)*(a+2.*g)))
        self.inactive = growth*(a-2.*g)/(a+2.*g)
        x, y = 2*np.pi*(np.indices((n, n))+offset)/n
        self.start = 2.*self.radius*(np.cos(x)[:, :, None]*u+np.cos(y)[:, :, None]*v)

    def apply(self, u):
        local, diag = self.kernel
        return u @ local + irfft2(rfft2(u, axes=(0, 1))*diag, axes=(0, 1))

    def rhs(self, u):
        return self.mu*self.apply(np.tanh(u))-u

    def project(self, u):
        # Even under joint spatial inversion and odd under the half-cell
        # diagonal translation. No interchange constraint at Nyquist.
        shift = int(1-2*self.offset)
        p = .5*(u+np.roll(u[::-1, ::-1], (shift, shift), axis=(0, 1)))
        return .5*(p-np.roll(p, (self.n//2, self.n//2), axis=(0, 1)))

    def solve(self):
        u = self.project(self.start)
        history = []
        for _ in range(14):
            f = self.rhs(u)
            err = float(abs(f).max())
            history.append(err)
            if err < 5.e-13:
                return u, history
            slope = 1./np.cosh(u)**2

            def action(x):
                # The complementary subspace has identity action.
                v = x.reshape(self.shape)
                return (v-self.mu*self.project(self.apply(slope*self.project(v)))).ravel()

            jac = LinearOperator((self.size, self.size), matvec=action, dtype=float)
            du, code = gmres(jac, self.project(f).ravel(), rtol=1.e-8, atol=1.e-14,
                             restart=90, maxiter=10)
            if code:
                raise ArithmeticError(f"Unresolved Newton step {code}")
            u += self.project(du.reshape(self.shape))
        raise ArithmeticError(f"Stationary solve failed {history}")

    def symmetric(self, u):
        scale = 1./np.cosh(u)
        return lambda v: self.mu*scale*self.apply(scale*v)-v

    def translations(self, u):
        k = np.fft.fftfreq(self.n)*self.n
        k[self.n//2] = 0.
        cols = []
        for i in (0, 1):
            shape = [1, 1, 1]
            shape[i] = self.n
            du = ifft(fft(u, axis=i)*(1j*k).reshape(shape), axis=i).real
            cols.append((du/np.cosh(u)).ravel())
        return np.linalg.qr(np.stack(cols, axis=1))[0]

    def amplitudes(self, u):
        hat = np.fft.fft2(u, axes=(0, 1))/self.n**2
        phase = 2.*np.pi*self.offset/self.n
        return np.array([hat[i, j] @ vec * np.exp(-1j*(i+j)*phase)
                         for i, j, vec, _ in self.axes])/np.sqrt(self.shape[2])

    def spectrum(self, u, count=10):
        sym = self.symmetric(u)
        tr = self.translations(u)
        size = self.size

        def action(x):
            return sym(x.reshape(self.shape)).ravel()

        translation_residual = max(np.linalg.norm(action(t)) for t in tr.T)
        matrix = LinearOperator((size, size), matvec=action, dtype=float)
        values, vectors = eigsh(matrix, k=count, which="LA", ncv=42, tol=1.e-11,
                                v0=np.random.default_rng(42).standard_normal(size))
        overlap = np.sum((tr.T @ vectors)**2, axis=0)
        if sum(overlap > .9) != 2 or min(overlap[overlap > .9]) < .99:
            raise ArithmeticError(f"Could not identify translations {overlap}")
        if values[0] > -1.e-6:
            raise ArithmeticError("Need more leading eigenpairs")
        rows = []
        for rate, v, share in zip(values[::-1], vectors.T[::-1], overlap[::-1]):
            error = float(np.linalg.norm(action(v)-rate*v))
            state = v.reshape(self.shape)*np.cosh(u)
            amp = self.amplitudes(state)
            norm = np.sum(state**2)
            inactive = float(2*size*abs(amp[2])**2/norm)
            difference = float(size*(amp[0]-amp[1]).real**2/norm)
            rows.append(dict(rate=float(rate), residual=error, translation_share=float(share),
                             absent_mode_share=inactive, amplitude_difference_share=difference,
                             absent_cosine_share=float(2*size*amp[2].real**2/norm)))
        return rows, float(translation_residual)


def examine(kind, n, m, excess, kernel="wrapped", offset=0.):
    sheet = Sheet(kind, n, m, excess, kernel, offset)
    u, hist = sheet.solve()
    a = abs(sheet.amplitudes(u))
    if min(a[:2]) < sheet.radius/2 or a[2] > 1.e-10:
        raise ArithmeticError("Lost two-wave branch")
    eigen, error = sheet.spectrum(u)
    others = [r for r in eigen if r["translation_share"] < .5]
    translations = [r["rate"] for r in eigen if r["translation_share"] > .5]
    if max(r["residual"] for r in eigen) > 1.e-9:
        raise ArithmeticError("Unresolved eigensystem")
    return dict(domain=sheet.c, excess=excess, mu=sheet.mu, offset_cells=offset, residual=hist[-1],
                newton_residuals=hist, amplitudes=a.tolist(), cubic_radius=float(sheet.radius),
                cubic_inactive_rate=float(sheet.inactive),
                cubic_difference_rate=float(-2.*sheet.inactive),
                translation_residual=error, eigenpairs=eigen,
                translation_rates=translations, largest_unrestricted=eigen[0]["rate"],
                largest_transverse=max(r["rate"] for r in others),
                unstable_directions=sum(r["rate"] > 1.e-9 for r in others))


def missing_rate(kind, excess, cosine, n=12, m=24):
    """Track either missing-mode phase separately through zero.

    The stationary profile changes sign under the diagonal half-shift so
    its squared hyperbolic secant is invariant. Both missing-mode phases
    have positive half-shift parity and differ under inversion.
    """
    a = Sheet(kind, n, m, excess)
    u, _ = a.solve()
    sym = a.symmetric(u)

    def sector(v):
        x = .5*(v+np.roll(v, (n//2, n//2), axis=(0, 1)))
        return .5*(x+(1 if cosine else -1)*np.roll(x[::-1, ::-1], (1, 1), axis=(0, 1)))

    def op(x):
        v = x.reshape(a.shape)
        p = sector(v)
        # Shift by one so eigsh sees a well-scaled eigenvalue at the crossing.
        return (sector(sym(p))+p).ravel()

    matrix = LinearOperator((a.size, a.size), matvec=op, dtype=float)
    value, vec = eigsh(matrix, k=1, which="LA", ncv=36, tol=1.e-12,
                       v0=np.random.default_rng(42).standard_normal(a.size))
    state = vec[:, 0].reshape(a.shape)*np.cosh(u)
    share = 2*a.size*abs(a.amplitudes(state)[2])**2/np.sum(state**2)
    if share < .9 or np.linalg.norm(op(vec[:, 0])-value[0]*vec[:, 0]) > 1.e-9:
        raise ArithmeticError("Root lost its missing-mode identity")
    return float(value[0]-1.)


def crossing(kind, cosine):
    bounds = (.0005, .003) if kind == "odd" else (.00005, .0002)
    root = brentq(lambda x: missing_rate(kind, x, cosine), *bounds, xtol=2.e-10)
    checks = []
    for n, m in ((12, 24), (16, 24), (12, 48)):
        checks.append(dict(n=n, m=m, rate=missing_rate(kind, root, cosine, n, m)))
    return dict(kind=kind, phase="cosine" if cosine else "sine",
                bracket=list(bounds), excess=root, checks=checks)


def report():
    rows, roots = [], []
    for kind in ("odd", "even"):
        for e in (.000001, .00005, .0001, .0005, .002, .012):
            for n in (12, 16):
                row = examine(kind, n, 24, e)
                print(kind, e, n, row["largest_transverse"], flush=True)
                rows.append(row)
        for n, m, offset in ((12, 24, .5), (16, 24, .5), (20, 24, 0.), (20, 24, .5),
                             (16, 48, 0.)):
            row = examine(kind, n, m, .012, offset=offset)
            print(kind, n, m, offset, row["translation_rates"], flush=True)
            rows.append(row)
        for cosine in (True, False):
            result = crossing(kind, cosine)
            print(result, flush=True)
            roots.append(result)
    return dict(format="bressloff-twomode-v1", model_family="bressloff_orientation_hypercolumn",
                source_key="bressloff-2001", implementation_status="stationary full field and spectrum",
                public_claim_level="conditional numerical diagnostic",
                rights_status="generated summary metrics only", calibration_claim_allowed=False,
                response="centered tanh", domain="one 120-degree periodic cell", rows=rows,
                crossings=roots)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    path = cli.parse_args().out
    data = report()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(data, indent=2, allow_nan=False)+"\n").encode())
