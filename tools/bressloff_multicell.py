"""Longer-period perturbations of positive unequal shifted-logistic triads."""
import argparse
import json
from pathlib import Path

from bressloff_hexagon import Hexagon
from bressloff_emergence import lateral, step, wave
from bressloff_rectangle import solve
from bressloff_sidebands import Block, sectors, tiled_kernel
import numpy as np
from scipy.fft import fft2, ifft2, irfft, irfft2, rfft, rfft2


class Rectangle(Hexagon):
    """Keep the unequal field from the existing constrained Newton solve."""
    def __init__(self, ratio, n, m):
        super().__init__("even", n, m, kernel="finite", bias=.01)
        self.z = None
        self.row = solve(self, ratio)
        self.offset = 0.
        self.kernel = self.local, self.diag
        self.shape, self.size = self.z.shape, self.z.size
        amplitudes = self.waves.real @ self.z.ravel()/self.size
        if not np.allclose(amplitudes, self.row["amplitudes"], rtol=0., atol=1.e-10):
            raise ArithmeticError("Wrong stationary field")

    def spectrum(self, gain, z, slope, with_direction=False):
        # solve also evaluates the equal hexagon for comparison, after the triad.
        if self.z is None:
            self.mu, self.z, self.root = gain, z, np.sqrt(slope)
        return super().spectrum(gain, z, slope, with_direction)


class Sector(Block):
    """Use the shifted slope and allow an odd number of sites in a supercell."""
    def __init__(self, sheet, cells, i, j):
        super().__init__(sheet, sheet.z, cells, i, j)
        self.root = sheet.root
        # Block assumes an even total size. For odd sizes the final rFFT
        # column has no Nyquist symmetry, so restore its unaveraged symbol.
        if self.size % 2:
            edge = self.size//2
            for col in np.flatnonzero(np.isin(self.indices[1], [edge, edge+1])):
                b = edge if self.indices[1][col] == edge else -edge
                for row, a in enumerate(self.indices[0]):
                    x = (a if a <= edge else a-self.size)/cells
                    q = wave(sheet.c, x, b/cells)
                    self.diagonal[row, col] = lateral("even", sheet.m, *q)


def probe(block, v, rate, steps=64):
    """Check the physical eigenvector and its growth in the full nonlinear field."""
    h, d = block.sheet, block.cells
    kernel = local, diag = tiled_kernel(h, d)
    base = np.tile(h.z, (d, d, 1))
    # One component can vanish at self-conjugate residues.
    direction = max((block.lift(v), block.lift(1j*v)), key=np.linalg.norm)
    norm = float(np.linalg.norm(direction))
    root = 1/(np.cosh(base)-h.bias*np.sinh(base))
    du = direction/root
    w = du*root**2
    y = irfft2(rfft2(w, axes=(0, 1))*diag, s=w.shape[:2], axes=(0, 1))
    error = float(np.linalg.norm(h.mu*(w@local+y)-(1+rate)*du)/np.linalg.norm(du))
    if not (norm >= .7 and error < 1.e-9):
        raise ArithmeticError("Invalid tiled eigenmode")
    du *= 1.e-5/np.max(np.abs(du))
    pair = np.stack([base+du, base-du])
    for _ in range(steps):
        pair = step(pair, kernel, h.mu, 1., h.bias)
    observed = float(np.log(np.linalg.norm(pair[0]-pair[1])/(2*np.linalg.norm(du)))/steps)
    if not abs(observed-rate) < 1.e-8:
        raise ArithmeticError("Growth differs from tiled perturbation")
    return dict(observed=observed, predicted=rate, absolute_error=abs(observed-rate),
                steps=steps, dt=1., amplitude=1.e-5, cells=d, residue=list(block.ij),
                lift_norm=norm, tiled_residual=error)


def strip_stepper(h, d):
    """Exact nonlinear subspace with cell index (2*i+j) mod d, for odd d."""
    if d < 3 or d % 2 == 0:
        raise ValueError("Use odd repetitions without Nyquist lines")
    n = h.n
    x, y = np.indices((n, n))
    k = np.arange(d//2+1)[:, None, None]
    twist = np.exp(2j*np.pi*k*(2*x+y)/(n*d))[..., None]
    freq = np.fft.fftfreq(n*d)*n
    a, b = freq[(x*d+2*k) % (n*d)], freq[y*d+k]
    diag = np.array([lateral("even", h.m, *wave(h.c, i, j))
                     for i, j in zip(a.flat, b.flat)]).reshape((*a.shape, h.m))

    def rhs(z):
        f = np.tanh(z)
        f /= 1-h.bias*f
        # A phase harmonic k accumulates a twist (2k,k)/d within one cell.
        u = fft2(rfft(f, axis=0)*twist.conj(), axes=(1, 2))
        y = irfft(ifft2(u*diag, axes=(1, 2))*twist, n=d, axis=0)
        return h.mu*(f@h.local+y)-z
    return lambda z: z+rhs(z+.5*rhs(z))


def strip_probe(h, d, steps=4):
    """Test a growing (2,1) mode without materializing d² copies of the field."""
    advance = strip_stepper(h, d)
    rate, err, v = Sector(h, d, 2, 1).leading()
    x, y = np.indices((h.n, h.n))
    phase = (2*x+y)/h.n+np.arange(d)[:, None, None]
    mode = ifft2(v, axes=(0, 1))/h.root
    du = (np.exp(2j*np.pi*phase/d)[..., None]*mode).real
    du *= 1.e-5/np.max(np.abs(du))
    plus, minus = h.z+du, h.z-du
    for _ in range(steps):
        plus, minus = advance(plus), advance(minus)
    observed = float(np.log(np.linalg.norm(plus-minus)/(2*np.linalg.norm(du)))/steps)
    if not abs(observed-rate) < 1.e-9:
        raise ArithmeticError("Growth differs in nonlinear strip")
    return dict(observed=observed, predicted=rate, absolute_error=abs(observed-rate),
                steps=steps, dt=1., amplitude=1.e-5, cells=d, residue=[2, 1], residual=err)


def scan(h, sizes):
    rows, checks = [], []
    for d in sizes:
        rates = []
        best = -np.inf
        for i, j in sectors(d):
            block = Sector(h, d, i, j)
            rate, err, v = block.leading()
            copies = 1 if (2*i) % d == (2*j) % d == 0 else 2
            rates.append(dict(residue=[i, j], rate=rate, residual=err, multiplicity=copies))
            if rate > best:
                best, winner, vector = rate, block, v
        if d in (2, 3):
            checks.append(probe(winner, vector, best))
        rows.append(dict(cells=d, leading=best, residue=list(winner.ij), sectors=rates))
        print(h.row["ratio"], d, best, winner.ij, flush=True)
    return rows, checks


def measure(h, cells, i, j):
    rate, err, _ = Sector(h, cells, i, j).leading()
    return dict(n=h.n, m=h.m, cells=cells, residue=[i, j], rate=rate, residual=err)


def study(ratio):
    h = Rectangle(ratio, 13, 24)
    rows, checks = scan(h, range(2, 9))
    middle = Rectangle(ratio, 17, 24)
    refined = [measure(middle, r["cells"], *r["residue"]) for r in rows]
    fine = Rectangle(ratio, 19, 48)
    waves = []
    for d in (12, 24, 48, 96, 192):
        for i, j in ((1, 0), (1, 1), (1, 2), (1, d-1)):
            waves.append(measure(middle, d, i, j))

    # Bracket one change along the (2,1) ray, without assuming monotonicity.
    points = {}
    def at(d):
        if d not in points:
            row = measure(middle, d, 2, 1)
            waves.append(row)
            points[d] = row["rate"]
        return points[d]

    for d in (12, 24, 48, 96, 129, 192, 384):
        at(d)
    low, high = 48, 96
    if not at(low) < 0 < at(high):
        raise ArithmeticError("No sign change")
    while high-low > 1:
        mid = (low+high)//2
        if at(mid) < 0:
            low = mid
        else:
            high = mid
    print(ratio, low, at(low), high, at(high), flush=True)
    for d in sorted({48, low, high, 96, 129, 192, 384}):
        waves.append(measure(fine, d, 2, 1))
    keys = ("n", "m", "excess", "leading_rate", "residual", "translation_rates")
    grids = [{k: g.row[k] for k in keys} for g in (middle, fine)]
    return dict(**{k: h.row[k] for k in (*keys, "ratio", "amplitudes")},
                scan=rows, probes=checks, refined_grids=grids, refinement=refined,
                long_waves=waves, bracket=[low, high], strip_probe=strip_probe(middle, 129))


def report():
    return dict(format="bressloff-multicell-v1", model_family="bressloff_orientation_hypercolumn",
                source_key="bressloff-2001", implementation_status="unequal triad Bloch spectrum",
                public_claim_level="conditional finite-domain stability diagnostic",
                rights_status="generated summary metrics only", calibration_claim_allowed=False,
                source_url="https://doi.org/10.1098/rstb.2000.0769",
                kernel="finite", bias=.01, excess="mu/mu_c - 1", time="decay time units",
                response="tanh(z)/(1-bias*tanh(z))", kind="even",
                ratio="first amplitude divided by mean of second and third",
                domain="D by D repeats of a cell with reciprocal angle 120 degrees",
                scan="all nonzero residues up to conjugacy, D=2 through 8",
                long_waves="directional samples only, bracket is one sign change of residue (2,1)",
                fields=[study(r) for r in (.25, .5)])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    path = cli.parse_args().out
    result = report()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(result, indent=2, allow_nan=False)+"\n").encode())
