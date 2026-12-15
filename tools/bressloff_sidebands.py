"""Longer-period perturbations of the centered two-wave solution."""
import argparse
import json
from pathlib import Path

from bressloff_twomode import Sheet
from bressloff_emergence import build, lateral, wave, step, EPS
import numpy as np
from scipy.fft import fft2, ifft2, rfft2, irfft2
from scipy.sparse.linalg import LinearOperator, eigsh


def sectors(cells):
    """Residues of the supercell Fourier indices, modulo complex conjugation."""
    for i, j in np.ndindex(cells, cells):
        if (i or j) and (i, j) <= (-i % cells, -j % cells):
            yield i, j


def tiled_kernel(sheet, cells):
    return build(dict(sheet.c, cells=cells, n=sheet.n*cells))


def tiled_operator(sheet, u, cells):
    local, diag = tiled_kernel(sheet, cells)
    root = np.tile(1/np.cosh(u), (cells, cells, 1))

    def action(v):
        w = root*v
        y = irfft2(rfft2(w, axes=(0, 1))*diag, axes=(0, 1))
        return sheet.mu*root*(w@local + y)-v
    return action


class Block:
    """One Bloch sector. Inversion about the origin makes its Fourier matrix real."""
    def __init__(self, sheet, u, cells, i, j):
        if sheet.offset or not (0 <= i < cells and 0 <= j < cells):
            raise ValueError("Use a centered branch and a residue within the supercell")
        self.sheet = sheet
        self.root = 1/np.cosh(u)
        self.cells, self.ij = cells, (i, j)
        n = sheet.n
        self.size = cells*n
        self.indices = (np.arange(n)*cells+i, np.arange(n)*cells+j)
        # Match the rFFT storage of the full tiled grid, including its Nyquist lines.
        def diag(a, b):
            if b > self.size//2:
                a, b = -a, self.size-b
            def signed(x):
                return ((x+self.size//2) % self.size-self.size//2)/cells
            def response(x):
                return lateral(sheet.c["kind"], sheet.c["m"], *wave(sheet.c, signed(x), b/cells))
            d = response(a)
            if b == self.size//2:
                d = (d+response(-a))/2
            return d
        self.diagonal = np.array([[diag(a, b) for b in self.indices[1]] for a in self.indices[0]])

    def multiply(self, v):
        return fft2(self.root*ifft2(v, axes=(0, 1)), axes=(0, 1)).real

    def action(self, v):
        w = self.multiply(v)
        return self.sheet.mu*self.multiply(w@self.sheet.kernel[0]+self.diagonal*w)-v

    def leading(self):
        shape, size = self.sheet.shape, self.sheet.size
        op = LinearOperator((size, size), matvec=lambda v: self.action(v.reshape(shape)).ravel(),
                            dtype=float)
        values, vs = eigsh(op, k=1, which="LA", ncv=36, tol=1.e-10,
                           v0=np.random.default_rng(42).standard_normal(size))
        rate, v = float(values[0]), vs[:, 0].reshape(shape)
        error = float(np.linalg.norm(self.action(v)-rate*v))
        if not error < 1.e-9:
            raise ArithmeticError("Inaccurate eigenpair")
        return rate, error, v

    def lift(self, v):
        """Real combination of the sector and its conjugate on the tiled grid."""
        z = np.zeros((self.size, self.size, v.shape[2]), dtype=complex)
        z[np.ix_(*self.indices)] = v
        return ifft2(z, axes=(0, 1), norm="ortho").real


def probe(block, u, v, rate, steps=64):
    """Evolve two small opposite perturbations with the original nonlinear field."""
    sheet = block.sheet
    kernel = tiled_kernel(sheet, block.cells)
    base = np.tile(u, (block.cells, block.cells, 1))
    # Undo the similarity transform before time stepping in physical coordinates.
    # For self-conjugate sectors one quadrature can vanish. Use the stronger
    # component and check its residual before normalizing the perturbation.
    direction = max((block.lift(v), block.lift(1j*v)), key=np.linalg.norm)
    norm = float(np.linalg.norm(direction))
    direct = tiled_operator(sheet, u, block.cells)
    error = float(np.linalg.norm(direct(direction)-rate*direction))
    if not (norm >= .7 and error < 1.e-9):
        raise ArithmeticError("Invalid tiled eigenmode")
    du = direction*np.cosh(base)
    du *= 1.e-5/np.max(np.abs(du))
    pair = np.stack([base+du, base-du])
    for _ in range(steps):
        pair = step(pair, kernel, sheet.mu, 1., 0.)
    observed = np.log(np.linalg.norm(pair[0]-pair[1])/(2*np.linalg.norm(du)))/steps
    return dict(observed=float(observed), predicted=rate, absolute_error=float(abs(observed-rate)),
                steps=steps, dt=1., amplitude=1.e-5, cells=block.cells, residue=list(block.ij),
                lift_norm=norm, tiled_residual=error)


def study(kind):
    rows, probes, refinement, long_waves = [], [], [], []
    sheet = Sheet(kind, 12, 24, EPS)
    u, hist = sheet.solve()
    for d in range(2, 9):
        rates = []
        best = -np.inf
        for i, j in sectors(d):
            block = Block(sheet, u, d, i, j)
            rate, err, v = block.leading()
            multiplicity = 1 if (2*i)%d == (2*j)%d == 0 else 2
            rates.append(dict(residue=[i, j], rate=rate, residual=err, multiplicity=multiplicity))
            if rate > best:
                best, winner, vector = rate, block, v
        if d in (2, 3, 4):
            probes.append(probe(winner, u, vector, best))
        rows.append(dict(cells=d, leading=best, residue=list(winner.ij), sectors=rates))
        print(kind, d, best, winner.ij, flush=True)

    for n, m in ((12, 48), (16, 24), (20, 24)):
        fine = Sheet(kind, n, m, EPS)
        state, history = fine.solve()
        def measure(d, i, j):
            rate, err, _ = Block(fine, state, d, i, j).leading()
            return dict(n=n, m=m, cells=d, residue=[i, j], rate=rate, residual=err,
                        stationary_error=history[-1])
        for row in rows:
            refinement.append(measure(row["cells"], *row["residue"]))
        if n >= 16:
            for d in (12, 24, 48, 96):
                for i, j in ((1, 0), (1, 1), (1, 2), (1, 3), (1, d-1)):
                    long_waves.append(measure(d, i, j))
    return dict(kind=kind, domain=sheet.c, stationary_error=hist[-1], scan=rows,
                probes=probes, refinement=refinement, long_waves=long_waves)


def report():
    return dict(format="bressloff-sidebands-v1", model_family="bressloff_orientation_hypercolumn",
                source_key="bressloff-2001", implementation_status="two-wave supercell spectrum",
                public_claim_level="conditional numerical diagnostic",
                rights_status="generated summary metrics only", calibration_claim_allowed=False,
                excess=EPS, response="centered tanh", fields=[study(k) for k in ("odd", "even")])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    path = cli.parse_args().out
    result = report()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(result, indent=2, allow_nan=False)+"\n").encode())
