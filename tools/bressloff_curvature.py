"""Directional long-wave growth of the two translations of an unequal triad."""
import argparse
import json
from pathlib import Path

from bressloff_multicell import Rectangle, Sector
from bressloff_emergence import lateral, spread, wave
import numpy as np
from scipy.fft import fft2
from scipy.optimize import brentq
from scipy.sparse.linalg import LinearOperator, cg, eigsh


def frequencies(c):
    indices = np.rint(np.fft.fftfreq(c["n"])*c["n"])
    return wave(c, *np.meshgrid(indices, indices, indexing="ij"))


def derivatives(c):
    """Coefficients of dx, dy and dx², dx dy, dy² for a shift qc*(dx,dy)."""
    x, y = frequencies(c)
    m, q = c["m"], c["critical_q"]
    offsets, weights = spread()
    angles = np.arange(m)[:, None]*np.pi/m+offsets
    a, b = np.cos(angles), np.sin(angles)
    t = x[..., None, None]*a+y[..., None, None]*b
    u = t*t
    narrow, broad = np.exp(-.5*u), np.exp(-4.5*u)
    g1 = .2*q*t*(9*broad-narrow)
    g2 = .1*q*q*((u-1)*narrow+(9-81*u)*broad)
    first = np.array([(g1*v)@weights for v in (a, b)])
    second = np.array([(g2*v)@weights for v in (a*a, 2*a*b, b*b)])
    return first, second


def spectrum(block, count):
    h = block.sheet
    op = LinearOperator((h.size, h.size), dtype=float,
                        matvec=lambda v: block.action(v.reshape(h.shape)).ravel())
    values, vecs = eigsh(op, k=count, ncv=40, which="LA", tol=1.e-11,
                         v0=np.random.default_rng(42).standard_normal(h.size))
    error = float(np.linalg.norm(op@vecs-vecs*values))
    if not error < 1.e-10:
        raise ArithmeticError("Unresolved Bloch spectrum")
    return op, values, vecs, error


def curvature(h):
    """Eliminate damped modes in the symmetric real Fourier representation."""
    block = Sector(h, 1, 0, 0)
    op, eig, vecs, _ = spectrum(block, 4)
    if not (eig[-3] < -1.e-6 and np.max(abs(eig[-2:])) < 1.e-10):
        raise ArithmeticError("Translation pair not isolated")
    # Label the near-neutral eigenspace by its physical x and y derivatives.
    # The common imaginary factor in their Fourier transforms cancels.
    def multiply(v):
        return block.multiply(v.reshape(h.shape)).ravel()

    z = fft2(h.z, axes=(0, 1)).real
    derivatives_xy = np.column_stack([multiply(z*k[..., None]) for k in frequencies(h.c)])
    template = derivatives_xy/np.linalg.norm(derivatives_xy, axis=0)
    modes = vecs[:, -2:]
    projected = modes@(modes.T@template)
    overlap = float(np.min(np.sum(projected**2, axis=0)))
    inv = (-np.arange(h.n)) % h.n

    def invert(v):
        return v.reshape(h.shape)[inv][:, inv].ravel()

    # Enforce inversion parity explicitly to remove roundoff mixing.
    odd = np.column_stack([.5*(v-invert(v)) for v in projected.T])
    basis = np.linalg.qr(odd)[0]
    basis *= np.sign(np.diag(basis.T@template))
    tr_error = float(np.linalg.norm(op@basis))
    if not (overlap > .9999 and tr_error < 1.e-10):
        raise ArithmeticError("Translation identification failed")

    first, second = derivatives(h.c)
    weighted = np.column_stack([multiply(t) for t in basis.T])
    forcing = []
    for symbol in first:
        derivative = np.column_stack([h.mu*multiply(symbol.ravel()*v) for v in weighted.T])
        forcing.append(derivative)
    linear_error = float(np.max(np.abs(basis.T@np.column_stack(forcing))))

    def damped(v):
        return -(op@v)+basis@(basis.T@v)

    # -H(0) is positive definite off the translations. The sources are even.
    system = LinearOperator(op.shape, dtype=float, matvec=damped)
    responses, residuals = [], []
    for source in forcing:
        cols = []
        for rhs in source.T:
            solution, info = cg(system, rhs, rtol=2.e-11, atol=1.e-15, maxiter=3000)
            if info:
                raise ArithmeticError("Unresolved corrector")
            solution = .5*(solution+invert(solution))
            residuals.append(np.linalg.norm(op@solution+rhs))
            cols.append(solution)
        responses.append(np.column_stack(cols))
    error = float(max(residuals))
    if not (error < 1.e-10 and linear_error < 1.e-11):
        raise ArithmeticError("Translation correction failed")

    direct = np.array([h.mu*weighted.T@(d.ravel()[:, None]*weighted) for d in second])
    feedback = np.zeros_like(direct)
    for i, g in enumerate(forcing):
        for j, r in enumerate(responses):
            feedback[i+j] += g.T@r
    raw = direct+feedback
    pencil = .5*(raw+raw.transpose(0, 2, 1))
    diagnostics = dict(translation_rates=eig[-2:].tolist(), shape_rate=float(eig[-3]),
                       overlap=overlap, translation_residual=tr_error,
                       first_order_residual=linear_error, corrector_residual=error,
                       symmetry_error=float(abs(raw-pencil).max()),
                       direct=direct.tolist(), feedback=feedback.tolist())
    return pencil, diagnostics


def rates(pencil, degrees):
    angle = np.deg2rad(degrees)
    x, y = np.cos(angle), np.sin(angle)
    return np.linalg.eigvalsh(x*x*pencil[0]+x*y*pencil[1]+y*y*pencil[2])[::-1]


def directions(pencil):
    """Solve the reflection-symmetric two-mode problem in u = sin²(theta)."""
    # These residual entries would change sign under reflection in the x axis.
    # A sum of Frobenius norms bounds the eigenvalue effect at any angle.
    error = float(np.sqrt(2)*(abs(pencil[0, 0, 1])+abs(pencil[2, 0, 1]))
                  +.5*np.linalg.norm(np.diag(pencil[1])))
    if error > 1.e-9:
        raise ValueError("Broken reflection symmetry")
    a, d = np.diag(pencil[0])
    b, e = np.diag(pencil[2])-np.array([a, d])
    g = pencil[1, 0, 1]
    bound = float(.5*max(a+d, a+d+b+e)+error)
    if bound >= 0:
        raise ValueError("Need a negative trace for every direction")

    def lead(u):
        x, y = a+b*u, d+e*u
        return float(.5*(x+y+np.sqrt((x-y)**2+4*g*g*u*(1-u))))

    # The discriminant of these pencils is concave in u. This makes the
    # leading eigenvalue concave too, so no narrow positive arc can be missed.
    if g == 0.:
        # Two uncoupled affine eigenvalues have their maximum at an endpoint.
        peak = float(lead(1.) > lead(0.))
    else:
        if (b-e)**2 >= 4*g*g:
            raise ValueError("Expected strictly concave discriminant")

        def slope_sign(u):
            diff = (a-d)+(b-e)*u
            disc = diff**2+4*g*g*u*(1-u)
            return (b+e)*np.sqrt(disc)+diff*(b-e)+2*g*g*(1-2*u)

        if slope_sign(0.) <= 0.:
            peak = 0.
        elif slope_sign(1.) >= 0.:
            peak = 1.
        else:
            peak = brentq(slope_sign, 0., 1.)

    def angle(u):
        return float(np.degrees(np.arcsin(np.sqrt(u))))

    # With negative trace, growth is equivalent to negative determinant.
    determinant = [b*e+g*g, a*e+b*d-g*g, a*d]
    roots = [angle(x.real) for x in np.roots(determinant) if np.isreal(x) and 0 < x.real < 1]
    ends = sorted([0., *roots, *(180.-t for t in roots), 180.])
    growing = [[lo, hi] for lo, hi in zip(ends, ends[1:])
               if lead(np.sin(np.deg2rad(.5*(lo+hi)))**2) > 0]
    peaks = [angle(peak)]
    if 0 < peak < 1:
        peaks.append(180.-peaks[0])
    return dict(maximum=lead(peak), maxima_deg=peaks, growing_deg=growing,
                lower_branch_bound=bound, reflection_error=error)


def validate(h, pencil, degrees, denominator):
    """Direct Bloch eigenvalues without using any symbol derivatives."""
    block = Sector(h, 1, 0, 0)
    x, y = frequencies(h.c)
    theta = np.deg2rad(degrees)
    q = h.c["critical_q"]/denominator
    dx, dy = q*np.cos(theta), q*np.sin(theta)
    block.diagonal = np.array([lateral("even", h.m, a+dx, b+dy)
                               for a, b in zip(x.flat, y.flat)]).reshape(h.shape)
    # Include two damped shapes so convergence need not resolve a
    # near-zero pair to relative machine precision.
    _, eig, _, residual = spectrum(block, 4)
    observed = eig[-2:][::-1]*denominator**2
    target = rates(pencil, degrees)
    return dict(degrees=degrees, denominator=denominator, observed=observed.tolist(),
                predicted=target.tolist(), eigen_residual=residual,
                absolute_error=float(np.max(abs(observed-target))))


def check(h, pencil, degrees):
    steps = [validate(h, pencil, degrees, d) for d in (1024, 2048, 4096)]
    # For even eigenvalue branches, scaled rates have O(shift²) truncation
    # until the tiny numerical pinning at zero shift becomes significant.
    medium, fine = (np.array(s["observed"]) for s in steps[-2:])
    limit = (4*fine-medium)/3
    return dict(degrees=degrees, steps=steps, extrapolated=limit.tolist(),
                extrapolation_error=float(np.max(abs(limit-rates(pencil, degrees)))))


def study(ratio, n, m):
    h = Rectangle(ratio, n, m)
    pencil, diagnostics = curvature(h)
    survey = directions(pencil)
    theta = survey["maxima_deg"][0]
    print(ratio, n, theta, survey["maximum"], flush=True)
    checks = [check(h, pencil, t) for t in (30., theta, 90.)]
    return dict(ratio=ratio, n=n, m=m, excess=h.row["excess"], critical_q=h.c["critical_q"],
                stationary_error=h.row["residual"], pencil=pencil.tolist(), **diagnostics,
                **survey, at_30=rates(pencil, 30.).tolist(), checks=checks)


def report():
    return dict(format="bressloff-curvature-v1", model_family="bressloff_orientation_hypercolumn",
                source_key="bressloff-2001", implementation_status="unequal triad phase diffusion",
                public_claim_level="conditional long-wave stability diagnostic",
                rights_status="generated summary metrics only", calibration_claim_allowed=False,
                source_url="https://doi.org/10.1098/rstb.2000.0769",
                kernel="finite", bias=.01, kind="even", time="decay time units",
                ratio="first amplitude divided by mean of second and third",
                excess="mu/mu_c - 1", angle="Cartesian wavevector from first wave, modulo 180 degrees",
                coefficient="growth rate divided by (shift magnitude / critical_q)^2",
                pencil_order=["cos^2", "cos sin", "sin^2"],
                check_scale="shift magnitude = critical_q / denominator",
                rows=[study(r, n, m) for r in (.25, .5) for n, m in ((17, 24), (19, 48))])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    path = cli.parse_args().out
    result = report()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(result, indent=2, allow_nan=False)+"\n").encode())
