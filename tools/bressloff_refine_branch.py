"""Odd hexagonal onset for a centered, continuous hypercolumn field."""
import json
import os

for _name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
from scipy.optimize import minimize_scalar


ROOTS = [(1, 0), (0, 1), (-1, -1)]
STARS = ROOTS + [(-x, -y) for x, y in ROOTS]
C3 = -1/3
C5 = 2/15


def kernel_builder(m, wide, beta):
    """Rust planform spectral kernel in orientation collocation coordinates."""
    phi = np.pi*np.arange(m)/m
    modes = np.fft.fftfreq(m)*m
    weights = (np.exp(-2*(modes*np.radians(20))**2)
               - np.exp(-2*(modes*np.radians(60))**2))
    local = np.fft.ifft(weights).real[(np.arange(m)[:, None]-np.arange(m)) % m]

    def kernel(q, i, j):
        x = q*((i-.5*j)*np.cos(phi)+np.sqrt(.75)*j*np.sin(phi))
        return local + np.diag(.5*beta*(np.exp(-.5*x*x)-np.exp(-.5*(wide*x)**2)))
    return phi, kernel


def blocks(m, wide, beta):
    if m % 6 or m < 12:
        raise ValueError("Use at least twelve axial samples in multiples of six")
    phi, kernel = kernel_builder(m, wide, beta)
    peak = minimize_scalar(lambda q: -np.linalg.eigvalsh(kernel(q, 1, 0))[-1],
                           bounds=(.05, 3.5), method="bounded", options={"xatol": 1e-10})
    q, gain = float(peak.x), float(-1/peak.fun)
    vectors = []
    resolvents = {}
    gap = np.inf
    for i in range(-3, 4):
        for j in range(-3, 4):
            if max(abs(i), abs(j), abs(i-j)) > 3:
                continue
            k, u = np.linalg.eigh(gain*kernel(q, i, j))
            if (i, j) in STARS:
                if abs(k[-1]-1) > 1e-9:
                    raise ValueError("Critical shell lost rotational symmetry")
                if (i, j) in ROOTS:
                    angle = ROOTS.index((i, j))*2*np.pi/3
                    v = u[:, -1]*np.sqrt(m)
                    v *= np.sign(v @ np.sin(2*(phi-angle)))
                    if v @ np.sin(2*(phi-angle))/m < .55:
                        raise ValueError("Critical mode is not odd")
                    vectors.append((ROOTS.index((i, j)), v))
                k[-1] = 0.  # remove the critical component of the stable solve
            gap = min(gap, 1-k[-1], 1-k[-2])
            resolvents[i, j] = (u*(k/(1-k))) @ u.T
    if gap < 1e-7:
        raise ValueError("Stable complement is not separated from onset")
    return q, gain, float(gap), np.stack([v for _, v in sorted(vectors)]), resolvents


def phase_terms(vectors, resolvents, theta, grid=16):
    """Apply the cubic stable resolvent and evaluate projected fifth-order drift."""
    if grid < 12:
        raise ValueError("Need a dealiased spatial grid")
    a = 2*np.pi*np.arange(grid)/grid
    angles = np.stack(np.broadcast_arrays(a[:, None], a[None, :], -a[:, None]-a[None, :]))
    u = np.einsum("ijk,il->jkl", 2*np.cos(angles+theta), vectors)
    forcing = np.fft.fft2(C3*u**3, axes=(0, 1))
    slaved = np.zeros_like(forcing)
    for index, operator in resolvents.items():
        slaved[index] = operator @ forcing[index]
    correction = np.fft.ifft2(slaved, axes=(0, 1)).real
    projection = np.exp(-1j*(angles[0]+theta))[:, :, None]*vectors[0]

    def project(x):
        return np.mean(projection*x)

    direct = project(C5*u**5)
    mediated = project(3*C3*u**2*correction)
    # Directly sample the full centered nonlinearity. The normalized connection
    # block is self-adjoint and has eigenvalue 1 under this projection.
    finite = []
    for r in [.004, .002, .001]:
        state = r*u + r**3*correction
        drift = project(np.tanh(state)-state)
        finite.append({"amplitude": r, "eta_estimate": float(-drift.imag/r**5)})
    return project(C3*u**3), direct, mediated, finite


def onset(m=36, wide=1.5, beta=.35, grid=16):
    q, gain, gap, v, resolvents = blocks(m, wide, beta)
    g0 = float(np.mean(v[0]**4))
    g = float(np.mean((v[0]*v[1])**2))
    zero, tri, test = [phase_terms(v, resolvents, t, grid) for t in (0., np.pi/2, np.pi/12)]
    if max(abs(t[0]+g0+4*g) for t in (zero, tri, test)) > 1e-9:
        raise ArithmeticError("Cubic overlap and direct projection disagree")
    direct = float((zero[1]-tri[1]).real/2)
    mediated = float((zero[2]-tri[2]).real/2)
    eta = direct+mediated
    overlap = float(30*np.mean(np.prod(v, axis=0)**2))
    if abs(direct-C5*overlap) > 1e-9 or abs(eta+(test[1]+test[2]).imag) > 1e-8:
        raise ArithmeticError("Resonance checks disagree")
    return {"orientation_count": m, "torus_side": grid, "lateral_width": wide, "beta": beta,
            "q": q, "onset_gain": gain, "minimum_gap_through_cubic_shell": gap,
            "gamma0": g0, "gamma_hex": g, "cubic_gap": 2*g-g0,
            "eta_direct": direct, "eta_mediated": mediated, "eta": eta,
            "eta_zero_at_c5": -mediated/overlap, "finite_amplitude": test[3],
            "conditional_selection": "roll" if 2*g > g0 else
                                     "triangle" if eta < 0 else "zero_hexagon"}


def relax(m=24, grid=13, radius=.002, wide=1.5, beta=.35, saturation=0.):
    """Solve the nonlinear complementary equation without a polynomial expansion."""
    if grid % 2 == 0 or grid < 9 or saturation < 0:
        raise ValueError("Use odd spatial grids of at least nine and nonnegative saturation")

    def response(x):
        if saturation == 0.:
            return np.tanh(x)
        return np.tanh(x/(1+saturation*x**4)**.25)

    q, gain, _, v, _ = blocks(m, wide, beta)
    _, kernel = kernel_builder(m, wide, beta)
    indices = np.rint(np.fft.fftfreq(grid)*grid).astype(int)
    operators = np.empty((grid, grid, m, m))
    for i in indices:
        for j in indices:
            k = gain*kernel(q, i, j)
            if (i, j) in STARS:
                root = v[STARS.index((i, j)) % 3]
                k -= np.outer(root, root)/m
            operators[i, j] = k
    norm = float(np.max(np.abs(np.linalg.eigvalsh(operators))))
    if norm >= 1.:
        raise ArithmeticError("The fixed-point map is not contractive")
    theta = np.pi/12
    x, y = np.meshgrid(np.arange(grid)*2*np.pi/grid, np.arange(grid)*2*np.pi/grid,
                       indexing="ij")
    fundamental = sum(2*radius*np.cos(t+theta)[:, :, None]*u
                      for t, u in zip((x, y, -x-y), v))
    state = fundamental.copy()
    for iteration in range(1, 2001):
        coeff = np.fft.fft2(response(state), axes=(0, 1))
        rhs = np.einsum("xyij,xyj->xyi", operators, coeff)
        new = fundamental+np.fft.ifft2(rhs, axes=(0, 1)).real
        residual = float(np.max(abs(new-state)))
        state = new
        if residual < 1e-14:
            break
    else:
        raise ArithmeticError("Complement relaxation did not converge")
    projected = np.mean((response(state)-state)*v[0]*np.exp(-1j*(x+theta))[:, :, None])
    return {"orientation_count": m, "torus_side": grid, "amplitude": radius,
            "iterations": iteration, "residual": residual, "contraction_bound": norm,
            "eta_estimate": float(-projected.imag/radius**5)}


def survey():
    rows = [onset(m) for m in (12, 24, 36, 48, 72)]
    # Stress test, chosen to change the quintic sign while preserving c1 and c3.
    # The new response is odd, smooth and monotone, with derivative <= 1.
    saturation = 100.
    c5 = C5-saturation/4
    eta = rows[-1]["eta_mediated"]+c5/C5*rows[-1]["eta_direct"]
    return {"normalization": "unit RMS critical eigenvectors, linear decay 1",
            "response": "tanh, centered and slope normalized",
            "primary_paper_coefficient": None,
            "refinements": rows,
            "alternative_kernel": onset(48, 3., .4),
            "nonlinear_relaxation": [relax(radius=r) for r in (.004, .002, .001)],
            "sensitivity_only": {
                "response": "tanh(x / (1 + 100 x^4)^(1/4))",
                "cubic_coefficient": C3, "quintic_coefficient": c5, "eta": eta,
                "conditional_selection": "triangle" if eta < 0 else "zero_hexagon",
                "nonlinear_relaxation": relax(radius=.001, saturation=saturation)}}


if __name__ == "__main__":
    print(json.dumps(survey(), indent=2, allow_nan=False))
