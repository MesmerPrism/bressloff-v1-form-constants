"""Spatial phase averaging and conditional near-neutral spectrum at fixed cutoff."""
import argparse
from pathlib import Path

import numpy as np
from scipy.fft import fft2

import bressloff_translations as t


BASE, SOURCE = 198, 396
COPIES = (1, 2, 3, 6)
WIDTH = .045


def phase_mean(h, u, p, copies):
    """Average T_{-s} F_p(T_s u) and its action on two fixed derivatives."""
    if copies < 1:
        raise ValueError("A positive phase count is required")
    op = t.pad.Padded(h, p)
    f = np.zeros_like(u)
    d = [t.derivative(u, i) for i in t.AXES]
    j = [np.zeros_like(u) for _ in d]
    for i, k in np.ndindex(copies, copies):
        shift = 2*np.pi*np.array([i, k])/(copies*p)
        v = t.translate(u, shift)
        y, slope = t.b.response(op.lift(v), h.bias)
        f += t.translate(op.mu*op.native(y)-v, -shift)
        for out, direction in zip(j, d):
            action = op.derivative(t.translate(direction, shift), slope)
            out += t.translate(action, -shift)
        del y, slope
    return f/copies**2, [out/copies**2 for out in j]


def direction_singular(v):
    """Singular values of [D_1 v, D_2 v] with output in RMS units."""
    d = np.stack([t.derivative(v, i).ravel() for i in t.AXES])
    return np.linalg.svd(d, compute_uv=False)/np.sqrt(v.size)


def alias_majorant(q, r, width):
    """Uniform bound on the sum of exp(-width*|k+q*l|_1) for nonzero l."""
    if q <= 2*r or r < 0 or width <= 0:
        raise ValueError("Invalid bandwidth, sample count or strip width")
    one = 2*np.exp(-width*(q-r))/(-np.expm1(-width*q))
    return float(2*one+one*one)


def strip(u, width, bias):
    """Bound the complex response on a strip using the real field coefficients."""
    n = u.shape[0]
    if n % 2 == 0 or u.shape[1] != n or not np.isrealobj(u) or width <= 0 or abs(bias) >= 1:
        raise ValueError("Expected a real field on an odd grid, positive width and |bias| < 1")
    k = np.abs(np.rint(np.fft.fftfreq(n)*n))
    length = k[:, None]+k[None, :]
    c = np.abs(fft2(u, axes=t.AXES, norm="forward"))
    l1 = float(c.sum(axis=t.AXES).max())
    imaginary = float((c*np.sinh(width*length)[:, :, None]).sum(axis=t.AXES).max())
    if not imaginary < np.pi/2:
        raise ValueError("Cannot exclude a pole on this strip")
    response = (max(1., np.tan(imaginary))+abs(bias))/(1-bias*bias)
    return dict(width=width, l1=l1, imaginary=imaginary, response=float(response))


def rms(v):
    return float(np.linalg.norm(v)/np.sqrt(v.size))


def galerkin(h, u, q, force):
    """Estimate a two-sided spectral window for the exact spatial projection.

    These are floating-point evaluations of analytic inequalities, without
    directed rounding. The wider window assumes a bound on the true F_q.
    """
    r = h.n//2
    op = t.pad.Padded(h, q)
    k_norm = float(op.mu*(np.linalg.norm(h.local, 2)+abs(h.diag).max()))
    analytic = strip(u, WIDTH, h.bias)
    singular = direction_singular(u)
    residual_derivative = direction_singular(force)[0]
    slope_ratio = np.cosh(analytic["l1"]+np.arctanh(abs(h.bias)))
    residual = rms(force)
    assumptions = dict(l1_max=2.1, imaginary_max=1.4, gain_kernel_max=1.2,
                       sigma_min=.25, force_rms_max=1.e-12)
    if not (analytic["l1"] < assumptions["l1_max"] and
            analytic["imaginary"] < assumptions["imaginary_max"] and
            k_norm < assumptions["gain_kernel_max"] and singular[1] > assumptions["sigma_min"] and
            residual < assumptions["force_rms_max"] and np.max(abs(h.local-h.local.T)) < 1.e-14):
        raise ArithmeticError("The fixed-field numerical checks do not support the stated assumptions")
    majorant = alias_majorant(q, r, WIDTH)
    tail = h.n*k_norm*analytic["response"]*majorant
    # The unrounded conditional inequality uses the stated conservative caps.
    response_cap = (np.tan(assumptions["imaginary_max"])+abs(h.bias))/(1-h.bias*h.bias)
    tail_cap = h.n*assumptions["gain_kernel_max"]*response_cap*majorant
    scale_cap = np.cosh(assumptions["l1_max"]+np.arctanh(abs(h.bias)))
    estimate = slope_ratio*(residual_derivative+np.sqrt(2)*r*tail)/singular[1]
    conditional = (scale_cap*np.sqrt(2)*r*(assumptions["force_rms_max"]+tail_cap)
                   /assumptions["sigma_min"])
    return dict(q=q, strip=analytic, gain_kernel_norm_bound=k_norm,
                derivative_singular_values=singular.tolist(), force_rms=residual,
                force_derivative_norm=float(residual_derivative), slope_scale_ratio=float(slope_ratio),
                quadrature_rms=float(tail), estimate_radius=float(estimate),
                assumptions=assumptions, conditional_quadrature_rms=float(tail_cap),
                conditional_radius=float(conditional), minimum_eigenvalue_count=2)


def measure(h, u, copies):
    q = BASE*copies
    f, j = phase_mean(h, u, BASE, copies)
    op = t.pad.Padded(h, q)
    d = [t.derivative(u, i) for i in t.AXES]
    # The dense check uses chunked orientation batches and direct q-grid FFTs.
    g, weighted = t.sample(op, u, d)
    direct = op.mu*h.apply(g)-u
    actions = [op.mu*h.apply(w)-v for w, v in zip(weighted, d)]
    force_error = rms(f-direct)
    jacobian_error = max(rms(x-y) for x, y in zip(j, actions))
    if not max(force_error, jacobian_error) < 1.e-13:
        raise ArithmeticError("Phase average disagrees with direct quadrature")
    generator_relative = max(rms(x)/rms(v) for x, v in zip(j, d))
    row = dict(phases_per_axis=copies, q=q, force_error=force_error,
               jacobian_error=jacobian_error, mean_force_rms=rms(f),
               generator_relative=generator_relative, direct_force_rms=rms(direct))
    return row, direct


def check_center(u):
    if not np.array_equal(u, np.roll(u[::-1, ::-1], (1, 1), axis=t.AXES)):
        raise ValueError("The fixed center must be exactly inversion-even")


def existence(data, gap=.001, radius=1.e-8):
    """Conditional Newton map on the inversion-even subspace, in RMS norm."""
    if not (gap > 0. and radius > 0.):
        raise ValueError("Gap and ball radius must be positive")
    bounds = data["galerkin"]
    caps = bounds["assumptions"]
    n, m, bias = data["n"], data["m"], abs(data["bias"])
    residual = caps["force_rms_max"]+bounds["conditional_quadrature_rms"]
    inverse = np.cosh(caps["l1_max"]+np.arctanh(bias))/gap
    lipschitz = caps["gain_kernel_max"]*n*np.sqrt(m)*4/(3*np.sqrt(3)*(1-bias*bias))
    contraction = inverse*lipschitz*radius
    image = inverse*(residual+.5*lipschitz*radius**2)
    remaining = caps["sigma_min"]-np.sqrt(2)*(n//2)*radius
    sufficient = contraction < 1 and image <= radius and remaining > 0
    measured = t.reference()[data["fixed_source_p"]]["even"]["rate"]
    return dict(subspace="joint spatial inversion even", assumed_gap=gap, gap_certified=False,
                sampled_even_rate=measured, residual_cap=float(residual), inverse_cap=float(inverse),
                jacobian_lipschitz=float(lipschitz), rms_radius=radius, image_radius=float(image),
                contraction=float(contraction), solution_sigma_min=float(remaining),
                sufficient_if_assumptions_hold=bool(sufficient))


def study(path):
    h = t.b.Hexagon("even", t.N, t.M)
    u = t.load_state(path, SOURCE)
    op = t.pad.Padded(h, SOURCE)
    if u.shape != h.mode.shape or not np.isfinite(u).all():
        raise ValueError("Invalid reference field")
    check_center(u)
    residual = dict(residual=float(abs(op.mu*h.apply(t.sample(op, u)[0])-u).max()))
    residual.update(t.validate(h, u, residual, t.reference()[SOURCE]))
    rows = []
    for copies in COPIES:
        row, force = measure(h, u, copies)
        print(row, flush=True)
        rows.append(row)
    result = galerkin(h, u, rows[-1]["q"], force)
    data = dict(format="bressloff-neutrality-v1", model_family="bressloff_orientation_hypercolumn",
                source_key="bressloff-2001", source_url="https://doi.org/10.1098/rstb.2000.0769",
                implementation_status="spatial phase averaging and conditional Galerkin spectral window",
                public_claim_level="conditional numerical diagnostic", calibration_claim_allowed=False,
                rights_status="generated summary metrics only", n=t.N, m=t.M, kind="even",
                bias=h.bias, kernel="finite", cell_degrees=120, excess=.10,
                fixed_source_p=SOURCE, reference="bressloff-oversample-stability-v1",
                name="restart", base_samples=BASE, field=residual, averages=rows, galerkin=result,
                roundoff_certified=False, exact_stationary_solution_certified=False)
    data["existence"] = existence(data)
    return data


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--states", required=True, type=Path, help="Restart directory or ZIP")
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    t.write(args.out, study(args.states))
