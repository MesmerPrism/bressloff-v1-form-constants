"""Independent Nicks amplitude, field and localized-control experiments.

Run from repository root with Python, SciPy and NumPy. See docs/NICKS_VALIDATION.md.
Outputs contain numeric diagnostics only. A null value never signifies agreement.
"""
from __future__ import annotations

import argparse
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

import nicks_localized as loc


def derivatives(h, beta):
    """Use the lower positive sigmoid steepness giving the critical slope."""
    if h == 0:
        mu = 4*beta
    else:
        def slope(mu):
            return mu / (4*math.cosh(mu*h/2)**2)
        peak = brentq(lambda z: z*math.tanh(z/2)-1, 0, 4)
        mu = brentq(lambda x: slope(x)-beta, 0, peak/abs(h))
    f = 1/(1+math.exp(mu*h))
    return mu*beta*(1-2*f)/2, mu**2*beta*(1-6*f+6*f*f)/6


@lru_cache(maxsize=None)
def static_coefficients(h, v):
    """Appendix B for the balanced 2D kernel. v is v2/k0."""
    k0 = loc.peak_k(0.5)
    beta = 1/loc.symbol(k0, 0.5)
    b2, b3 = derivatives(h, beta)
    kx = k0*(1-v)
    ky = math.sqrt(max(0, k0*k0-kx*kx))

    def eliminated(k):
        w = loc.symbol(k, 0.5)
        if b2 == 0:
            return 0
        if abs(1-beta*w) < 1e-10:
            raise ZeroDivisionError
        return b2*b2*w/(1-beta*w)

    try:
        a = -2*eliminated(2*k0)-3*b3
        b = -4*(eliminated(2*kx)+eliminated(2*ky))-6*b3
    except ZeroDivisionError:
        return None
    return beta, a, b


def stationary(delta, gamma, coeff):
    """Solve (4.17), then evaluate both eigenvalues of (4.20)."""
    beta, a, b = coeff
    f = gamma*beta/2

    def branch(x, y):
        slope = (delta-3*a*x*x-b*y*y)/beta
        other = (delta-3*a*y*y-b*x*x)/beta
        cross = (f-2*b*x*y)/beta
        peak = (slope+other)/2 + math.hypot((slope-other)/2, cross)
        residual = max(abs((delta-a*x*x-b*y*y)*x+f*y),
                       abs((delta-a*y*y-b*x*x)*y+f*x))/beta
        return dict(rho_a=x, signed_rho_b=y, max_eigenvalue=peak, residual=residual)

    rect = obl = None
    if abs(a+b) > 1e-12 and (delta+f)/(a+b) > 0:
        radius = math.sqrt((delta+f)/(a+b))
        rect = branch(radius, radius)
    if abs(a) > 1e-12 and abs(b-a) > 1e-12:
        total = delta/a
        product = f/(b-a)
        if total > 2*abs(product):
            x = math.sqrt(0.5*(total+math.sqrt(total**2-4*product**2)))
            obl = branch(x, product/x)
    return dict(rectangle=rect, oblique=obl, zero_max_eigenvalue=(delta+abs(f))/beta)


def existence_map(h, delta):
    """Bit masks separate existence (1,2) from strict radial stability (4,8)."""
    v_grid = [i/100 for i in range(1, 200)]
    gamma_grid = [i/20 for i in range(-40, 41)]
    rows = []
    peak = 0
    for v in v_grid:
        coeff = static_coefficients(h, v)
        if coeff is None:
            rows.append(None)
            continue
        masks = []
        for g in gamma_grid:
            sol = stationary(delta, g, coeff)
            bits = 0
            for index, key in enumerate(("rectangle", "oblique")):
                if sol[key] is not None:
                    bits |= 1 << index
                    if sol[key]["max_eigenvalue"] < -1e-9:
                        bits |= 4 << index
                    peak = max(peak, sol[key]["residual"])
            masks.append(bits)
        rows.append(masks)
    return dict(h=h, epsilon2_delta=delta, v2_over_k0=v_grid, gamma=gamma_grid, masks=rows,
                unresolved_rows=rows.count(None), maximum_residual=peak)


def bifurcation_diagram():
    coeff = static_coefficients(0.15, 0.75)
    beta, a, b = coeff
    return dict(h=0.15, v2_over_k0=0.75, beta_c=beta, phi1=a, phi4=b,
                panel_a=dict(fixed_gamma=1, zero_crossing=-beta/2,
                             exchange_delta=beta*a/(b-a),
                             rows=[dict(delta=d/100, **stationary(d/100, 1, coeff))
                                   for d in range(-40, 101)]),
                panel_b=dict(fixed_delta=0.3, exchange_gamma=(b-a)*0.3/(beta*a),
                             rows=[dict(gamma=g/100, **stationary(0.3, g/100, coeff))
                                   for g in range(201)]))


def dynamic_coefficients(h):
    # Figure 9 uses the one-dimensional kernel, with tau=1 and omega_c=2.
    beta, g, omega = 3.0, 5.0, 2.0
    b2, b3 = derivatives(h, beta)
    w2 = 2*(1/3-1/9)  # 2*k0 at sigma=1/2
    z1 = b2*w2/(2j*omega + 1 - beta*w2 + g/(1+2j*omega))
    z4 = 2*b2*w2/(1-beta*w2+g)
    return -2*b2*z1-3*b3, -2*b2*z4-6*b3


def dynamic_branches(h):
    """Continue relative equilibria in normalized squared amplitude imbalance.

    Check every solution against complex equations 4.23 and 4.24. Remove the
    free difference phase when testing stability, retaining its angular speed.
    """
    w = 2/3
    q = 1/2
    lam = w*0.3+3*(-16/27)*0.1**2/2
    phi, c = dynamic_coefficients(h)
    a, b = phi.real, phi.imag

    def rates(y, gamma):
        x, z, psi = y
        coupling = 0.5*gamma*complex(math.cos(psi), -math.sin(psi))
        da = (1-1j*q)*((lam-w*(phi*x*x+c*z*z))*x + coupling*z)/2
        db = (1+1j*q)*((lam-w*(phi.conjugate()*z*z+c*x*x))*z + coupling*x)/2
        return np.array([da.real, db.real, da.imag/x+db.imag/z, da.imag/x-db.imag/z])

    def point(x, z, psi, gamma):
        y = np.array([x, z, psi])
        r = rates(y, gamma)
        eps = 1e-6
        jac = np.column_stack([(rates(y+d, gamma)-rates(y-d, gamma))[:3]/(2*eps)
                               for d in np.eye(3)*eps])
        eig = np.linalg.eigvals(jac)
        return dict(gamma=gamma, rho_a=x, rho_b=z, phase_sum=psi,
                    phase_difference_rate=float(r[3]),
                    max_real_eigenvalue=float(eig.real.max()),
                    reduced_residual=float(abs(r[:3]).max()))

    standing = []
    for i in range(-100, 101):
        gamma = i/100
        for sign in (-1, 1):
            squared = (lam+0.5*sign*gamma)/(w*(a+c+q*b))
            if squared > 0:
                radius = math.sqrt(squared)
                standing.append(point(radius, radius, 0 if sign==1 else math.pi, gamma))

    travelling = []
    for i in range(-99, 100):
        if i == 0:
            continue
        t = i/100
        total = lam/(w*(a+q*b*(1+t*t)/2))
        if total <= 0:
            continue
        x, z = math.sqrt(total*(1+t)/2), math.sqrt(total*(1-t)/2)
        drive = 2*w*x*z*complex(c-a, -b*t)
        for sign in (-1, 1):
            psi = math.atan2(sign*drive.imag, sign*drive.real)
            travelling.append(point(x, z, psi, sign*abs(drive)))

    return dict(h=h, phi1_re=a, phi1_im=b, phi4=c, critical_gamma=lam*abs(c-a)/(a+q*b/2),
                standing=standing, travelling=travelling,
                max_reduced_residual=max(r["reduced_residual"] for r in standing+travelling),
                **{"lambda":lam})


def amplitude_report():
    return dict(
        figures5_and_6=dict(
            legend="Rows index v2/k0 and columns index gamma. Bits 1 and 2 mark rectangle and oblique existence. Bits 4 and 8 mark strict stability to uniform amplitude perturbations. Null rows indicate singular sidebands. Figure 6 uses the h=0.15 panel.",
            panels=[existence_map(h, -0.3 if h==0.5 else 0.3) for h in (0, 0.15, 0.3, 0.5)]),
        figure7=bifurcation_diagram(),
        figure9=[dynamic_branches(h) for h in (0, 0.05)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--section", choices=("all", "amplitude", "field", "localized"), default="all")
    args = parser.parse_args()
    report = dict(format="nicks-independent-validation-v1",
                  model_family=[], source_key=[],
                  implementation_status="numeric diagnostics", calibration_claim_allowed=False,
                  rights_status="generated numerical data only",
                  public_claim_level="equation-based comparison")
    if args.section != "localized":
        model = dict(model_family="spatial_forcing_orthogonal_response", source_key="nicks-et-al-2021",
                     implementation_status="numeric diagnostics", calibration_claim_allowed=False,
                     rights_status="generated numerical data only",
                     public_claim_level="equation-based comparison")
        if args.section in ("amplitude", "all"):
            model.update(amplitude_report())
        if args.section in ("field", "all"):
            model["figure10"] = loc.field_report()
        report["nicks"] = model
    if args.section in ("localized", "all"):
        report["localized"] = loc.localized_report()
    for section in ("nicks", "localized"):
        if section in report:
            for key in ("model_family", "source_key"):
                report[key].append(report[section][key])
    payload = json.dumps(report, allow_nan=False, separators=(",",":"))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload+"\n", encoding="utf-8")
    else:
        print(payload)


if __name__ == "__main__":
    main()
