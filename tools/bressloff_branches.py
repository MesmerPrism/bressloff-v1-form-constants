"""First-order dispersion sweeps and finite-difference tests of odd hexagons."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import ive


ROOT = Path(__file__).resolve().parents[1]


def thresholds(q, inhibition, spread=0.):
    """Figures 16–18. Widths 1,3. Spread is the half-width in radians."""
    x = q**2 / 4.
    w0 = (ive(0, x) - inhibition*ive(0, 9*x))/2
    w2 = (ive(2, x) - inhibition*ive(2, 9*x))*np.sinc(4*spread/np.pi)/2
    return tuple(1/(1+0.4*w) for w in (w0+w2, w0-w2, w0))


def odd_spectrum(g0, g, eta, triangle, radius):
    """Real Jacobian of a resonant truncation of the odd hexagonal normal form.

    This is deliberately independent of the Rust sign switch. The remaining
    quartic and quintic coefficients are set to zero for this control.
    """
    lam = (g0+4*g)*radius**2 + (1 if triangle else -1)*eta*radius**4

    def field(point):
        z = point[:3]+1j*point[3:]
        a, b = np.roll(z, 1), np.roll(z, -1)
        q = lam - g0*abs(z)**2 - 2*g*(abs(a)**2+abs(b)**2)
        dz = z*q + eta*np.conj(z*(a*b)**2)
        return np.r_[dz.real, dz.imag]

    state = np.array([0., 0., 0., 1., 1., 1.] if triangle else [1., 1., 1., 0., 0., 0.])*radius
    if np.max(np.abs(field(state))) > 1e-12:
        raise ArithmeticError("The chosen branch is not stationary")
    step = radius*1e-5
    jac = np.column_stack([(field(state+h)-field(state-h))/(2*step)
                           for h in step*np.eye(6)])
    if not np.allclose(jac, jac.T, atol=1e-10):
        raise ArithmeticError("Asymmetric derivative of gradient truncation")
    return np.linalg.eigvalsh(jac)


def analyze(data):
    q = np.arange(0., 5.0001, .001)
    rows = []
    for strength in [0., .1, 1/9, .12, .25, .5, .75, 1., 1.25, 1.5]:
        curves = thresholds(q, strength)
        rows.append({"A_lat": strength,
                     "critical_q": [float(q[c.argmin()]) for c in curves],
                     "minimum_mu": [float(c.min()) for c in curves]})
    errors = {}
    for run in data["runs"]:
        key = run["preset"]["id"]
        if key in ("fig16_odd", "fig17_even"):
            points = np.asarray(run["curve_metrics"]["points"])
            curves = thresholds(points[:, 0], 1., np.pi/3 if key == "fig17_even" else 0.)
            errors[key] = float(np.max(abs(np.column_stack(curves[:2])-points[:, 1:])))
    if len(errors) != 2 or max(errors.values()) > 1e-9:
        raise ValueError(f"Check the marginal curves and report version: {errors}")

    stability = {r["id"]: r for r in data["stability_reports"]}
    even = stability["fig38_even_hex_bifurcation"]
    odd = stability["fig40_odd_hex_bifurcation"]
    g0, g = odd["gamma0"], odd["gamma_hex"]
    cases = []
    for radius in [.1, .05]:
        for eta in [-.1, 0., .1]:
            for triangle in [False, True]:
                values = odd_spectrum(g0, g, eta, triangle, radius)
                expected = 6*eta*radius**4*(1 if triangle else -1)
                if min(abs(values-expected)) > 1e-9:
                    raise ArithmeticError("The collective phase mode failed its spectral check")
                cases.append({"radius": radius, "eta": eta,
                              "pattern": "triangle" if triangle else "zero_hexagon",
                              "collective_phase_eigenvalue": expected,
                              "unstable_modes": int((values > 1e-9).sum()),
                              "neutral_modes": int((abs(values) < 1e-9).sum()),
                              "eigenvalues": values.tolist()})
    return {"model_family": "bressloff_orientation_hypercolumn",
            "source_key": "bressloff-2001",
            "implementation_status": "independent numerical controls",
            "public_claim_level": "conditional near onset", "calibration_claim_allowed": False,
            "rights_status": "generated numerical results only",
            "fig16a_17_max_abs_diff_vs_rust": errors,
            "fig16b_18_columns": ["even", "odd", "bulk"],
            "fig16b_18": rows,
            "fig38_two_gamma_hex_minus_gamma0": 2*even["gamma_hex"]-even["gamma0"],
            "fig38_relative_gamma_hex_change_to_degeneracy": even["gamma0"]/(2*even["gamma_hex"])-1,
            "fig40_two_gamma_hex_minus_gamma0": 2*g-g0,
            "fig40_relative_gamma_hex_change_to_degeneracy": g0/(2*g)-1,
            "fig40_conditional_checks": cases}


def compare_stability(doc):
    """Assess two additional source panels without writing coordinates."""
    def path(lines, x0, dx, y0, dy, offset=0.):
        if not lines or any(item[0] != "l" for item in lines) or any(
                left[2] != right[1] for left, right in zip(lines, lines[1:])):
            raise ValueError("Check stability panel registration")
        x, y = np.array([lines[0][1]]+[line[2] for line in lines]).T
        if np.any(np.diff(x) <= 0):
            raise ValueError("Unexpected stability axis ordering")
        return (x-x0)/dx, offset+(y0-y)/dy

    def stats(x, y):
        return {"rms": float(np.mean((x-y)**2)**.5), "max_abs": float(np.max(abs(x-y))),
                "count": len(x)}

    a = doc[12].get_drawings()[38]["items"]
    b = doc[13].get_drawings()
    bulk = b[18]["items"]+b[19]["items"]
    if len(a) != 57 or len(bulk) != 60:
        raise ValueError("Unexpected stability panel layout")
    q = np.arange(0., 5.0001, .001)
    weights = np.linspace(.11, .99, 89)
    # Precompute both Gaussian spectra before the inhibition scan.
    x = q**2 / 4.
    result = {}
    for i, lines in enumerate((a[:28], a[28:])):
        strength, measured = path(lines, 101.94, 177.84, 333.799, 102.9)
        if strength[0] > weights[0] or strength[-1] < weights[-1]:
            raise ValueError("Unexpected 16b range")
        sign = 1 if i == 0 else -1
        narrow = ive(0, x)+sign*ive(2, x)
        broad = ive(0, 9*x)+sign*ive(2, 9*x)
        predicted = q[np.argmax(narrow[None, :] - weights[:, None]*broad[None, :], axis=1)]
        result[("fig16b_even_q", "fig16b_odd_q")[i]] = stats(
            predicted, np.interp(weights, strength, measured))
    k, y = path(bulk, 70.21, 39.25, 182.22, 1065.8, .9)
    samples = np.linspace(.025, 4.925, 197)
    if k[0] > samples[0] or k[-1] < samples[-1]:
        raise ValueError("Unexpected 18 range")
    result["fig18_bulk_mu"] = stats(thresholds(samples, 1.)[2], np.interp(samples, k, y))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", action="store_true", help="Compare Figs. 16b and 18 locally")
    args = parser.parse_args()
    result = analyze(json.loads((ROOT / "reports/paper-calibration.json").read_bytes()))
    if args.reference:
        import fitz
        from stability_targets import SOURCE
        with fitz.open(SOURCE) as doc:
            result["reference_residuals"] = compare_stability(doc)
    print(json.dumps(result, indent=2, allow_nan=False))
