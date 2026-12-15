"""Source-convention check of the Bressloff fixed-lattice amplitude equations."""
import argparse
from functools import lru_cache
from itertools import permutations
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import ive, roots_legendre


ROOT = Path(__file__).resolve().parents[1]
PANELS = ROOT / "private/figure-targets/stability-v1.json"
KERNELS = ("finite", "wrapped", "preset")
PARITY = ("even", "odd")


@lru_cache(maxsize=None)
def local(kind, n):
    """Eqs. 14-15 with axial measure dphi/pi, or periodic Gaussian control."""
    m = np.arange(n+1)
    if kind == "finite":
        x, weights = roots_legendre(256)
        phi = np.pi*.5*x
        def coeff(deg):
            s = np.radians(deg)
            density = np.exp(-.5*(phi/s)**2)/(np.sqrt(2*np.pi)*s)
            return np.cos(2*m[:, None]*phi) @ (density*weights/2.)
    elif kind in ("wrapped", "preset"):
        def coeff(deg):
            return np.exp(-2*(m*np.radians(deg))**2)
    else:
        raise ValueError("Unknown kernel")
    return coeff(20.)-coeff(60.)


def lateral(q, n, parity, kind, derivative=False):
    """Gaussian transform from Eqs. 35-36, optionally differentiated in q."""
    m = np.arange(2*n+1)
    broad = 1.5 if kind == "preset" else 3.
    spread = np.sinc(2*m/3.) if parity == "even" else 1.

    def radial(width):
        x = (width*q)**2/4.
        if derivative:
            return (.5*(ive(m-1, x)+ive(m+1, x))-ive(m, x))*width**2*q/2.
        return ive(m, x)
    return .5*(-1.)**m*spread*(radial(1.)-radial(broad))


def basis_block(w, parity):
    """Orthonormal constant, sqrt(2) cosines or sqrt(2) sines."""
    m = np.arange(len(w)//2+1)
    a = w[abs(m[:, None]-m)]
    b = w[m[:, None]+m]
    if parity == "odd":
        return (a-b)[1:, 1:]
    matrix = a+b
    matrix[0, :] /= np.sqrt(2.)
    matrix[:, 0] /= np.sqrt(2.)
    return matrix


def peak(parity, kind, n, beta, sector):
    """Largest eigenvalue in one reflection sector at its stationary point."""
    start = int(sector == "odd")
    diag = np.diag(local(kind, n)[start:])

    def eig(q):
        return np.linalg.eigh(diag+beta*basis_block(lateral(q, n, parity, kind), sector))

    def slope(q):
        u = eig(q)[1][:, -1]
        return u @ basis_block(lateral(q, n, parity, kind, True), sector) @ u

    q = brentq(slope, .05, 2.4 if kind != "preset" else 3.5, xtol=2.e-13)
    values, vectors = eig(q)
    v = np.r_[np.zeros(start), vectors[:, -1]]
    v[0] /= np.sqrt(2.)
    return q, float(values[-1]), v/v[1]


def sample(c, parity, angles, phi):
    modes = 2*np.arange(len(c))
    arg = (phi[:, None]-np.asarray(angles)[None, :])[:, :, None]*modes
    return (np.cos(arg) if parity == "even" else np.sin(arg)) @ c


def moments(c, parity):
    """Trapezoid rule exact for the retained trigonometric products."""
    phi = np.pi*np.arange(8*len(c))/(8*len(c))
    a, b, d, s = sample(c, parity, [0., 2*np.pi/3., -2*np.pi/3., np.pi/2.], phi).T
    g0 = float(np.mean(a**4))
    gh = float(np.mean((a*b)**2))
    gs = float(np.mean((a*s)**2))
    return dict(gamma0=g0, gamma_hex=gh, gamma_square=gs, hex_gap=2*gh-g0,
                square_gap=2*gs-g0, quadratic=float(np.mean(a*b*d)))


def weak(parity, kind):
    """Differentiate the actual overlap at zero lateral strength."""
    n = 32
    sign = 1 if parity == "even" else -1
    w = local(kind, n)

    def slope(q):
        a = lateral(q, n, parity, kind, True)
        return a[0]+sign*a[2]

    qc = brentq(slope, .05, 3.)
    a = lateral(qc, n, parity, kind)
    c = np.zeros(n+1)
    c[0] = a[1]/(w[1]-w[0]) if sign == 1 else 0.
    c[2:] = (a[1:n]+sign*a[3:n+2])/(w[1]-w[2:])
    center = np.eye(n+1)[1]
    h = 1.e-5
    lower, upper = [moments(center+t*c, parity) for t in (-h, h)]
    return dict(parity=parity, kernel=kind, first_order_q=qc, u3=float(c[3]),
                predicted_slope=float(-sign*c[3]),
                numerical_slope=(upper["hex_gap"]-lower["hex_gap"])/(2*h),
                predicted_quadratic_slope=float(.75*(c[2]-c[0])) if sign == 1 else 0.,
                numerical_quadratic_slope=(upper["quadratic"]-lower["quadratic"])/(2*h))


def solve(parity, kind, n, ratio=None):
    """Full Eq. 26 on 2n+1 angular modes, with unit fundamental amplitude."""
    w = local(kind, n)
    if ratio is None:
        ratio = .35/w[1] if kind == "preset" else .4
    beta = float(ratio*w[1])
    q, top, c = peak(parity, kind, n, beta, parity)
    other = peak(parity, kind, n, beta, "odd" if parity == "even" else "even")
    return dict(parity=parity, kernel=kind, n=n, q=q, peak=top, beta=beta,
                beta_over_w1=float(ratio), w1=float(w[1]), w1_minus_w3=float(w[1]-w[3]),
                parity_margin=top-other[1], third_harmonic=float(c[3]), **moments(c, parity))

def fifth(kind, n):
    """Odd resonant quintic coefficient by enumerating the 30 ordered monomials.

    The coefficient multiplies conj(z1 z2² z3²). Compute the cubic forcing
    of each intermediate wave vector on the critical complement, then
    project its product with the two remaining waves onto the output.
    """
    w = local(kind, n)
    beta = .35 if kind == "preset" else .4*w[1]
    q, top, v = peak("odd", kind, n, beta, "odd")
    angles = 2*np.pi*np.arange(3)/3.
    phi = np.pi*np.arange(8*n+1)/(8*n+1)
    u = sample(v, "odd", angles, phi).T
    rms = float(np.sqrt(np.mean(u[0]**2)))
    u /= rms
    modes = np.arange(-n, n+1)
    axes = np.exp(1j*angles)
    inverse = np.exp(2j*np.outer(phi, modes))
    coeff = inverse.conj().T/len(phi)
    direct = float(30*np.mean(np.prod(u, axis=0)**2))
    cache = {}
    gap, mixed = np.inf, 0.
    for seq in sorted(set(permutations((0, 1, 1, 2, 2)))):
        a, b, c, d, e = seq
        key = tuple(sorted(seq[:3]))
        if key not in cache:
            wave = -sum(axes[j] for j in key)
            radius = float(abs(wave))
            angle = np.angle(wave) if radius > 1.e-10 else 0.
            f = lateral(q*radius, n, "odd", kind)
            kernel = (np.diag(w[abs(modes)])+beta*f[abs(modes[:, None]-modes)])/top
            values, vectors = np.linalg.eigh(kernel)
            if abs(radius-1.) < 1.e-10:
                if abs(values[-1]-1.) > 1.e-9:
                    raise ArithmeticError("Lost critical shell")
                values[-1] = 0.
            gap = min(gap, 1.-values.max())
            if gap < 1.e-7:
                raise ArithmeticError("No spectral separation for cubic forcing")
            rot = np.exp(2j*modes*angle)
            source = rot*(coeff @ (u[a]*u[b]*u[c]))
            out = vectors @ (values/(1.-values)*(vectors.T @ source))
            cache[key] = (inverse @ (rot.conj()*out)).real
        mixed += float(np.mean(u[0]*u[d]*u[e]*cache[key]))
    # tanh expansion c3 = -1/3 and c5 = 2/15, matching the prior control.
    eta_direct, eta_mediated = direct*(2./15.), mixed/3.
    return dict(kernel=kind, n=n, rms_before_scaling=rms,
                eta_direct=eta_direct, eta_mediated=eta_mediated,
                eta=eta_direct+eta_mediated, c5_threshold=-eta_mediated/direct,
                minimum_intermediate_gap=float(gap))


def stability(row, lam, sign=1):
    """Differentiate the complex amplitude equations in real coordinates."""
    a = row["gamma0"]
    even = row["parity"] == "even"
    h = sign*row["quadratic"] if even else 0.
    # Odd stability uses unit RMS as in the independent quintic calculation.
    g, gs = row["gamma_hex"], row["gamma_square"]
    resonance = 0.
    if not even:
        info = fifth(row["kernel"], row["n"])
        resonance = info["eta"]
        a, g, gs = np.array([a, g, gs])/info["rms_before_scaling"]**4

    def check(z, g):
        def field(y):
            z = y[:size]+1j*y[size:]
            w = abs(z)**2
            dz = z*(lam-a*w-2.*g*(w.sum()-w))
            if size == 3:
                others = np.roll(z, 1)*np.roll(z, -1)
                dz += h*np.conj(others)+resonance*np.conj(z*others**2)
            return np.r_[dz.real, dz.imag]

        size = len(z)
        x = np.r_[np.real(z), np.imag(z)]
        residual = float(max(abs(field(x))))
        if residual > 1.e-10:
            raise ArithmeticError("Amplitude fixed point failed")
        dx = 1.e-6
        m = np.stack([(field(x+d)-field(x-d))/(2.*dx)
                      for d in dx*np.eye(2*size)], axis=1)
        if not np.allclose(m, m.T, atol=1.e-10):
            raise ArithmeticError("Non-gradient Jacobian")
        eig = np.linalg.eigvalsh(m)
        return dict(amplitude=float(max(abs(np.asarray(z)))), residual=residual,
                    eigenvalues=eig.tolist(), unstable=int((eig > 1.e-9).sum()),
                    neutral=int((abs(eig) <= 1.e-9).sum()))

    den = a+4.*g
    roll = np.sqrt(lam/a)
    sq = np.sqrt(lam/(a+2*gs))
    if even:
        r = (np.sqrt(h*h+4.*den*lam)+h)/(2.*den)
        other = (h-np.sqrt(h*h+4.*den*lam))/(2.*den)
    else:
        r = np.sqrt(2.*lam/(den+np.sqrt(den**2-4.*lam*resonance)))
        other = 1j*np.sqrt(2.*lam/(den+np.sqrt(den**2+4.*lam*resonance)))
    answer = dict(kernel=row["kernel"], parity=row["parity"], growth=lam,
                  quadratic=h, resonant_quintic=resonance,
                  square_roll=check([roll, 0.], gs), square=check([sq, sq], gs),
                  hex_roll=check([roll, 0., 0.], g), zero_hexagon=check([r]*3, g),
                  other_phase=check([other]*3, g))
    if even:
        answer.update(fold_growth=-h**2/(4.*den),
                      positive_roll_exchange=bool(row["hex_gap"] > 0. and h != 0.))
    else:
        answer.update(patchwork=check([np.sqrt(lam/(a+2*g))]*2+[0.], g))
    return answer

def panel_transfer(path):
    """Infer a single W1-W3 scale on panel 37, then test on 39."""
    if not path.is_file():
        return dict(status="unavailable")
    panels = json.loads(path.read_bytes())
    summary = {}
    gap37 = None
    for panel, parity in zip(("fig37", "fig39"), PARITY):
        q, y = np.asarray(panels[panel][1]).T
        signs = 1 if parity == "even" else -1
        w = np.array([lateral(x, 2, parity, "finite") for x in q])
        numerator = w[:, 2]+signs*w[:, 4]
        gap = float((numerator @ numerator)/(numerator @ y))
        if gap37 is None:
            gap37 = gap

        def rms(scale):
            return float(np.sqrt(np.mean((y-numerator/scale)**2)))

        summary[panel] = dict(sample_count=len(y), inferred_gap=gap,
                              rms_at_fig37_gap=rms(gap37), rms_at_rounded_gap=rms(.1),
                              rms_at_finite_gap=rms(local("finite", 16)[1]-local("finite", 16)[3]),
                              rms_at_wrapped_gap=rms(local("wrapped", 16)[1]-local("wrapped", 16)[3]))
    return dict(status="descriptive_scale_transfer", **summary)


def report(targets=PANELS):
    prior = json.loads((ROOT/"reports/bressloff-refinement.json").read_bytes())
    old_eta = prior["branch"]["refinements"][-1]["eta"]
    baseline = json.loads((ROOT/"reports/paper-calibration.json").read_bytes())
    old_gaps = {r["rendered_parity"]: 2*r["gamma_hex"]-r["gamma0"]
                for r in baseline["stability_reports"]
                if r["id"] in ("fig38_even_hex_bifurcation", "fig40_odd_hex_bifurcation")}
    studies = []
    for kind in KERNELS:
        case = dict(kernel=kind, sectors=[])
        for p in PARITY:
            results = [solve(p, kind, n) for n in (4, 8, 16, 32)]
            final = results[-1]
            variations = [solve(p, kind, 16, ratio=beta)
                          for beta in (.001, .01, .1, .2, .4, .6)]
            stability_checks = [stability(final, lam) for lam in (.0005, .001, .002)]
            sector = dict(parity=p, weak=weak(p, kind), refinements=results,
                          ratio_sweep=variations, stability=stability_checks)
            if p == "even":
                sector["reversed_quadratic"] = stability(final, .002, sign=-1)
            else:
                sector["conditional_tanh"] = [fifth(kind, n) for n in (8, 16, 32)]
            if kind == "preset":
                sector["rust_gap"] = old_gaps[p]
                sector["gap_change"] = final["hex_gap"]-old_gaps[p]
                if p == "odd":
                    sector["previous_eta"] = old_eta
                    sector["eta_change"] = sector["conditional_tanh"][-1]["eta"]-old_eta
            case["sectors"].append(sector)
        studies.append(case)
    # A constant angular eigenfunction provides a positive-gap control. The
    # scale of the quadratic term is illustrative, not inferred from Fig. 38.
    control = dict(kernel="constant", parity="even", gamma0=1., gamma_hex=1.,
                   gamma_square=1., hex_gap=1., quadratic=.01)
    return dict(format="bressloff-selection-v1", model_family="bressloff_orientation_hypercolumn",
                source_key="bressloff-2001", implementation_status="independent amplitude stability",
                public_claim_level="conditional near onset", rights_status="generated summary metrics",
                calibration_claim_allowed=False, source_url="https://doi.org/10.1098/rstb.2000.0769",
                angular_normalization="unit fundamental, unit RMS for odd stability and fifth order",
                panel_transfer=panel_transfer(targets), studies=studies,
                constant_control=[stability(control, x) for x in (.00005, .0002, .0006)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--targets", type=Path, default=PANELS)
    args = parser.parse_args()
    data = report(args.targets)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes((json.dumps(data, indent=2, allow_nan=False)+"\n").encode())


if __name__ == "__main__":
    main()
