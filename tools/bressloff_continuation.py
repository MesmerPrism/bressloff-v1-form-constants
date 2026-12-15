"""Signed X:Y:Y branches of the finite-kernel field at bias .01."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path

from bressloff_rectangle import Hexagon, Roll, response, even
from bressloff_exchange import crossing
import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres


@dataclass
class Point:
    u: np.ndarray
    x: float
    y: float
    e: float

    @property
    def xy(self):
        return np.array([self.x, self.y])


def seed(h, x, y, e):
    u = (2*np.array([x, y, y])@h.waves.real).reshape(h.mode.shape)
    return Point(u, x, y, e)


def correct(h, p, normal, target):
    """Newton solve with one linear constraint on the projected amplitudes."""
    nx, ny = normal
    if not np.hypot(nx, ny) > 0.:
        raise ValueError("Degenerate constraint")
    mu = h.c["critical_mu"]
    u, e = p.u, p.e
    row = np.array([nx, ny/2, ny/2])@h.waves.real
    weight = .01/np.linalg.norm(row)
    row *= weight
    for _ in range(12):
        f, slope = response(u, h.bias)
        col = mu*h.apply(f).ravel()
        rhs = np.r_[(1+e)*col-u.ravel(), weight*u.size*target-row@u.ravel()]
        if abs(rhs).max() < 3.e-14:
            x, y, z = h.waves.real@u.ravel()/u.size
            if abs(y-z) > 2.e-8 or y <= 0. or not e > 0.:
                raise ArithmeticError(f"Lost branch at {x}, {y}, {z}, {e}")
            return Point(u, float(x), float((y+z)/2), float(e))
        scale = .01/np.linalg.norm(col)

        def action(v):
            du = even(v[:-1].reshape(u.shape))
            a = v[:-1]-mu*(1+e)*h.apply(slope*du).ravel()-col*(scale*v[-1])
            return np.r_[a, row@du.ravel()]

        op = LinearOperator((u.size+1,)*2, matvec=action, dtype=float)
        d, code = gmres(op, rhs, rtol=2.e-9, atol=1.e-14, restart=120, maxiter=10)
        if code:
            raise ArithmeticError(f"Unresolved Newton step {code}")
        u = even(u+d[:-1].reshape(u.shape))
        e += scale*d[-1]
    raise ArithmeticError(f"No convergence at {e}")


def advance(h, a, b, step):
    direction = b.xy-a.xy
    length = np.linalg.norm(direction)
    if not length > 0. or not step > 0.:
        raise ValueError("Degenerate secant or step")
    direction /= length
    s = step/length
    predicted = Point(b.u+s*(b.u-a.u), *(b.xy+step*direction), b.e+s*(b.e-a.e))
    return correct(h, predicted, direction, direction@predicted.xy)


def through(h, path, normal, target):
    a, b = path[-2:]
    s = (target-normal@b.xy)/(normal@(b.xy-a.xy))
    pred = Point(b.u+s*(b.u-a.u), *(b.xy+s*(b.xy-a.xy)), b.e+s*(b.e-a.e))
    p = correct(h, pred, normal, target)
    path.append(p)
    return p


def relative(u, ref):
    return float(np.linalg.norm(u-ref)/np.linalg.norm(ref))


def residual(h, u, e):
    f, _ = response(u, h.bias)
    return float(abs((1+e)*h.c["critical_mu"]*h.apply(f)-u).max())


def from_roll(h):
    """Start with the paired contoured or leading scalar transverse crossing."""
    roll = Roll(h.c["kind"], h.n, 24 if h.m == 1 else h.m)
    root = crossing(roll, h.bias)
    sign = -1 if h.c["kind"] == "even" else 1
    x = sign*root["amplitude"]
    e = root["excess"]
    roll.mode *= sign
    z, _, err = roll.solve(roll.c["critical_mu"]*(1+e), h.bias, abs(x))
    roll_field = np.broadcast_to(z[:, None, :], h.mode.shape)
    path = []
    for y in (.0001, .0002):
        guess = seed(h, x, y, e)
        guess.u += roll_field-seed(h, x, 0., e).u
        path.append(correct(h, guess, [0., 1.], y))

    def average(p):
        # A half-period along coordinate two changes the sign of Y,Z.
        k = np.rint(np.fft.fftfreq(h.n)*h.n)
        v = np.fft.fft(p.u, axis=1)
        v[:, k % 2 != 0] = 0.
        return np.fft.ifft(v, axis=1).real

    u = (4*average(path[0])-average(path[1]))/3
    limit = (4*path[0].e-path[1].e)/3
    return path, dict(branch=root["branch"], excess=e, x=x, residual=err,
                      transverse_rate=root["transverse_rate"], paired_rate=root["paired_rate"],
                      limit_excess=limit, relative_l2=relative(u, roll_field),
                      limit_residual=residual(h, u, limit))


def junction(h, path, direction, bracket):
    """Cross X=Y without solving the singular equal-ratio constraint."""
    samples = [through(h, path, [1., -(1+direction*d)], 0.)
               for d in (-.02, -.01, -.005, -.0025, .0025, .005, .01, .02)]
    # Linear extrapolation in squared offset of the two centered averages.
    def extrapolate(a, b, c, d):
        return (4*(b+c)-(a+d))/6
    u = extrapolate(*(p.u for p in samples[2:6]))
    estimate = extrapolate(*(p.e for p in samples[2:6]))
    if not bracket[0] < estimate < bracket[1]:
        raise ArithmeticError("Unexpected junction")
    # Keep the two difference eigenvalues away from translation degeneracy.
    width = 2.e-7
    lo, hi = estimate-width, estimate+width
    left, right = h.evaluate(lo), h.evaluate(hi)
    a, b = left["leading_rate"], right["leading_rate"]
    if not a*b < 0. or min(left["difference_share"], right["difference_share"]) < .95:
        raise ArithmeticError(f"Unresolved hexagon junction {a}, {b}")
    e = lo-2*width*a/(b-a)
    z, _, err = h.solve(h.c["critical_mu"]*(1+e), h.cubic(e)["cubic_amplitude"])
    return dict(excess=e, lower_rate=a, upper_rate=b, bracket=[lo, hi], residual=err,
                x=float((h.waves.real@z.ravel()).mean()/z.size),
                limit_excess=estimate, relative_l2=relative(u, z),
                limit_residual=residual(h, u, estimate))


def rates(h, p):
    _, slope = response(p.u, h.bias)
    spec = h.spectrum(h.c["critical_mu"]*(1+p.e), p.u, slope)
    return dict(leading_rate=spec["leading_rate"], translation_rates=spec["translation_rates"],
                eigen_residual=spec["eigen_residual"])


def fold(h, p):
    """Interpolate the local minimum in gain, then correct and bracket in ratio."""
    def at(r):
        return correct(h, p, [1., -r], 0.)
    offsets = np.arange(-2, 3)
    values = [at(.68+j*.001).e for j in offsets]
    poly = np.polynomial.Polynomial.fit(offsets, values, 4)
    root, = [v.real for v in poly.deriv().roots() if abs(v.imag) < 1.e-10 and abs(v.real) < 1]
    r = float(.68+.001*root)
    center, lower, upper = at(r), at(r-.0005), at(r+.0005)
    left, right = rates(h, lower), rates(h, upper)
    if not (left["leading_rate"] < 0 < right["leading_rate"] and center.e < min(lower.e, upper.e)):
        raise ArithmeticError("Unresolved gain minimum")
    return dict(ratio=r, excess=center.e, x=center.x, y=center.y,
                residual=residual(h, center.u, center.e), bracket=[r-.0005, r+.0005],
                side_excesses=[lower.e, upper.e], lower_rate=left["leading_rate"],
                upper_rate=right["leading_rate"], sides=[left, right])


def extend(h, path, step, threshold=.012):
    for i in range(60):
        q = advance(h, *path[-2:], step/2 if i < 5 else step)
        path.append(q)
        if q.e >= threshold:
            return
    raise ArithmeticError("Continuation did not reach the gain cutoff")


def contoured(h):
    a = correct(h, seed(h, .00715, .01429, .00067), [1., -.5], 0.)
    b = correct(h, a, [1., -.55], 0.)
    low = [b, a]
    extend(h, low, .003)
    path = low[::-1]
    for r in (.6, .65, .68, .7, .75, .8, .85, .9, .95):
        through(h, path, [1., -r], 0.)
        if r == .68:
            turn = fold(h, path[-1])
    center = junction(h, path, 1, (.0007, .00072))
    for r in (1.05, 1.1, 1.2):
        through(h, path, [1., -r], 0.)
    extend(h, path, .003)
    return path, center, turn


def scalar(h, path):
    for y in (.001, .003, .006, .009, .012, .015, .018, .020, .022):
        through(h, path, [0., 1.], y)
    first = junction(h, path, -1, (.0022, .0023))
    for _ in range(30):
        path.append(advance(h, *path[-2:], .0025))
        if path[-1].x > .049:
            break
    second = junction(h, path, 1, (.010, .011))
    extend(h, path, .003)
    return [first, second]


def describe(h, path, indices):
    rows = []
    for i, p in enumerate(path):
        a = h.waves.real@p.u.ravel()/p.u.size
        err = residual(h, p.u, p.e)
        if not err < 5.e-13:
            raise ArithmeticError("Full equation residual exceeds tolerance")
        row = dict(x=p.x, y=p.y, ratio=p.x/p.y, excess=p.e, residual=err,
                   yz_difference=float(abs(a[1]-a[2])))
        if i in indices:
            row.update(rates(h, p))
        rows.append(row)
    return rows


def track(kind, n, m):
    h = Hexagon(kind, n, m)
    path, roll = from_roll(h)
    print(kind, n, "roll", roll, flush=True)
    if kind == "even":
        for y in (.0005, .001, .002):
            through(h, path, [0., 1.], y)
        extend(h, path, .004)
        negative = describe(h, path, {4, len(path)//2})
        print(kind, n, "negative", negative[-1], flush=True)
        path, center, turn = contoured(h)
        hexagons = [center]
    else:
        negative, turn = [], None
        hexagons = scalar(h, path)
    print(kind, n, "hexagons", hexagons, "fold", turn, flush=True)
    indices = {i for i, p in enumerate(path) if abs(abs(p.x/p.y-1)-.02) < 1.e-7}
    positive = describe(h, path, indices)
    if (roll["relative_l2"] > 1.e-6 or any(v["relative_l2"] > 1.e-6 for v in hexagons)
            or min(p["x"] for p in positive) <= 0. or any(p["x"] >= 0. for p in negative)):
        raise ArithmeticError("Unresolved branch sign or junction")
    return dict(kind=kind, n=n, m=h.m, positive=positive, negative=negative, roll=roll,
                hexagons=hexagons, fold=turn)


CASES = (("even", 17, 24), ("even", 19, 48), ("bulk", 41, 24), ("bulk", 49, 24))


def report(tracks):
    return dict(format="bressloff-continuation-v1", model_family="bressloff_orientation_hypercolumn",
                source_key="bressloff-2001", implementation_status="signed rectangular continuation",
                public_claim_level="conditional fixed-cell branch diagnostic",
                rights_status="generated summary metrics only", calibration_claim_allowed=False,
                source_url="https://doi.org/10.1098/rstb.2000.0769",
                kernel="finite", bias=.01, excess="mu/mu_c - 1", time="decay time units",
                normalization="unit RMS angular modes, z = gamma*a/2",
                domain="one 120-degree periodic cell, bulk is scalar p=0 truncation",
                cutoff_excess=.012, cutoff_rule="stop at the first sampled excess at or above cutoff",
                coordinates="X is signed, Y is the mean of the other two amplitudes",
                tracks=tracks)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    path = cli.parse_args().out
    data = report([track(*case) for case in CASES])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(data, indent=2, allow_nan=False)+"\n").encode())
