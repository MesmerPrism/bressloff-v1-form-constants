"""Extend the unequal positive-triad branches on the finite contoured cell."""
import argparse
import json
from pathlib import Path

from bressloff_continuation import Hexagon, Point, correct, even, relative, residual, response, seed
import numpy as np
from scipy.fft import irfft2, rfft2
from scipy.signal import resample
from scipy.sparse.linalg import LinearOperator, gmres


ROOT = Path(__file__).resolve().parents[1]
ARMS = ("small", "large")
GRIDS = ((33, 24), (33, 48), (45, 48))
CHECKS = (.06, .10)
EXTRA = (63, 81)
GAINS = (.015, .020, .025, .030, .040, .050, .060, .065, .070, .075, .080,
         .085, .090, .095, .100, .105, .110, .120, .130, .140, .150)


def anchors(arm):
    base = json.loads((ROOT/"reports/bressloff-continuation.json").read_bytes())
    track, = [r for r in base["tracks"] if r["kind"] == "even" and r["n"] == 19 and r["m"] == 48]
    if arm not in ARMS or base["kernel"] != "finite" or base["bias"] != .01:
        raise ValueError("Invalid reference")
    rows = track["positive"]
    return rows[:2][::-1] if arm == "small" else rows[-2:]


def interpolate(coarse, shape):
    for axis, n in enumerate(shape):
        if n != coarse.shape[axis]:
            coarse = resample(coarse, n, axis=axis)
    return coarse


def distance(coarse, fine):
    return relative(interpolate(coarse, fine.shape), fine)


def mirror_error(u):
    i, j, k = np.ogrid[:u.shape[0], :u.shape[1], :u.shape[2]]
    return relative(u[i, (-i-j) % u.shape[1], -k], u)


def mode_rms(u):
    z = np.fft.fft(u.mean(axis=1), axis=0)[1]/u.shape[0]
    return float(np.sqrt(np.mean(abs(z)**2)))


def bounds(h, u):
    amps = abs(h.waves.conj()@u.ravel())/u.size
    scale = np.sqrt(2/np.mean(u**2))
    return dict(no_x_wave=float(scale*mode_rms(u)),
                equal=float(scale*np.linalg.norm(amps-amps.mean())),
                roll=float(scale*np.linalg.norm(np.sort(amps)[:2])))


def observe(h, u, e):
    x, y, z = h.waves.real@u.ravel()/u.size
    err = residual(h, u, e)
    if not err < 5.e-13 or min(y, z) <= 0.:
        raise ArithmeticError(f"Unresolved equation or lost pair at {e}")
    return dict(excess=e, x=float(x), y=float((y+z)/2), ratio=float(2*x/(y+z)),
                residual=err, yz_difference=float(abs(y-z)), mirror_relative_l2=mirror_error(u),
                mode_rms=mode_rms(u), lower_bounds=bounds(h, u))


class Solver:
    def __init__(self, h):
        self.h = h
        # Approximate the slow angular subspace. This operator only
        # accelerates GMRES. All residuals use the full convolution.
        phi = 2*np.pi*np.arange(h.m)/h.m
        self.q = np.stack([np.cos(phi), np.sin(phi)], axis=1)*np.sqrt(2/h.m)
        kernel = h.local + h.diag[..., :, None]*np.eye(h.m)
        vals, vecs = np.linalg.eigh(kernel)
        self.vals = vals[..., -2:]
        self.basis = self.q.T@vecs[..., -2:]

    def preconditioner(self, gain, slope):
        h = self.h
        factor = 1/np.maximum(.004, 1-gain*np.mean(slope)*self.vals)-1
        mat = (self.basis*factor[..., None, :])@self.basis.swapaxes(-1, -2)

        def action(v):
            low = v.reshape(h.mode.shape)@self.q
            z = rfft2(low, axes=(0, 1))
            z = np.einsum("xyij,xyj->xyi", mat, z)
            high = irfft2(z, s=(h.n, h.n), axes=(0, 1))
            return v+(high@self.q.T).ravel()

        return LinearOperator((h.mode.size,)*2, matvec=action, dtype=float)

    def correct(self, u, e):
        h = self.h
        gain = h.c["critical_mu"]*(1+e)
        for _ in range(12):
            f, slope = response(u, h.bias)
            rhs = gain*h.apply(f)-u
            if abs(rhs).max() < 5.e-14:
                x, y, z = h.waves.real@u.ravel()/u.size
                return Point(u, float(x), float((y+z)/2), float(e))

            def action(v):
                w = even(v.reshape(u.shape))
                return v-gain*h.apply(slope*w).ravel()

            op = LinearOperator((u.size,)*2, matvec=action, dtype=float)
            delta, status = gmres(op, rhs.ravel(), M=self.preconditioner(gain, slope),
                                  rtol=2.e-8, atol=2.e-13, restart=80, maxiter=10)
            if status:
                raise ArithmeticError(f"Unresolved Newton step {status} at {e}")
            u = even(u+delta.reshape(u.shape))
        raise ArithmeticError(f"Fixed-gain Newton failed at {e}")

    def advance(self, a, b, e):
        if not a.e < b.e < e:
            raise ValueError("Expected strictly increasing gain")
        u = b.u+(b.u-a.u)*((e-b.e)/(b.e-a.e))
        return self.correct(u, e)


def restart(calc, pair):
    path = []
    for r in pair:
        p = seed(calc.h, r["x"], r["y"], r["excess"])
        # A direct restart of the large-X predictor can converge to an
        # equal hexagon. First recover the unequal state at fixed X.
        u = correct(calc.h, p, [1., 0.], p.x).u if p.x > p.y else p.u
        q = calc.correct(u, p.e)
        if not np.allclose(q.xy, p.xy, rtol=1.e-4, atol=1.e-7):
            raise ArithmeticError(f"Lost branch at restart {q.xy}")
        path.append(q)
    return path


def refine(fields):
    checks = []
    unresolved = []
    n0, m = GRIDS[-1]
    for n in EXTRA:
        h = Hexagon("even", n, m)
        calc = Solver(h)
        for arm in ARMS:
            for e in CHECKS:
                if (arm, e) not in fields:
                    continue
                v = interpolate(fields[arm, e], h.mode.shape)
                initial = residual(h, v, e)
                try:
                    u = calc.correct(v, e).u
                except ArithmeticError as error:
                    unresolved.append(dict(arm=arm, n=n, m=m, previous_n=n0, excess=e,
                                           initial_residual=initial, reason=str(error)))
                    del fields[arm, e]
                    print("unresolved", n, arm, e, error, flush=True)
                    continue
                row = observe(h, u, e)
                checks.append(dict(row, arm=arm, n=n, m=m, previous_n=n0,
                                   initial_residual=initial, relative_l2=relative(v, u)))
                print("refined", n, arm, e, row["ratio"], checks[-1]["relative_l2"], flush=True)
                fields[arm, e] = u
        n0 = n
    return checks, unresolved


def continue_fields(h):
    calc = Solver(h)
    fields = {}
    for arm in ARMS:
        path = restart(calc, anchors(arm))
        for e in GAINS:
            path.append(calc.advance(*path[-2:], e))
        fields[arm] = [p.u for p in path]
        print(h.n, h.m, arm, path[-1].xy, flush=True)
    return fields


def measure(h, fields):
    track = dict(n=h.n, m=h.m, restarts={})
    for arm in ARMS:
        first = anchors(arm)
        checks = [observe(h, u, r["excess"]) for u, r in zip(fields[arm][:2], first, strict=True)]
        for check, old in zip(checks, first):
            check["amplitude_error"] = max(abs(check[k]-old[k]) for k in ("x", "y"))
        track["restarts"][arm] = checks
        track[arm] = [observe(h, u, e) for u, e in zip(fields[arm][2:], GAINS, strict=True)]
    return track


def compare(before, after, coarse, fine):
    rows = []
    for arm in ARMS:
        for i, e in enumerate(GAINS):
            a, b = before[arm][i], after[arm][i]
            rows.append(dict(arm=arm, excess=e, n=after["n"], m=after["m"],
                             previous_n=before["n"], previous_m=before["m"],
                             relative_l2=distance(coarse[arm][i+2], fine[arm][i+2]),
                             x_change=b["x"]-a["x"], ratio_change=b["ratio"]-a["ratio"]))
    return rows


def report(tracks, comparisons, checks, unresolved):
    return dict(format="bressloff-beyond-v1", model_family="bressloff_orientation_hypercolumn",
                source_key="bressloff-2001", implementation_status="positive unequal fields at higher gain",
                public_claim_level="conditional fixed-cell continuation diagnostic",
                rights_status="generated summary metrics only", calibration_claim_allowed=False,
                source_url="https://doi.org/10.1098/rstb.2000.0769",
                reference="bressloff-continuation-v1", kind="even", kernel="finite", bias=.01,
                domain="one 120-degree periodic cell", excess="mu/mu_c - 1",
                normalization="unit RMS angular modes, z = gamma*a/2",
                cutoff_excess=GAINS[-1], tracks=tracks, comparisons=comparisons, checks=checks,
                unresolved=unresolved)


def study():
    tracks, comparisons = [], []
    previous = None
    for n, m in GRIDS:
        h = Hexagon("even", n, m)
        fields = continue_fields(h)
        track = measure(h, fields)
        if previous is not None:
            comparisons.extend(compare(tracks[-1], track, previous, fields))
        previous = fields
        tracks.append(track)
    selected = {(arm, e): fields[arm][2+GAINS.index(e)] for arm in ARMS for e in CHECKS}
    return report(tracks, comparisons, *refine(selected))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    path = cli.parse_args().out
    data = study()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(data, indent=2, allow_nan=False)+"\n").encode())
