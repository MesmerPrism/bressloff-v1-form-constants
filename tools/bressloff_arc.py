"""Follow the second 81-site endpoint in field RMS and excess gain."""
import argparse
import json
from pathlib import Path

import bressloff_arc_grid as grid
from bressloff_arc_grid import b
import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres


class Arc:
    def __init__(self, calc):
        self.calc = calc
        if calc is not None:
            self.shape = calc.h.mode.shape
            self.scale = np.sqrt(calc.h.mode.size)

    def pack(self, u, e):
        return np.r_[u.ravel()/self.scale, e]

    def field(self, w):
        return w[:-1].reshape(self.shape)*self.scale

    def normal(self):
        return self.pack(np.zeros(self.shape), -1.)

    def linearize(self, w):
        h = self.calc.h
        f, slope = b.response(self.field(w), h.bias)
        col = h.c["critical_mu"]*h.apply(f).ravel()/self.scale
        gain = h.c["critical_mu"]*(1+w[-1])
        pre = self.calc.preconditioner(gain, slope)

        def action(v):
            return v-gain*h.apply(slope*b.even(v.reshape(self.shape))).ravel()

        return w[:-1]-(1+w[-1])*col, action, col, pre.matvec

    def solve(self, system, normal, rhs, rtol):
        _, action, col, pre = system

        def apply(v):
            return np.r_[action(v[:-1])-col*v[-1], normal@v]

        def condition(v):
            return np.r_[pre(v[:-1]), v[-1]]

        dim = (rhs.size,)*2
        op = LinearOperator(dim, matvec=apply, dtype=float)
        m = LinearOperator(dim, matvec=condition, dtype=float)
        delta, status = gmres(op, rhs, M=m, rtol=rtol, atol=1.e-16,
                              restart=80, maxiter=10)
        if status:
            raise ArithmeticError(f"Unresolved bordered GMRES {status}")
        if self.calc is not None:
            delta[:-1] = b.even(delta[:-1].reshape(self.shape)).ravel()
        return delta

    def tangent(self, w, normal):
        rhs = np.zeros_like(w)
        rhs[-1] = 1.
        t = self.solve(self.linearize(w), normal, rhs, 2.e-10)
        return t/np.linalg.norm(t)

    def tangent_error(self, w, t):
        _, action, col, _ = self.linearize(w)
        return float(np.linalg.norm(action(t[:-1])-col*t[-1]))

    def advance(self, w, t, step):
        if not step > 0:
            raise ValueError("Expected positive arclength")
        pred = w+step*t
        q = pred.copy()
        for _ in range(10):
            system = self.linearize(q)
            offset = t@(pred-q)
            if np.max(abs(system[0]))*self.scale < 1.e-13 and abs(offset) < 1.e-14:
                return q, self.tangent(q, t)
            q += self.solve(system, t, np.r_[-system[0], offset], 2.e-8)
        raise ArithmeticError("Unresolved arclength Newton step")


def bracket(points):
    down = [p for p in points if p[1][-1] <= 0.]
    up = [p for p in points if p[1][-1] > 0.]
    # This helper only handles a single local minimum.
    return max(down, key=lambda p:p[1][-1]), min(up, key=lambda p:p[1][-1])


def refine(solver, left, right, count):
    """Bisect the chord with a perpendicular plane, then correct the field."""
    if not left[1][-1] <= 0 < right[1][-1]:
        raise ValueError("Expected a minimum in gain")
    points = []
    for _ in range(count):
        diff = right[0]-left[0]
        length = np.linalg.norm(diff)
        normal = diff/length
        if min(normal@left[1], normal@right[1]) < .8:
            raise ArithmeticError("Poorly aligned bracket")
        mid = solver.advance(left[0], normal, length/2)
        if min(mid[1]@left[1], mid[1]@right[1]) < .8:
            raise ArithmeticError("Poorly aligned midpoint")
        points.append(mid)
        if mid[1][-1] > 0:
            right = mid
        else:
            left = mid
    return points


def describe(solver, point, previous=None):
    w, t = point
    h = solver.calc.h
    row = b.observe(h, solver.field(w), float(w[-1]))
    row.update(de_ds=float(t[-1]), tangent_error=solver.tangent_error(w, t))
    if row["tangent_error"] > 1.e-8 or abs(np.linalg.norm(t)-1.) > 1.e-10:
        raise ArithmeticError("Unresolved tangent")
    if previous is not None:
        u, v = previous
        step = float(v@(w-u))
        angle = float(v@t)
        if not step > 0 or angle < .8:
            raise ArithmeticError("Poorly aligned step")
        row.update(step=step, alignment=angle, chord=float(np.linalg.norm(w-u)),
                   predictor_error=float(np.linalg.norm(w-u-step*v)/step))
    return row


def walk(solver, start, steps):
    points = [start]
    for step in steps:
        point = solver.advance(*points[-1], step)
        row = describe(solver, point, points[-1])
        if abs(row["step"]-step) > 1.e-13:
            raise ArithmeticError("Unresolved predictor plane")
        print(step, row["excess"], row["ratio"], row["de_ds"], flush=True)
        points.append(point)
    return points


def match_gain(solver, left, right, excess):
    """Interpolate along a straddling chord and correct at exactly equal gain."""
    w, q = left[0], right[0]
    if not min(w[-1], q[-1]) < excess < max(w[-1], q[-1]):
        raise ValueError("Gain outside the open interval")
    pred = w+(q-w)*((excess-w[-1])/(q[-1]-w[-1]))
    u = solver.calc.correct(solver.field(pred), excess).u
    if np.linalg.norm(solver.pack(u, excess)-pred) > .25*np.linalg.norm(q-w):
        raise ArithmeticError("Large fixed-gain correction")
    return u


def turn_summary(solver, points):
    """Keep ordered fields and identify the one observed sign change."""
    signs = [t[-1] > 0 for w, t in points]
    if not any(signs) or signs[0] or signs != sorted(signs):
        raise ValueError("Expected one downward-to-upward reversal")
    i = signs.index(True)
    rows = rows_for(solver, points)
    return dict(n=solver.calc.h.n, rows=rows, turn_indices=[i-1, i],
                smallest_sample=min(r["excess"] for r in rows))


def solve_from(solver, u):
    w = solver.pack(u, .10)
    return w, solver.tangent(w, solver.normal())


def crossing(solver, left, steps, span):
    """Cross with shorter steps, then intersect the original predictor plane."""
    w, t = left
    points = walk(solver, left, steps)
    q, d = points[-1]
    short = solver.advance(q, t, span-t@(q-w))
    coarse = solver.advance(w, t, span)
    return points[1:], short, coarse


def ordered(left, right, mids):
    direction = right[0]-left[0]
    return sorted(mids, key=lambda p:direction@(p[0]-left[0]))


def repeat_error(solver, origin, repeat, coarse):
    u, v = repeat
    q, t = coarse
    r = dict(relative_l2=b.relative(solver.field(u), solver.field(q)),
             excess_difference=float(abs(q[-1]-u[-1])),
             alignment=float(v@t), coarse_alignment=float(origin[1]@t),
             coarse=describe(solver, coarse))
    if r["relative_l2"] > 1.e-8 or r["excess_difference"] > 1.e-10 or r["alignment"] < .99999:
        raise ArithmeticError("Two crossings disagree")
    return r


INWARD = (.0008, .0002, .0002, .00005, .00005)
OUTWARD = (.00005, .0001, .0002, .0004, .0006, .0006, .0006)


def track(solver, restart):
    down = walk(solver, solve_from(solver, restart), INWARD)
    small, repeat, coarse = crossing(solver, down[-1], [.0000125]*2, .00005)
    mids = refine(solver, *small, 2)
    up = [coarse]
    for step in OUTWARD:
        up.extend(walk(solver, up[-1], [step])[1:])
        if up[-1][0][-1] > .1:
            break
    returned = match_gain(solver, *up[-2:], .1)
    return down, small, mids, repeat, up, returned


def report_main(solver, states, run):
    down, small, mids, repeat, up, returned = run
    result = grid.baseline(states)
    check = repeat_error(solver, down[-1], repeat, up[0])
    points = down + [small[0], *ordered(*small, mids), small[1]] + up
    arc = turn_summary(solver, points)
    result["returned"] = b.observe(solver.calc.h, returned, .10)
    for k in ("lower", "restart"):
        result["returned_vs_"+k] = grid.compare(returned, states[k], result["returned"], result[k])
    return dict(arc=arc, crossing_check=check, equal_gain=result)


def rows_for(solver, points):
    return [describe(solver, p, points[i-1] if i else None) for i,p in enumerate(points)]


def transfer(solver, states, returned):
    results = {}
    for k, u in {**states, "returned": returned}.items():
        pred = b.interpolate(u, solver.shape)
        results[k] = solver.calc.correct(pred, .10).u
    return results


def meet(solver, up, back, excess):
    """Solve on the same gain plane, using predictors from opposite ends."""
    if not (up[-2][0][-1] < excess < up[-1][0][-1] and
            back[-2][0][-1] > excess > back[-1][0][-1]):
        raise ValueError("Expected opposing crossings of the match gain")
    a = match_gain(solver, *up[-2:], excess)
    c = match_gain(solver, *back[-2:], excess)
    distance = b.relative(a, c)
    if not distance < 1.e-8:
        raise ArithmeticError("The fixed-gain fields do not meet")
    return dict(relative_l2=distance, forward=b.observe(solver.calc.h, a, excess),
                backward=b.observe(solver.calc.h, c, excess),
                forward_end=describe(solver, up[-1], up[-2]),
                backward_end=describe(solver, back[-1], back[-2]))


def fine_pairs(solver, fine, returned, original):
    fields = {k:b.observe(solver.calc.h, v, .10) for k,v in fine.items()}
    fields["n"] = solver.calc.h.n
    for k in ("lower", "restart"):
        fields["returned_vs_"+k] = grid.compare(fine["returned"], fine[k],
                                                fields["returned"], fields[k])
    fields["pair"] = grid.compare(fine["lower"], fine["restart"],
                                  fields["lower"], fields["restart"])
    fields["returned_transfer"] = grid.ep.compare(returned, fine["returned"],
                                                   original["returned"], fields["returned"])
    return fields


def combine(main, fine):
    return dict(format="bressloff-arc-v1", model_family="bressloff_orientation_hypercolumn",
                source_key="bressloff-2001", source_url="https://doi.org/10.1098/rstb.2000.0769",
                implementation_status="bordered continuation from the second small-wave solution",
                public_claim_level="conditional numerical diagnostic", calibration_claim_allowed=False,
                rights_status="generated summary metrics only", reference="bressloff-paths-v1",
                refinement="bressloff-arc-grid-v1", m=48, kind="even", bias=.01, kernel="finite",
                cell_degrees=120, arm="small", excess="mu/mu_c - 1", metric="mean(du**2) + de**2",
                normalization="pair relative to restart, returned vs named reference relative to reference",
                previous_reverse_target=.09875, main=main, fine=fine)


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(data, indent=2, allow_nan=False)+"\n").encode())


def fine_track(solver, fine):
    down = walk(solver, solve_from(solver, fine["restart"]), [.0004]*4+[.0002, .0001])
    split, repeat, coarse = crossing(solver, down[-1], [.000025], .00005)
    up = walk(solver, coarse, [.0000125, .0000125, .000025, .00005, .0001, .0002])
    back = walk(solver, solve_from(solver, fine["returned"]), [.0004]*4+[.0002])
    return down, split, repeat, up, back


def report_fine(solver, fields, run):
    down, split, repeat, up, back = run
    check = repeat_error(solver, down[-1], repeat, up[0])
    join = meet(solver, up, back, .09936)
    # Reverse the tangents too. Retain the two overlapping endpoints
    # separately in the join record and do not count them as extra turns.
    points = down + split + up[:-1] + [(w, -t) for w,t in back[:-1][::-1]]
    return dict(arc=turn_summary(solver, points), crossing_check=check,
                equal_gain=fields, join=join)


def final_grid(returned, observation, lower):
    calc = b.Solver(b.Hexagon("even", 99, 48))
    result, u = grid.attempt(calc, returned, observation)
    if u is not None:
        v = calc.correct(b.interpolate(lower, calc.h.mode.shape), .1).u
        result["vs_lower"] = grid.compare(u, v, result["field"], b.observe(calc.h, v, .1))
    return result


def study():
    states = grid.starts()
    solver = Arc(b.Solver(b.Hexagon("even", 81, 48)))
    run = track(solver, states["restart"])
    main = report_main(solver, states, run)
    finer = Arc(b.Solver(b.Hexagon("even", 85, 48)))
    fine = transfer(finer, states, run[-1])
    fields = fine_pairs(finer, fine, run[-1], main["equal_gain"])
    result = report_fine(finer, fields, fine_track(finer, fine))
    result["returned_to_99"] = final_grid(fine["returned"], fields["returned"], states["lower"])
    return combine(main, result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    write(args.out, study())
