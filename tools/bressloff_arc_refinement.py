"""Transfer the three Figure 38 fields in two-site increments at 10% excess gain."""
import argparse
from functools import lru_cache
import json
from pathlib import Path

import bressloff_arc as arc
from bressloff_arc import b, grid
import numpy as np


NAMES = ("lower", "restart", "returned")
TARGETS = tuple(range(87, 100, 2))
PAIRS = (("lower", "restart"), ("returned", "restart"), ("returned", "lower"))


def reference():
    data = json.loads((b.ROOT/"reports/bressloff-arc.json").read_bytes())
    if (data["format"], data["m"], data["bias"], data["kernel"], data["kind"]) != (
            "bressloff-arc-v1", 48, .01, "finite", "even"):
        raise ValueError("Unexpected arc parameters")
    return {k:data["fine"]["equal_gain"][k] for k in NAMES}


@lru_cache(maxsize=3)
def cell(n):
    return b.Hexagon("even", n, 48)


def validate(u, n, expected=None):
    if (u.shape != (n,n,48) or u.dtype != np.float64 or not np.isfinite(u).all()
            or np.linalg.norm(u) == 0. or b.relative(b.even(u), u) > 1.e-12):
        raise ValueError("Invalid field, resolution or inversion center")
    obs = b.observe(cell(n), u, .10)
    if expected is not None:
        grid.check(obs, expected)
    return obs


def half_cell(u):
    """Translate the Fourier interpolant by pi on the second lattice axis."""
    n = u.shape[1]
    if n % 2 == 0:
        raise ValueError("Expected an odd grid")
    factors = (-1.)**np.rint(np.fft.fftfreq(n)*n)
    return np.fft.ifft(np.fft.fft(u, axis=1)*factors[None,:,None], axis=1).real


def shifted_observation(h, u, excess):
    x, y, z = h.waves.real@u.ravel()/u.size
    err = b.residual(h, u, excess)
    if not err < 5.e-13 or max(y,z) >= 0.:
        raise ArithmeticError("Unresolved field or unexpected native phase")
    # Undo the translation for comparison only. The translated samples
    # need not themselves solve the discrete equation.
    return dict(excess=excess, x=float(x), y=float(-(y+z)/2), native_y=float((y+z)/2),
                ratio=float(-2*x/(y+z)), residual=err,
                aligned_residual=b.residual(h, half_cell(u), excess),
                yz_difference=float(abs(y-z)), mirror_relative_l2=b.mirror_error(u),
                mode_rms=b.mode_rms(u), lower_bounds=b.bounds(h, u))


def phase_trial(n, u, obs):
    h = cell(n)
    calc = b.Solver(h)
    raw = b.interpolate(u, h.mode.shape)
    predicted = half_cell(raw)
    info = dict(initial_residual=b.residual(h, predicted, .10),
                unshifted_residual=b.residual(h, raw, .10))
    try:
        v = calc.correct(predicted, .10).u
        field = shifted_observation(h, v, .10)
    except ArithmeticError as error:
        return dict(solved=False, failure=str(error), **info), None
    delta = grid.ep.compare(u, half_cell(v), obs, field)
    return dict(solved=True, field=field, correction=delta, **info), v


def follow(u, obs, trial, targets=TARGETS):
    result = {}
    for n in targets:
        row, v = trial(n, u, obs)
        result[n] = row, v
        if not row["solved"]:
            break
        u, obs = v, row["field"]
    return result


def distance(first, second):
    if first is None or second is None:
        return None
    (a, u), (c, v) = first, second
    if not a["solved"] or not c["solved"]:
        return None
    if u.shape != v.shape:
        raise ValueError("Expected equal resolutions")
    return grid.compare(u, v, a["field"], c["field"])


def starts(folder):
    if folder is not None:
        def load(n):
            return {k:np.load(folder/f"{k}-{n}.npy", allow_pickle=False) for k in NAMES}
        return load(81), load(85)
    original = grid.starts()
    solver = arc.Arc(b.Solver(cell(81)))
    returned = arc.track(solver, original["restart"])[-1]
    initial = arc.transfer(arc.Arc(b.Solver(cell(85))), original, returned)
    return {**original, "returned":returned}, initial


def path(k, u, trial, targets=TARGETS):
    obs = validate(u, 85, reference()[k])
    return {85:(dict(solved=True, field=obs), u), **follow(u, obs, trial, targets)}


def tabulate(paths, grids):
    rows = []
    for n in grids:
        states = {k:paths[k].get(n) for k in NAMES}
        pairs = {a+"_vs_"+c:distance(states[a], states[c]) for a,c in PAIRS}
        rows.append(dict(n=n, pairs=pairs, **{k:s[0] if s else None for k,s in states.items()}))
    return rows


def crosscheck(first, second, n):
    return {k:{other:distance(first[k].get(n), second[other].get(n)) for other in NAMES}
            for k in NAMES}


FOUR = (89, 93, 97)
SHIFT = (87, 91, 95, 99)


def summarize(paths, four, shifted, direct, plain, control):
    baseline = validate(direct, 99)
    vs_direct = {}
    for k in NAMES:
        state = shifted[k].get(99)
        vs_direct[k] = (grid.compare(half_cell(state[1]), direct, state[0]["field"], baseline)
                        if state and state[0]["solved"] else None)
    return dict(format="bressloff-arc-refinement-v1", model_family="bressloff_orientation_hypercolumn",
                source_key="bressloff-2001", source_url="https://doi.org/10.1098/rstb.2000.0769",
                implementation_status="fixed gain spatial refinement of three small-wave states",
                public_claim_level="conditional numerical diagnostic", calibration_claim_allowed=False,
                rights_status="generated summary metrics only", reference="bressloff-arc-v1",
                m=48, kind="even", bias=.01, kernel="finite", cell_degrees=120, excess=.10,
                normalization="pair relative to second named field, correction relative to target",
                limits=grid.ep.LIMITS, rows=tabulate(paths, (85, *TARGETS)),
                four=tabulate(four, (85, *FOUR)), shifted=tabulate(shifted, SHIFT),
                two_vs_four_89=crosscheck(paths, four, 89),
                phase="second lattice coordinate translated by pi on 87,91,95,99 only",
                direct_99=baseline, vs_direct_99=vs_direct,
                unshifted_from_97=plain, shifted_from_95=control)


def transfer(n, u, obs):
    return grid.attempt(b.Solver(cell(n)), u, obs)


def independent(calc, u, target):
    """Stay in the same sampling phase from 95 to 99."""
    pred = b.interpolate(u, calc.h.mode.shape)
    row = dict(initial_residual=b.residual(calc.h, pred, .10))
    try:
        q = calc.correct(pred, .10).u
        field = shifted_observation(calc.h, q, .10)
    except ArithmeticError as error:
        return dict(row, solved=False, failure=str(error)), None
    return dict(row, solved=True, field=field,
                distance=b.relative(q, target) if target is not None else None), q


def compute(initial, trial):
    paths = {k:path(k, initial[k], trial("", k)) for k in NAMES}
    four = {k:path(k, initial[k], trial("four-", k), FOUR) for k in NAMES}
    shifted = {k:{} for k in NAMES}
    for n in SHIFT:
        for k in NAMES:
            src = four[k].get(n-2)
            if src is None or not src[0]["solved"]:
                continue
            shifted[k][n] = trial("shifted-", k)(n, src[1], src[0]["field"])
    return paths, four, shifted


def save_field(folder, name, u):
    if folder is not None and u is not None:
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder/(name+".npy"), u, allow_pickle=False)


def study(folder=None, save=None):
    def trial(prefix, k):
        def run(n, u, obs):
            operation = phase_trial if prefix == "shifted-" else transfer
            row, v = operation(n, u, obs)
            save_field(save, f"{prefix}{k}-{n}", v)
            return row, v
        return run

    original, initial = starts(folder)
    ref = json.loads((b.ROOT/"reports/bressloff-arc.json").read_bytes())["main"]["equal_gain"]
    for k in NAMES:
        validate(original[k], 81, ref[k])
        validate(initial[k], 85, reference()[k])
        save_field(save, k+"-81", original[k])
        save_field(save, k+"-85", initial[k])
    calc = b.Solver(cell(99))
    direct = calc.correct(b.interpolate(original["lower"], cell(99).mode.shape), .1).u
    save_field(save, "direct-99", direct)
    paths, four, shifted = compute(initial, trial)
    plain, control = {}, {}
    for k in NAMES:
        src = four[k].get(97)
        if src and src[0]["solved"]:
            plain[k], q = trial("plain-", k)(99, src[1], src[0]["field"])
            if q is not None:
                plain[k]["distance_to_direct"] = b.relative(q, direct)
        prev = shifted[k].get(95)
        if prev and prev[0]["solved"]:
            control[k], q = independent(calc, prev[1], shifted[k].get(99, (None,None))[1])
            save_field(save, f"control-{k}-99", q)
    return summarize(paths, four, shifted, direct, plain, control)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--states", type=Path)
    cli.add_argument("--save", type=Path)
    args = cli.parse_args()
    arc.write(args.out, study(args.states, args.save))
