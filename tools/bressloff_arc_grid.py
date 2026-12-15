"""Transfer two 10% small-wave solutions independently to finer spatial grids."""
import argparse
import json
from pathlib import Path

import bressloff_paths as paths
from bressloff_paths import b, ep
import numpy as np


NAMES = ("lower", "restart")
GRIDS = (85, 99)
EXCESS = .10


def reference():
    data = json.loads((b.ROOT/"reports/bressloff-paths.json").read_bytes())
    settings = ("bressloff-paths-v1", 81, 48, .01, "finite", "even", "small")
    if tuple(data[k] for k in ("format", "n", "m", "bias", "kernel", "kind", "arm")) != settings:
        raise ValueError("Unexpected path conditions")
    row, = [r for r in data["paths"] if r["excess"] == EXCESS]
    return dict(lower=row["first"], restart=row["second"], difference=row["difference"],
                translation_lower_bound=row["translation_lower_bound"])


def check(observation, expected):
    if not (observation["excess"] == EXCESS and observation["residual"] < 5.e-13):
        raise ValueError("Incorrect gain or unconverged source")
    for k in ("x", "y", "ratio", "mode_rms", "yz_difference", "mirror_relative_l2"):
        if not np.isclose(observation[k], expected[k], atol=1.e-10, rtol=1.e-8):
            raise ValueError(f"Different 81-site endpoint in {k}")


def phase_bound(a, b):
    za = np.fft.fft2(a, axes=(0, 1))
    zb = np.fft.fft2(b, axes=(0, 1))
    return float(np.linalg.norm(abs(za)-abs(zb))/np.linalg.norm(zb))


def compare(u, v, meta_u, meta_v):
    delta = ep.compare(u, v, meta_u, meta_v)
    # At roundoff the FFT estimate can exceed the direct norm. No
    # positive lower bound is useful for numerically identical fields.
    lower = 0. if delta["field"] < 1.e-12 else phase_bound(u, v)
    return dict(delta, translation_lower_bound=lower)


def source(name, u):
    if u.shape != (81, 81, 48) or u.dtype != np.float64 or not np.isfinite(u).all():
        raise ValueError("Expected finite 81x81x48 float64 field")
    h = b.Hexagon("even", 81, 48)
    if b.relative(b.even(u), u) > 1.e-12:
        raise ValueError("Expected the archived inversion center")
    obs = b.observe(h, u, EXCESS)
    check(obs, reference()[name])
    return obs


def attempt(calc, u, original):
    """Interpolate without fitting phases or amplitudes, then correct at fixed gain."""
    h = calc.h
    predicted = b.interpolate(u, h.mode.shape)
    initial = b.residual(h, predicted, EXCESS)
    print("prolonged", h.n, original["ratio"], initial, flush=True)
    try:
        v = calc.correct(predicted, EXCESS).u
        field = b.observe(h, v, EXCESS)
    except ArithmeticError as error:
        return dict(solved=False, initial_residual=initial, failure=str(error)), None
    delta = ep.compare(u, v, original, field)
    return dict(solved=True, initial_residual=initial, field=field, correction=delta), v


def starts(folder=None):
    if folder is not None:
        return {name: np.load(folder/f"{name}.npy", allow_pickle=False) for name in NAMES}
    direct = paths.starts()
    forward, stop = paths.follow(direct[.08], paths.FORWARD[::2])
    if stop is not None:
        raise ArithmeticError("Forward path did not reach 10%")
    return dict(lower=forward[EXCESS], restart=direct[EXCESS])


def baseline(states):
    row = {name: source(name, states[name]) for name in NAMES}
    pair = compare(states["lower"], states["restart"], row["lower"], row["restart"])
    archived = reference()
    for k in ("field", "wave", "projection", "translation_lower_bound"):
        old = archived[k] if k in archived else archived["difference"][k]
        if not np.isclose(pair[k], old, atol=1.e-10, rtol=1.e-8):
            raise ValueError(f"Different 81-site separation in {k}")
    return dict(n=81, pair=pair, **row)


def paired(trials):
    a, u = trials["lower"]
    c, v = trials["restart"]
    if not (a["solved"] and c["solved"]):
        return None
    return compare(u, v, a["field"], c["field"])


def summarize(initial, trials, staged):
    grids, refinements, same_grid = [], {}, {}
    for n in GRIDS:
        rows = {k: trials[n, k][0] for k in NAMES}
        pair = paired({k: trials[n, k] for k in NAMES})
        grids.append(dict(n=n, pair=pair, **rows))
    for k in NAMES:
        (a, u), (c, v) = (trials[n, k] for n in GRIDS)
        refinements[k] = ep.compare(u, v, a["field"], c["field"]) if a["solved"] and c["solved"] else None
        s, w = staged[k]
        same_grid[k] = compare(v, w, c["field"], s["field"]) if c["solved"] and s["solved"] else None
    return dict(format="bressloff-arc-grid-v1", model_family="bressloff_orientation_hypercolumn",
                source_key="bressloff-2001", source_url="https://doi.org/10.1098/rstb.2000.0769",
                implementation_status="same-gain transfer of two small-wave states",
                public_claim_level="conditional numerical diagnostic", calibration_claim_allowed=False,
                rights_status="generated summary metrics only", reference="bressloff-paths-v1",
                m=48, kind="even", bias=.01, kernel="finite", excess=EXCESS, arm="small",
                normalization="pairs relative to restart, corrections to finer solution, direct vs staged to staged",
                limits=ep.LIMITS, baseline=initial, grids=grids, refinements=refinements,
                via_85={k: staged[k][0] for k in NAMES}, via_85_pair=paired(staged),
                direct_vs_staged=same_grid)


def study(states):
    initial = baseline(states)
    trials = {}
    for n in GRIDS:
        calc = b.Solver(b.Hexagon("even", n, 48))
        for k in NAMES:
            trials[n, k] = attempt(calc, states[k], initial[k])
            print(k, n, trials[n, k][0], flush=True)
    staged = {}
    for k in NAMES:
        row, u = trials[85, k]
        if row["solved"]:
            staged[k] = attempt(calc, u, row["field"])
        else:
            staged[k] = (dict(solved=False, failure="No corrected 85-site field"), None)
    return summarize(initial, trials, staged)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--states", type=Path, help="Reuse lower.npy and restart.npy from a local directory")
    args = cli.parse_args()
    result = study(starts(args.states))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes((json.dumps(result, indent=2, allow_nan=False)+"\n").encode())
