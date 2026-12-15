"""Reflection as a predictor for the third Figure 38 solution."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import bressloff_arc_refinement as st
from bressloff_arc_refinement import b, grid


def reflect(u):
    i,j,k = np.ogrid[:u.shape[0], :u.shape[1], :u.shape[2]]
    return u[i, (-i-j) % u.shape[1], -k]


def mirror_state(u):
    calc = b.Solver(st.cell(u.shape[0]))
    return calc.correct(reflect(u), .10).u


def mismatch(u, v):
    a = (u-reflect(u)).ravel()
    c = (v-reflect(v)).ravel()
    return float((a@c)/(np.linalg.norm(a)*np.linalg.norm(c)))


def record(n, states, v, direct=None):
    if n not in (85, 99):
        raise ValueError("Expected 85 or 99 sites")
    h = st.cell(n)
    def obs(u):
        return st.shifted_observation(h, u, .10) if n==99 else st.validate(u, n)
    ref = json.loads((b.ROOT/"reports/bressloff-arc-refinement.json").read_bytes())
    anchor = ref["four"][0] if n==85 else ref["shifted"][-1]
    source = states["returned"]
    start = reflect(source)
    field = obs(v)
    comparisons = {}
    for k,u in states.items():
        old = obs(u)
        grid.check(old, anchor[k]["field"])
        comparisons[k] = grid.compare(v, u, field, old)
    result = dict(n=n, field=field, initial_residual=b.residual(h, start, .10),
                  correction=b.relative(start,v), reflection_bound=grid.phase_bound(start,v),
                  separation=comparisons, restart_return_cosine=mismatch(states["restart"],source),
                  restart_mirror_cosine=mismatch(states["restart"],v))
    if n==99:
        d = st.validate(direct, n, ref["direct_99"])
        result["vs_direct"] = grid.compare(st.half_cell(v), direct, field, d)
    return result


def summary(rows):
    return dict(format="bressloff-arc-mirror-v1", model_family="bressloff_orientation_hypercolumn",
                source_key="bressloff-2001", source_url="https://doi.org/10.1098/rstb.2000.0769",
                implementation_status="reflection predictor and fixed-gain Newton correction",
                public_claim_level="conditional numerical diagnostic", calibration_claim_allowed=False,
                rights_status="generated summary metrics only", reference="bressloff-arc-refinement-v1",
                m=48, kind="even", bias=.01, kernel="finite", cell_degrees=120, excess=.10,
                reflection="(i,j,k) -> (i,-i-j,-k)", rows=rows)


def inputs(folder, n):
    prefix = "shifted-" if n==99 else ""
    return {k:np.load(folder/f"{prefix}{k}-{n}.npy",allow_pickle=False) for k in st.NAMES}


def study(folder, save=None):
    direct = np.load(folder/"direct-99.npy",allow_pickle=False)
    rows = []
    for n in (85,99):
        states = inputs(folder, n)
        v = mirror_state(states["returned"])
        rows.append(record(n, states, v, direct))
        st.save_field(save, f"mirror-returned-{n}", v)
    return summary(rows)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--states",type=Path)
    cli.add_argument("--save",type=Path)
    args = cli.parse_args()
    with tempfile.TemporaryDirectory() as work:
        source = args.states
        if source is None:
            source = Path(work)
            st.study(None, source)
        st.arc.write(args.out, study(source, args.save))
