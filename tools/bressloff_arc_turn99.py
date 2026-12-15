"""Follow the native, shifted 99-site fields on the inversion-even cell."""
import argparse
import json
from pathlib import Path
import tempfile

import bressloff_arc_mirror as mirror
from bressloff_arc_mirror import st, grid, b
from bressloff_arc import Arc, match_gain, solve_from
import numpy as np


RESTART = (.0007, .0007, .00035, .0001, .00005, .00005, .000025, .000025,
           .0000125, .0000125, .0000125)
MIRROR = (.0007, .0007, .00035, .0001, .00005, .0001, .00005)
RETURN = (.0007, .0007, .0007, .0002, .00015, .0001, .00005)


def walk(solver, u, steps):
    points = [solve_from(solver, u)]
    for h in steps:
        w,t = points[-1]
        q,d = solver.advance(w, t, h)
        if abs(t@(q-w)-h)>1.e-13 or t@d<.8:
            raise ArithmeticError("Unresolved plane or poorly aligned tangent")
        print(h, q[-1], d[-1], flush=True)
        points.append((q,d))
    return points


def meet(solver, left, right):
    """Correct the second path onto the final normal plane of the first."""
    w,t = left
    q,d = right
    gap = t@(q-w)
    if not (gap>0 and d@t<-.8):
        raise ValueError("Expected opposing paths on either side of the join")
    return solver.advance(q, -t, gap)


def signed_mirror(u, direction):
    return float((u-mirror.reflect(u)).ravel()@direction/np.linalg.norm(u))


def describe(solver, path, direction):
    rows = []
    for i,(w,t) in enumerate(path):
        r = st.shifted_observation(solver.calc.h, solver.field(w), float(w[-1]))
        r["signed_mirror"] = signed_mirror(solver.field(w),direction)
        r.update(de_ds=float(t[-1]), tangent_error=solver.tangent_error(w,t))
        if not (r["tangent_error"]<1.e-8 and abs(np.linalg.norm(t)-1)<1.e-10):
            raise ArithmeticError("Unresolved tangent")
        if i:
            u,v = path[i-1]
            r.update(step=float(v@(w-u)), alignment=float(v@t))
            if not (r["step"]>0 and r["alignment"]>.8):
                raise ArithmeticError("Unexpected direction change")
        rows.append(r)
    return rows


def summary(solver, left, right, other, join, compared, reverse):
    source = solver.field(other[0][0])
    direction = (source-mirror.reflect(source)).ravel()
    direction /= np.linalg.norm(direction)
    w,t = left[-1]
    q,d = join
    error = b.relative(solver.field(q), solver.field(w))
    check = dict(relative_l2=error, alignment=float(t@d), excess_difference=float(abs(q[-1]-w[-1])),
                 plane_error=float(abs(t@(q-w))), field=describe(solver,[join],direction)[0])
    if not (error<1.e-8 and t@d<-.99999 and check["plane_error"]<1.e-13):
        raise ArithmeticError("No matching field and tangent")
    branch = describe(solver, left+[(u,-v) for u,v in reversed(right)],direction)
    if not (all(r["de_ds"]<0 for r in branch[:len(left)-1])
            and all(r["de_ds"]>0 for r in branch[len(left)-1:])):
        raise ArithmeticError("Expected one gain minimum")
    comparison = st.shifted_observation(solver.calc.h, compared, float(w[-1]))
    comparison["signed_mirror"] = signed_mirror(compared,direction)
    if not reverse[-2][1][-1] < 0 < reverse[-1][1][-1]:
        raise ArithmeticError("Reverse path missed gain minimum")
    delta = grid.compare(compared, solver.field(w), comparison, branch[len(left)-1])
    return dict(format="bressloff-arc-turn99-v1", model_family="bressloff_orientation_hypercolumn",
                source_key="bressloff-2001", source_url="https://doi.org/10.1098/rstb.2000.0769",
                implementation_status="two-sided continuation of corrected 99-site fields",
                public_claim_level="conditional numerical diagnostic", calibration_claim_allowed=False,
                rights_status="generated summary metrics only", reference="bressloff-arc-mirror-v1",
                n=99, m=48, kind="even", bias=.01, kernel="finite", cell_degrees=120,
                phase="native shifted", turn_indices=[len(left)-2,len(left)-1],
                branch=branch, join=check, return_path=describe(solver, other,direction),
                reverse_check=describe(solver,reverse,direction),
                return_field=comparison, return_comparison=delta)


def study(folder):
    h = st.cell(99)
    solver = Arc(b.Solver(h))
    states = mirror.inputs(folder,99)
    targets = json.loads((b.ROOT/"reports/bressloff-arc-refinement.json").read_bytes())["shifted"][-1]
    for k in ("restart", "returned"):
        grid.check(st.shifted_observation(h,states[k],.1),targets[k]["field"])
    corrected = mirror.mirror_state(states["returned"])
    expected = json.loads((b.ROOT/"reports/bressloff-arc-mirror.json").read_bytes())["rows"][-1]
    grid.check(st.shifted_observation(h, corrected, .1),expected["field"])
    left = walk(solver, states["restart"], RESTART)
    right = walk(solver, corrected, MIRROR)
    other = walk(solver, states["returned"], RETURN)
    join = meet(solver,left[-1],right[-1])
    compared = match_gain(solver, other[2], other[3], float(left[-1][0][-1]))
    reverse = [right[-1]]
    for step in (.000025,.0000125):
        reverse.append(solver.advance(*reverse[-1],step))
    return summary(solver,left,right,other,join,compared,reverse)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--states",type=Path)
    args = cli.parse_args()
    with tempfile.TemporaryDirectory() as work:
        source = args.states
        if source is None:
            source = Path(work)
            st.study(None, source)
        st.arc.write(args.out, study(source))
