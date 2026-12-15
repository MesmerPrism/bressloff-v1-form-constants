"""Follow the matched Figure 38 states at fixed resolution between 6% and 10%."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import bressloff_beyond as b
import numpy as np


GAINS = tuple(i/400 for i in range(24,41))
CONTROLS = (.06,.08,.10)
GRIDS = (45,63,81)
LIMITS = dict(field=.001,wave=.01,projection=.01)


def coefficient(u):
    """Entire (1,0) Fourier coefficient, one complex value per orientation."""
    return np.fft.fft(u.mean(axis=1),axis=0)[1]/u.shape[0]


def compare(u,v,coarse,fine):
    if coarse["excess"]!=fine["excess"] or u.shape[2]!=v.shape[2]:
        raise ValueError("Compare the same gain and angular grid")
    diff = b.interpolate(u,v.shape)-v
    a = coefficient(diff)
    denom = np.mean(diff**2)
    fraction = 2*np.mean(abs(a)**2)/denom if denom>0 else 0.
    measures = dict(field=float(np.linalg.norm(diff)/np.linalg.norm(v)),
                    wave=float(np.linalg.norm(a)/np.linalg.norm(coefficient(v))),
                    projection=float(abs(coarse["x"]-fine["x"])/abs(fine["x"])))
    return dict(excess=fine["excess"],previous_n=u.shape[0],n=v.shape[0],
                wave_energy_fraction=float(fraction),**measures,
                within=all(measures[k]<=t for k,t in LIMITS.items()))


def prefix(rows):
    last = None
    for row in rows:
        if not row["within"]:
            return dict(last=last,first_miss=row["excess"])
        last = row["excess"]
    return dict(last=last,first_miss=None)


def original(calc,arm):
    path=b.restart(calc,b.anchors(arm))
    saved={}
    for e in b.GAINS:
        if e>GAINS[-1]:
            break
        path.append(calc.advance(*path[-2:],e))
        if e in CONTROLS:
            saved[e]=path[-1].u
    return saved


def walk(calc,start,arm):
    h=calc.h
    path=[start]
    for e in GAINS[1:]:
        if len(path)==1:
            point=calc.correct(start.u,e)
        else:
            point=calc.advance(*path[-2:],e)
        path.append(point)
        print(arm,h.n,e,point.x/point.y,flush=True)
    return path


def branch(arm):
    reference=json.loads((b.ROOT/"reports/bressloff-beyond.json").read_bytes())
    original_rows=next(t[arm] for t in reference["tracks"] if t["n"]==45 and t["m"]==48)
    archive={(45,t["excess"]):t for t in original_rows}
    archive.update({(t["n"],t["excess"]):t for t in reference["checks"] if t["arm"]==arm})
    rows=[dict(excess=e,fields=[],differences=[]) for e in GAINS]
    restarts=[dict(excess=e,relative_l2=0.,grids=[]) for e in CONTROLS]
    previous=None
    errors=[]
    for n in GRIDS:
        h=b.Hexagon("even",n,48)
        calc=b.Solver(h)
        if previous is None:
            direct=original(calc,arm)
        else:
            direct={e:calc.correct(b.interpolate(direct[e],h.mode.shape),e).u for e in CONTROLS}
        start=calc.correct(direct[.06],.06)
        path=walk(calc,start,arm)
        for ix,(p,row) in enumerate(zip(path,rows,strict=True)):
            if p.e!=row["excess"]:
                raise ValueError("Gain mismatch")
            obs=dict(n=n,**b.observe(h,p.u,p.e))
            if previous is not None:
                row["differences"].append(compare(previous[ix].u,p.u,row["fields"][-1],obs))
            row["fields"].append(obs)
            if p.e in direct:
                test=restarts[CONTROLS.index(p.e)]
                delta=b.relative(p.u,direct[p.e])
                test["relative_l2"]=max(test["relative_l2"],delta)
                test["grids"].append(dict(n=n,field=delta,wave=b.relative(coefficient(p.u),coefficient(direct[p.e]))))
            if (n,p.e) in archive:
                old=archive[n,p.e]
                errors.extend(abs(obs[k]-old[k]) for k in ("x","y","ratio","mode_rms"))
        previous=path
    intervals=[dict(n=n,**prefix([r["differences"][i] for r in rows]))
               for i,n in enumerate(GRIDS[1:])]
    return dict(arm=arm,rows=rows,restarts=restarts,archive_max_abs=max(errors),intervals=intervals)


def report(arms):
    return dict(format="bressloff-endpoint-v1",model_family="bressloff_orientation_hypercolumn",
                source_key="bressloff-2001",source_url="https://doi.org/10.1098/rstb.2000.0769",
                implementation_status="matched excess gain resolution study",
                public_claim_level="conditional numerical diagnostic",calibration_claim_allowed=False,
                rights_status="generated summary metrics only",reference="bressloff-beyond-v1",
                kind="even",kernel="finite",bias=.01,m=48,grids=GRIDS,step=.0025,
                excess="mu/mu_c - 1",limits=LIMITS,normalization="relative to the finer grid",
                arms=arms)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--jobs",type=int,choices=(1,2),default=1)
    args=cli.parse_args()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        result=report(list(pool.map(branch,b.ARMS)))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_bytes((json.dumps(result,indent=2,allow_nan=False)+"\n").encode())
