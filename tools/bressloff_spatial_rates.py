"""Spatial refinement of a fixed weak Bloch disturbance of the Figure 38 restart."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import bressloff_longwave as w
from bressloff_sector_probe import probe

s=w.s
SPATIAL=[(n,3*n) for n in (99,117,135,153,171)]
CONTROL=(135,540)
JOBS=SPATIAL[1:]+[CONTROL]
BENCHMARK=.001


def baseline():
    data=w.read("longwave")
    model=data["models"][0]
    if (data["format"],data["m"],data["kind"],data["kernel"],data["excess"],
            data["bias"],data["cell_degrees"],data["aperture_nodes"],model["n"],model["p"])!=(
            "bressloff-longwave-v1",48,"even","finite",.1,.01,120,96,99,297):
        raise ValueError("Unexpected long-wave reference")
    row=dict(model["peak"],p=297,m=48)
    del row["predicted"],row["relative_error"]
    w.validate(row)
    i,j=row["shift"]
    x,y=i-j/2,math.sqrt(.75)*j
    if (row["n"]!=99 or not abs(math.hypot(x,y)-1/128)<1.e-14 or
            not abs(math.degrees(math.atan2(y,x))-row["degrees"])<1.e-10 or
            row["degrees"]!=model["envelope"]["degrees"]):
        raise ValueError("Reference direction or magnitude changed")
    return row


def reference(data,n,p):
    match,=[r for r in data["rows"]+[data["extension"]]
            if (r["n"],r["p"],r["m"],r["aperture_nodes"])==(n,p,48,96)]
    return match


def stationary(states,n,p):
    ref=reference(w.read("bandwidth"),n,p)
    a=s.op.Padded(s.b.Hexagon("even",n,48),p)
    if abs(a.mu-ref["mu"])>1.e-13 or abs(a.h.c["critical_q"]-ref["q"])>1.e-10:
        raise ValueError("Incompatible gain or wavelength")
    u=np.load(states/(ref["key"]+".npy"),allow_pickle=False)
    s.spec.check_reference(s.spec.observe(a,u),ref["field"])
    return a,u


def load(states,n,p):
    a,u=stationary(states,n,p)
    field=s.Field(a,u)
    # All selected shifts have the same number of Fourier indices as u.
    field.symbol(u.shape)
    del field.c,field.slope
    return field


def measure(field):
    base=baseline()
    a=field.a
    shift=tuple(base["shift"])
    blk=s.Sector(field,shift)
    rate,err,v=blk.leading()
    row=dict(n=a.h.n,p=a.p,m=a.h.m,degrees=base["degrees"],shift=list(shift),
             rate=rate,eigen_residual=err,**probe(a,field.u,shift,blk.ix,blk.iy,v,rate))
    row["sign"]=s.spec.sign(row)
    w.validate(row)
    return row


def change(coarse,fine):
    if fine["rate"]==0.:
        return None
    return abs(coarse["rate"]-fine["rate"])/abs(fine["rate"])


def slope_range(states,n,p):
    a,u=stationary(states,n,p)
    slopes=s.b.response(a.lift(u),a.h.bias)[1]
    return dict(n=n,p=p,minimum=float(slopes.min()),maximum=float(slopes.max()))


def radius(error,minimum,maximum):
    """Conditional distance to some eigenvalue using the slope similarity."""
    if not (0<minimum<=maximum and math.isfinite(maximum) and 0<=error and math.isfinite(error)):
        raise ValueError("Invalid sampled slopes or residual")
    return error*math.sqrt(maximum/minimum)


def interval(x,y,rx,ry):
    """Enclose |x-y|/|y| for perturbations bounded by rx and ry."""
    delta=abs(x-y)
    total=rx+ry
    lo=max(0.,delta-total)/(abs(y)+ry) if abs(y)+ry>0 else 0.
    hi=(delta+total)/(abs(y)-ry) if abs(y)>ry else None
    return [lo,hi]


def assemble(rows,slopes):
    by_key={(r["n"],r["p"]):r for r in rows}
    if len(rows)!=len(JOBS) or set(by_key)!=set(JOBS):
        raise ValueError("Missing or repeated spatial-rate measurement")
    base=baseline()
    by_key[SPATIAL[0]]=base
    ranges={(r["n"],r["p"]):r for r in slopes}
    if len(ranges)!=len(slopes) or set(ranges)!=set(by_key):
        raise ValueError("Missing or repeated slope measurement")
    radii={k:radius(by_key[k]["eigen_residual"],v["minimum"],v["maximum"])
           for k,v in ranges.items()}
    data=w.read("bandwidth")
    if (data["format"],data["kind"],data["kernel"],data["excess"],data["bias"],
            data["cell_degrees"],data["cells"])!=("bressloff-bandwidth-v1","even","finite",.1,.01,120,1):
        raise ValueError("Unexpected field reference")
    refs={k:reference(data,*k) for k in by_key}
    first=refs[SPATIAL[0]]
    for key,r in by_key.items():
        w.validate(r)
        ref=refs[key]
        if (set(r)!=set(base) or any(r[k]!=base[k] for k in
                ("m","degrees","shift","phase_pairs","max_perturbation","richardson_ratio"))
                or ref["q"]!=first["q"] or ref["mu"]!=first["mu"]
                or not math.isclose(r["rate_error"],abs(r["rate"]-r["observed_rate"]),abs_tol=1.e-18)
                or not 0<=r["imaginary_residual"]<=r["finite_difference_residual"]):
            raise ValueError("Changed perturbation or inconsistent check")

    fields={(r["source"],r["key"]):r["change"] for r in refs.values() if "source" in r}
    fields.update({(r["source"],r["target"]):r["change"] for r in data["wider_steps"]})
    ext=data["extension"]
    fields[ext["wide_source"],ext["key"]]=ext["wide_change"]
    comparisons=[]
    for gap in (1,2):
        for lo,hi in zip(SPATIAL,SPATIAL[gap:]):
            comparisons.append(("spatial",lo,hi))
    comparisons.append(("response",(135,405),CONTROL))
    changes=[]
    for kind,lo,hi in comparisons:
        x,y=by_key[lo],by_key[hi]
        diff=change(x,y)
        field=fields[refs[lo]["key"],refs[hi]["key"]]
        changes.append(dict(kind=kind,coarse=list(lo),fine=list(hi),rate_difference=y["rate"]-x["rate"],
                            relative_interval=interval(x["rate"],y["rate"],radii[lo],radii[hi]),
                            relative_change=diff,within_rate_benchmark=diff is not None and diff<=BENCHMARK,
                            field_relative_change=field["field"],field_criteria_passed=field["within"]))
    prior=w.read("longwave")["models"][1]["peak"]
    w.validate(prior)
    if prior["n"]!=135:
        raise ValueError("Unexpected angle control")
    angle=dict(n=135,p=405,prior_degrees=prior["degrees"],prior_rate=prior["rate"],
               relative_change=change(prior,by_key[135,405]))
    return dict(format="bressloff-spatial-rates-v1",model_family="bressloff_orientation_hypercolumn",
                source_key="bressloff-2001",source_url="https://doi.org/10.1098/rstb.2000.0769",
                implementation_status="fixed-direction spatial and response refinement of one Bloch rate",
                public_claim_level="conditional numerical diagnostic",calibration_claim_allowed=False,
                rights_status="generated summary metrics only",kind="even",kernel="finite",bias=.01,
                cell_degrees=120,excess=.10,aperture_nodes=96,m=48,q=first["q"],mu=first["mu"],
                references=["bressloff-longwave-v1","bressloff-bandwidth-v1"],reused_n=99,
                shift_magnitude=1/128,seed=42,solver_tolerance=2.e-11,rate_benchmark=BENCHMARK,
                sign_rule=w.read("longwave")["sign_rule"],relative_change_denominator="finer rate magnitude",
                rows=[by_key[k] for k in SPATIAL+[CONTROL]],slopes=[ranges[k] for k in SPATIAL+[CONTROL]],
                spectral_distance_radii=[radii[k] for k in SPATIAL+[CONTROL]],
                comparisons=changes,angle_control=angle)


def checkpoint(work,n,p):
    return work/f"n{n}-p{p}.json"


def run(states,work,assemble_only=False):
    metrics=work/"slopes.json"
    if not assemble_only:
        slopes=[slope_range(states,n,p) for n,p in SPATIAL+[CONTROL]]
        s.op.st.arc.write(metrics,slopes)
        for n,p in JOBS:
            print(n,p,flush=True)
            row=measure(load(states,n,p))
            s.op.st.arc.write(checkpoint(work,n,p),row)
    return assemble([json.loads(checkpoint(work,n,p).read_bytes()) for n,p in JOBS],
                    json.loads(metrics.read_bytes()))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--states",type=Path,help="Extracted Figure38-bandwidth-fields.zip")
    cli.add_argument("--work",required=True,type=Path)
    cli.add_argument("--out",required=True,type=Path)
    cli.add_argument("--assemble",action="store_true",help="Rebuild from the five measured checkpoints")
    args=cli.parse_args()
    if not args.assemble and args.states is None:
        cli.error("--states is required for new measurements")
    s.op.st.arc.write(args.out,run(args.states,args.work,args.assemble))
