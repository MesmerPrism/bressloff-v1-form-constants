"""Path and step controls for the separated 81-site small-X endpoints."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import bressloff_endpoint as ep
from bressloff_endpoint import b
import numpy as np


FORWARD = tuple(i/800 for i in range(64,81))
REVERSE = FORWARD[-1:-6:-1]


def starts():
    direct=ep.original(b.Solver(b.Hexagon("even",45,48)),"small")
    for n in (63,81):
        h=b.Hexagon("even",n,48)
        calc=b.Solver(h)
        direct={e:calc.correct(b.interpolate(direct[e],h.mode.shape),e).u for e in (.08,.10)}
        print("Independent fixed gain restart",n,flush=True)
    return direct


def follow(u,gains):
    h=b.Hexagon("even",81,48)
    calc=b.Solver(h)
    path={gains[0]:u}
    for i,e in enumerate(gains[1:],1):
        p=path[gains[i-1]]
        if i>=2:
            p=p+(p-path[gains[i-2]])*((e-gains[i-1])/(gains[i-1]-gains[i-2]))
        try:
            point=calc.correct(p,e)
        except ArithmeticError as err:
            if gains!=REVERSE:
                raise
            return path,dict(excess=e,reason=str(err))
        path[e]=point.u
        print("path",gains[1],e,point.x/point.y,flush=True)
    return path,None


def compare(first,second):
    h=b.Hexagon("even",81,48)
    rows=[]
    for e in sorted(first.keys()&second.keys()):
        u,v=first[e],second[e]
        a,c=b.observe(h,u,e),b.observe(h,v,e)
        # Compare different paths, with the second path as the denominator.
        delta=ep.compare(u,v,a,c)
        # A translation can change phase but preserves the magnitudes of
        # all angular components of every spatial Fourier coefficient.
        x,y=np.fft.fft2(u,axes=(0,1)),np.fft.fft2(v,axes=(0,1))
        lower=float(np.linalg.norm(abs(x)-abs(y))/np.linalg.norm(y))
        rows.append(dict(excess=e,first=a,second=c,difference=delta,
                         translation_lower_bound=lower))
    return rows


def study(jobs):
    direct=starts()
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        fine=pool.submit(follow,direct[.08],FORWARD)
        reverse=pool.submit(follow,direct[.1],REVERSE)
        regular=pool.submit(follow,direct[.08],FORWARD[::2])
        refined,_=fine.result()
        back,stop=reverse.result()
        standard,_=regular.result()
    reference=json.loads((b.ROOT/"reports/bressloff-endpoint.json").read_bytes())
    original=next(a for a in reference["arms"] if a["arm"]=="small")
    earlier={row["excess"]:row["fields"][-1] for row in original["rows"]}
    steps=compare(standard,refined)
    for row in steps:
        old=earlier[row["excess"]]
        row["from_six_ratio_change"]=abs(row["first"]["ratio"]-old["ratio"])
    return dict(format="bressloff-paths-v1",model_family="bressloff_orientation_hypercolumn",
                source_key="bressloff-2001",source_url="https://doi.org/10.1098/rstb.2000.0769",
                implementation_status="same grid refined gain and reverse path checks",
                public_claim_level="conditional numerical diagnostic",calibration_claim_allowed=False,
                rights_status="generated summary metrics only",reference=reference["format"],
                n=81,m=48,bias=.01,kernel="finite",kind="even",arm="small",
                excess="mu/mu_c - 1",step=.00125,controls=steps,
                paths=compare(refined,back),reverse_stop=stop)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--jobs",type=int,choices=(1,2),default=1)
    args=cli.parse_args()
    result=study(args.jobs)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_bytes((json.dumps(result,indent=2,allow_nan=False)+"\n").encode())
