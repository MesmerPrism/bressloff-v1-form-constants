"""Which directions dominate after 6,000 time units on tripled 120 degree cells?"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json

import bressloff_emergence as em
from bressloff_competition import peaks
import numpy as np


SEEDS = (11,23,37,53,71,89)
PERIODS = (.95,.975,1.,1.025,1.05)
CASES = [(kind,p,24,0.) for p in PERIODS for kind in ("odd","even")]
CASES += [(kind,p,m,shift) for p in (.95,1.,1.05) for kind in ("odd","even")
          for m,shift in ((48,0.),(24,1/3))]


def domain(kind,p,m):
    c = em.setup(kind,120,n=9,cells=3,m=24,scale=1/p)
    return dict(c,m=m)


def kernel(c,shift):
    local,diag = em.build(c)
    if shift:
        n = c["n"]
        for ii,i in enumerate(np.rint(np.fft.fftfreq(n)*n)):
            for j in range(1,n//2+1):
                diag[ii,j] = em.lateral(c["kind"],c["m"],*em.wave(c,i-shift*j,j))
    return local,diag


def measure(c,u,shift):
    waves = peaks(c,u)[:3]
    for w in waves:
        i,j = w["mode"]
        x,y = em.wave(c,i-shift*j,j)
        w.update(azimuth_deg=float(np.degrees(np.arctan2(y,x))%180),
                 q_ratio=float(np.hypot(x,y)/c["critical_q"]))
    a,b,_ = waves
    diff = abs(a["azimuth_deg"]-b["azimuth_deg"])
    angle = min(diff,180-diff)
    p = a["share"]+b["share"]
    if a["share"]>=.90:
        family = "single"
    elif p<.90 or b["share"]<.20:
        family = "mixed"
    elif abs(angle-40.89339465)<.5:
        family = "oblique"
    elif abs(angle-60)<.5:
        family = "regular"
    else:
        family = "other"
    return dict(family=family,angle=angle,top_two=p,peaks=waves)


def trial(case):
    kind,p,m,shift = case
    c = domain(kind,p,m)
    k = kernel(c,shift)
    mu = c["critical_mu"]*(1+em.EPS)
    seeds = SEEDS[:2] if m==48 or shift else SEEDS
    runs = [dict(seed=s,trace=[]) for s in seeds]
    u = em.initial(c,seeds)
    for t in range(1,6001):
        u = em.step(u,k,mu,1.,0.)
        if t in (1800,3000,6000):
            for r,state in zip(runs,u):
                r["trace"].append(dict(time=t,**measure(c,state,shift)))
    print(case,[r["trace"][-1]["family"] for r in runs],flush=True)
    return dict(kind=kind,period_factor=p,m=m,shift=shift,domain=c,mu=mu,runs=runs)


def report(rows):
    if len(rows)!=len(CASES):
        raise ValueError("Missing trials")
    return dict(format="bressloff-basin-v1",model_family="bressloff_orientation_hypercolumn",
                source_key="bressloff-2001",implementation_status="paired finite-time wave selection",
                public_claim_level="conditional numerical diagnostic",calibration_claim_allowed=False,
                rights_status="generated summary metrics only",excess=em.EPS,dt=1.,
                end=6000,min_pair=.90,min_second=.20,tolerance_deg=.5,trials=rows)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--jobs",type=int,choices=(1,2,3,4),default=1)
    args = cli.parse_args()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        data = report(list(pool.map(trial,CASES)))
    args.out.write_bytes((json.dumps(data,indent=2,allow_nan=False)+"\n").encode())
