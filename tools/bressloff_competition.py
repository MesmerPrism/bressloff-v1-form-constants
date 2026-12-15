"""Identify the competing spatial waves and extend detuned fine-grid runs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from bressloff_period import domain, em, match, SEEDS
import numpy as np


def peaks(c, u):
    """Count each real wave once. The time integration grids are odd."""
    n = c["n"]
    if n%2 == 0 or u.shape != (n,n,c["m"]):
        raise ValueError("Expected an odd grid and all orientations")
    power = (abs(em.spectrum(u[None], c)[0])**2).sum(axis=2)
    power[0,0] = 0.
    total = power.sum()
    if not total > 1.e-30:
        raise ValueError("No spatial power")
    indices = range(-(n//2),n//2+1)
    waves = []
    for i in range(n//2+1):
        for j in indices:
            if i == 0 and j <= 0:
                continue
            share = (power[i,j]+power[-i,-j])/total
            x,y = em.wave(c,i,j)
            waves.append(dict(mode=[i,j], share=float(share),
                              q_ratio=float(np.hypot(x,y)/c["critical_q"]),
                              azimuth_deg=float(np.rad2deg(np.arctan2(y,x))%180)))
    return sorted(waves, key=lambda a:a["share"], reverse=True)[:6]


def trial(row):
    c = domain(row["kind"], 13, row["period_factor"])
    if c != row["domain"] or [r["seed"] for r in row["runs"]] != list(SEEDS):
        raise ValueError("Reference conditions differ")
    mu = c["critical_mu"]*(1+em.EPS)
    kernel = em.build(c)
    u = em.initial(c, SEEDS)
    runs = [dict(seed=s, trace=[]) for s in SEEDS]
    for t in range(1,36001):
        u = em.step(u,kernel,mu,1.,0.)
        if t in (1800,6000,12000,24000,36000):
            for state, run, ref in zip(u,runs,row["runs"]):
                rhs = match.residual(state,kernel,mu)
                if t == 12000:
                    if (em.preview(state)["xy_i8"] != ref["field"]["xy_i8"] or
                            not np.isclose(rhs,ref["trace"][-1]["field_rhs"],atol=1.e-12,rtol=1.e-6)):
                        raise ValueError("Earlier endpoint mismatch")
                pairs = peaks(c,state)
                angle = abs(pairs[0]["azimuth_deg"]-pairs[1]["azimuth_deg"])
                run["trace"].append(dict(time=t,field_rhs=rhs,peaks=pairs,
                                         separation_deg=min(angle,180.-angle)))
                if t == 36000:
                    run["field"] = em.preview(state)
    print(c["kind"],c["scale"],[r["trace"][-1]["field_rhs"] for r in runs],flush=True)
    return dict(domain=c,kind=c["kind"],mu=mu,period_factor=row["period_factor"],runs=runs)


def report(base,jobs):
    rows = [r for r in base["trials"] if r["n"]==13 and r["period_factor"]!=1.]
    if len(rows) != 4:
        raise ValueError("Missing detuned cases")
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        trials = list(pool.map(trial,rows))
    return dict(format="bressloff-competition-v1", model_family="bressloff_orientation_hypercolumn",
                source_key="bressloff-2001", implementation_status="detuned field spectra through time 36000",
                public_claim_level="conditional numerical diagnostic", calibration_claim_allowed=False,
                rights_status="generated fields and metrics only", excess=em.EPS,dt=1.,trials=trials)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--jobs",type=int,choices=(1,2,3,4),default=1)
    cli.add_argument("--reference",type=Path,default=Path(__file__).resolve().parents[1]
                     /"reports"/"bressloff-period.json")
    args = cli.parse_args()
    data = report(json.loads(args.reference.read_bytes()),args.jobs)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_bytes((json.dumps(data,indent=2,allow_nan=False)+"\n").encode())
