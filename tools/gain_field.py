"""Nonlinear follow-up at the midpoint of the widest selective gain interval."""
import argparse
import json
from pathlib import Path
import numpy as np
from temporal_fields import initial, rhs
from temporal import drive, ROOT

SEEDS=[1,2,3,4]


def select(study):
    """Select the widest prefix from zero where all four signs agree at both resolutions."""
    entries=[]
    for a,b in zip(*study["trials"],strict=True):
        if a["index"]!=b["index"]:
            raise ValueError("Gain trials do not align")
        ok=np.ones(len(study["gains"]),bool)
        for row in (a,b):
            for name in ("11","40","80","constant"):
                rates=row["tests"][name]["rate_per_s"]
                if rates is None:
                    ok[:]=False
                    break
                ok &= np.array(rates)*(1 if name=="11" else -1)>0
        count=int(np.cumprod(ok).sum())
        if count:
            entries.append((count,b["index"],b))
    count,idx,b=max(entries)
    return dict(index=idx,drive=b["drive"],tonic=b["tonic"],gain=study["gains"][count//2])


def simulate(params,label,scale):
    hz=11 if label=="constant" else int(label)
    n=scale*max(128,4*round(500/hz))
    dt=1000/(hz*n)
    y=params["tonic"]+params["drive"]/.8*drive(hz,n,"baseline","native")
    if label=="constant":
        y.fill(y.mean())
    u=initial(SEEDS)
    gain=params["gain"]
    samples={2:[],6:[]}
    for j in range(6*hz*n+3*n//4+1):
        block=j//(hz*n)
        if block in samples and j%(hz*n)<n and j%(n//4)==0:
            samples[block].append(u[0].std(axis=(-1,-2)))
        if len(samples[6])==4:
            break
        mid=u+dt*.5*rhs(u,y[2*(j%n)],gain)
        u+=dt*rhs(mid,y[2*(j%n)+1],gain)
    return dict(label=label,steps=n,dt_ms=dt,sd={str(k):np.mean(v,axis=0).tolist()
                                                for k,v in samples.items()})


def report():
    params=select(json.loads((ROOT/"reports/gain-window.json").read_bytes()))
    checks=[]
    for label in ["11","40","80","constant"]:
        for scale in [1,2]:
            result=simulate(params,label,scale)
            print(label,scale,np.round(list(result["sd"].values()),6),flush=True)
            checks.append(result)
    return dict(format="orientation-gain-field-v1",model_family="rule_orientation_reduced_hybrid",
                source_key="coupled_protocol_v1_drive_sensitivity",
                implementation_status="exploratory_selected_gain",public_claim_level="diagnostic",
                rights_status="generated_metrics_only",calibration_claim_allowed=False,
                parameters=params,seeds=SEEDS,threshold=.001,checks=checks)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    args.out.write_text(json.dumps(report(),indent=2,allow_nan=False)+"\n",
                        encoding="utf-8",newline="\n")
