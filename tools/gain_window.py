"""Continue selective E/I cycles in orientation gain, without retuning drive."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.special import expit
from drive_sensitivity import ROOT, settle, stimulus, symbols

GAIN = np.linspace(0,2,81)


def candidates():
    rows=json.loads((ROOT/"reports/drive-sensitivity.json").read_bytes())["rows"]
    return [r for r in rows if all(
        f["periodic"].get("order")==1 and
        (1 if f["hz"]==11 else -1)*f["periodic"]["rule"]["rate_per_s"]>0
        for f in r["frequencies"])]


def growth(rows,hz,n,start):
    """One-period log spectral radius, all 152 nonzero spatial representatives."""
    _,ge,gi,h2=symbols()
    # Compress the tensor orientation to a single channel. Keeping it at g=0
    # adds a decoupled eigenvalue -1/12 per ms, below the leading E/I rate.
    ge,gi,h=[x[None,None,1:,None] for x in (ge,gi,np.sqrt(h2))]
    gain=GAIN[None,:,None,None]
    x=start.copy()
    dt=1000/(hz*n)
    pulses=stimulus(rows,n)
    v=np.broadcast_to(np.eye(3)[:,None,None,None,:],(3,len(rows),len(GAIN),152,3)).copy()

    def inc(u,w,j):
        e,i=u
        a,b=expit(10*e-8.5*i-2+pulses[j]),expit(12*e-3*i-3.5)
        du=np.array([(a-e)/10,(b-i)/20])
        da,db=[(p*(1-p))[:,None,None,None] for p in (a,b)]
        de,di,q=w
        exc,inh=ge*de,gi*di
        return du,np.array([(da*(10*exc-8.5*inh+gain*h*q)-de)/10,
                            (db*(12*exc-3*inh)-di)/20,(h*exc-q)/12])

    for j in range(0,n*2,2):
        a,b=inc(x,v,j)
        c,d=inc(x+.5*dt*a,v+.5*dt*b,j+1)
        e,f=inc(x+.5*dt*c,v+.5*dt*d,j+1)
        p,q=inc(x+dt*e,v+dt*f,j+2)
        x+=dt/6*(a+2*c+2*e+p)
        v+=dt/6*(b+2*d+2*f+q)
    largest=abs(np.linalg.eigvals(np.moveaxis(v,0,-2))).max(axis=(-1,-2))
    return hz*np.log(largest),np.max(abs(x-start),axis=0)


def study(n):
    rows=candidates()
    result=[dict(index=r["index"],drive=r["drive"],tonic=r["tonic"],tests={}) for r in rows]
    for label in ["11","40","80","constant"]:
        hz=10 if label=="constant" else int(label)
        trial=rows if label!="constant" else [dict(r,drive=0,tonic=r["mean_input"]) for r in rows]
        state=settle(hz,trial,n,seconds=12)
        rates,closure=growth(trial,hz,n,state[-1,:,0].T)
        for j,r in enumerate(result):
            defect=max(float(closure[j]),float(abs(np.diff(state[-9:,j,0],axis=0)).max()))
            r["tests"][label]=dict(closure=defect,rate_per_s=rates[j].tolist() if defect<1e-7 else None)
            print(n,label,r["index"],"defect",round(defect,9),"growing indices",
                  np.flatnonzero(rates[j]>0)[:2] if defect<1e-7 else None,flush=True)
    return result


def report():
    trials=[study(n) for n in (128,256)]
    return dict(format="orientation-gain-window-v1",model_family="rule_orientation_reduced_hybrid",
                source_key="coupled_protocol_v1_drive_sensitivity",
                implementation_status="exploratory_floquet_gain_scan",public_claim_level="diagnostic",
                rights_status="generated_metrics_only",calibration_claim_allowed=False,
                gains=GAIN.tolist(),steps=[128,256],trials=trials)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    args.out.write_text(json.dumps(report(),indent=2,allow_nan=False)+"\n",
                        encoding="utf-8",newline="\n")
