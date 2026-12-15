"""Spectrum of the unmodified Rust Dynamics stencil, plus full RK4 probes."""
import argparse
import json
import os
from pathlib import Path
import subprocess

os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
from scipy.special import expit
from scipy.optimize import root,brentq

ROOT=Path(__file__).resolve().parents[1]
DEFAULT=ROOT/"rust-v1-sim"/"target"/"release"/("bressloff-v1.exe" if os.name=="nt" else "bressloff-v1")


def rust(exe,n,m,probe=None):
    command=[str(exe),"bressloff-stencil","weights" if probe is None else "probe",str(n),str(m)]
    env={**os.environ,"RAYON_NUM_THREADS":"1"}
    data=subprocess.run(command,input=json.dumps(probe),text=True,stdout=subprocess.PIPE,env=env,check=True)
    return json.loads(data.stdout)


def sigmoid(u):
    y=np.where(u>4.,1.,np.where(u< -4.,0.,expit(2*u)))
    return y,2*y*(1-y)


def blocks(spec):
    n,m=spec["n"],spec["m"]
    a=np.reshape(spec["angular"],(m,m))/m
    np.fill_diagonal(a,0.)
    lateral=np.zeros((n,n,m))
    for k,taps in enumerate(spec["offsets"]):
        for x,y,w in taps:
            lateral[x,y,k]+=w
    freq=np.fft.fft2(lateral,axes=(0,1)).conj()
    return a+np.eye(m)*freq[...,None]*spec["beta"]


def linear(k,mu,u):
    _,d=sigmoid(u)
    # KD has the spectrum of sqrt(D) K sqrt(D), also for singular D.
    h=mu*k*np.sqrt(np.outer(d,d))
    if abs(h.imag).max()<1.e-12:
        lam=np.linalg.eigvalsh(h.real)[...,-1]-1
    else:
        lam=np.linalg.eigvals(h).real.max(axis=-1)-1
    uniform=lam[0,0]
    lam[0,0]=-np.inf
    return dict(uniform=float(uniform),rate=float(lam.max()),mode=mode(lam))


def mode(power):
    n=len(power)
    i,j=np.unravel_index(power.argmax(),power.shape)
    i,j=[int(t if t<=n//2 else t-n) for t in (i,j)]
    return [-i,-j] if i<0 or (i==0 and j<0) else [i,j]


def summary(field):
    x=field-field.mean(axis=(0,1),keepdims=True)
    power=np.sum(abs(np.fft.fft2(x,axes=(0,1)))**2,axis=-1)
    power[0,0]=0
    return dict(mode=mode(power),rms=float(np.mean(x*x)**.5),
                peak_fraction=float(power.max()/max(power.sum(),1.e-80)))


def equilibrium(k,mu,start):
    a=k[0,0].real
    r=root(lambda u:mu*a@sigmoid(u)[0]-u,start,tol=1.e-11)
    if np.max(abs(r.fun))>1.e-8:
        raise ArithmeticError("Unresolved homogeneous state")
    return r.x


def onset(k):
    u=np.zeros(k.shape[-1])
    for mu in np.arange(.25,30.01,.25):
        x=equilibrium(k,mu,u)
        rates=linear(k,mu,x)
        if max(rates["uniform"],rates["rate"])>=0:
            def f(y):
                r=linear(k,y,equilibrium(k,y,u))
                return max(r["rate"],r["uniform"])
            point=brentq(f,mu-.25,mu,xtol=1.e-10)
            state=equilibrium(k,point,u)
            return point,state,linear(k,point,state)
        u=x
    raise ArithmeticError("No crossing")


def experiment(exe,n,m,probes=True):
    weights=rust(exe,n,m)
    k=blocks(weights)
    if weights["alpha"]!=1:
        raise ValueError("Check decay convention")
    gain,x,first=onset(k)
    result=dict(n=n,m=m,beta=weights["beta"],r0=weights["r0"],critical_mu=gain,
                state_range=[float(x.min()),float(x.max())],onset=first,
                dc_sector_range=np.ptp(np.diag(k[0,0]).real).item(),probes=[])
    if not probes:
        return result
    for frac in (.95,1.05):
        mu=float(frac*gain)
        center=equilibrium(k,mu,x)
        rates=linear(k,mu,center)
        for seed in [11,23]:
            req=dict(center=center.tolist(),mu=mu,seed=seed,amplitude=1.e-5,dt=.08,steps=250)
            response=rust(exe,n,m,req)
            a,b=[np.reshape(response[key],(n,n,m)) for key in ["initial","final"]]
            initial,final=summary(a),summary(b)
            # Project the predicted Fourier mode onto its leading left eigenvector.
            i,j=rates["mode"]
            w,v=np.linalg.eig((mu*k[i,j]*sigmoid(center)[1]-np.eye(m)).T)
            left=v[:,np.argmax(w.real)]
            def amp(z):
                return abs(left@np.fft.fft2(z,axes=(0,1))[i,j])
            observed=float(np.log(amp(b)/amp(a))/(req["steps"]*req["dt"]))
            result["probes"].append(dict(fraction=frac,seed=seed,mu=mu,expected=rates,
                observed=observed,absolute_error=abs(observed-rates["rate"]),initial=initial,final=final))
    return result


def report(exe):
    rows=[]
    for n,m in [(24,12),(32,12),(48,12),(64,12),(48,8),(48,16),(48,24)]:
        row=experiment(exe,n,m,probes=(n in [24,32,48] and m==12))
        print(n,m,row["critical_mu"],row["onset"],flush=True)
        rows.append(row)
    return dict(format="bressloff-stencil-v1",model_family="bressloff_orientation_hypercolumn",
                source_key="bressloff-2002",implementation_status="finite_stencil_onset",
                public_claim_level="diagnostic",rights_status="generated metrics only",
                calibration_claim_allowed=False,dt=.08,steps=250,noise=1.e-5,rows=rows)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--exe",type=Path,default=DEFAULT)
    args=cli.parse_args()
    args.out.write_text(json.dumps(report(args.exe),indent=2,allow_nan=False)+"\n",
                        encoding="utf-8",newline="\n")
