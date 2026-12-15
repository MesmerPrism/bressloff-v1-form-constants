"""Unforced onset in scalar and orientation fields on periodic lattice domains."""
import argparse
import base64
import functools
import json
import os
from pathlib import Path
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key]="1"

import numpy as np
from scipy.fft import rfft2,irfft2
from scipy.optimize import minimize_scalar
from scipy.signal import resample
from scipy.special import i0e

KINDS=("bulk","odd","even")
ANGLES=(90,45,120)
SEEDS=(11,23,37,53)
EPS=.012


@functools.lru_cache(None)
def local(m,kernel="wrapped"):
    if m==1:
        return np.ones((1,1))
    p=np.fft.fftfreq(m)*m
    if kernel=="wrapped":
        w=np.exp(-2*(p*np.deg2rad(20))**2)-np.exp(-2*(p*np.deg2rad(60))**2)
    elif kernel=="finite":
        # Integrate the difference of Gaussians over one axial interval.
        # A common prefactor cancels in W_p / W_1.
        x,g=np.polynomial.legendre.leggauss(192)
        a,b=np.deg2rad([20.,60.])
        phi=x*np.pi/2
        w=np.cos(np.outer(2*p,phi))@(g*(np.exp(-.5*(phi/a)**2)/a-np.exp(-.5*(phi/b)**2)/b))
    else:
        raise ValueError(kernel)
    return np.fft.ifft(w/w[1]).real[(np.arange(m)[:,None]-np.arange(m))%m]


@functools.lru_cache(None)
def spread():
    x,w=np.polynomial.legendre.leggauss(96)
    return x*np.pi/3,w/2


def lateral(kind,m,x,y):
    if kind=="bulk":
        a=(x*x+y*y)/4
        return np.array([.2*(i0e(a)-i0e(9*a))])
    phi=np.arange(m)*np.pi/m
    offsets,weights=spread() if kind=="even" else (np.array([0.]),np.array([1.]))
    angles=phi[:,None]+offsets
    a=.5*(x*np.cos(angles)+y*np.sin(angles))**2
    return .2*((np.exp(-a)-np.exp(-9*a))@weights)


def symbol(kind,m,x,y,kernel="wrapped"):
    return local(m,kernel)+np.diag(lateral(kind,m,x,y))


@functools.lru_cache(None)
def critical(kind,m,kernel="wrapped"):
    peak=minimize_scalar(lambda q:-np.linalg.eigvalsh(symbol(kind,m,q,0.,kernel))[-1],
                         bounds=(.05,3.),method="bounded",options={"xatol":1e-10})
    return float(peak.x),float(-1/peak.fun)


def setup(kind,angle,n=9,m=24,cells=1,bias=0.,scale=1.,kernel="wrapped"):
    if kind not in KINDS or angle not in ANGLES or n<9 or m%24 or cells<1:
        raise ValueError("Unsupported lattice or resolution")
    m=1 if kind=="bulk" else m
    q,onset=critical(kind,m,kernel)
    return dict(kind=kind,angle=angle,n=n*cells,m=m,cells=cells,bias=bias,scale=scale,kernel=kernel,
                critical_q=q,critical_mu=onset)


def wave(c,i,j):
    a=np.deg2rad(c["angle"])
    q=c["critical_q"]*c["scale"]/c["cells"]
    return q*(i+j*np.cos(a)),q*j*np.sin(a)


def build(c):
    n,m=c["n"],c["m"]
    diag=np.array([[lateral(c["kind"],m,*wave(c,i,j)) for j in range(n//2+1)]
                   for i in np.rint(np.fft.fftfreq(n)*n)])
    # Symmetrize self-conjugate columns for even spatial size.
    if n%2==0:
        diag[:,n//2]=(diag[:,n//2]+diag[(-np.arange(n))%n,n//2])/2
    return local(m,c["kernel"]),diag


def step(u,k,mu,dt,bias):
    local_matrix,diagonal=k
    def rhs(state):
        y=np.tanh(state)
        if bias:
            y/=1-bias*y
        response=irfft2(rfft2(y,axes=(1,2))*diagonal,s=y.shape[1:3],axes=(1,2))
        return -state+mu*(response+(y@local_matrix if y.shape[-1]>1 else y))
    return u+dt*rhs(u+dt*.5*rhs(u))


def classify(amps,angle):
    v=sorted(amps,reverse=True)
    if v[0]<=1e-12:
        return "unresolved"
    if v[1]<=.15*v[0]:
        return "roll"
    if v[-1]>=.8*v[0]:
        return {90:"square",45:"rhombus",120:"hexagonal"}[angle]
    return "mixed"


def initial(c,seeds):
    # Paired refinement starts from the same spatial and angular noise realization.
    base=9*c["cells"]
    m=1 if c["m"]==1 else 24
    u=1e-4*np.stack([np.random.default_rng(s).standard_normal((base,base,m)) for s in seeds])
    for axis,n in enumerate([c["n"],c["n"],c["m"]],1):
        if n!=u.shape[axis]:
            u=resample(u,n,axis=axis)
    return u


def star(c):
    k=c["cells"]
    for i,j in [(k,0),(0,k)]+([(-k,-k)] if c["angle"]==120 else []):
        x,y=wave(c,i,j)
        vals,u=np.linalg.eigh(symbol(c["kind"],c["m"],x,y,c["kernel"]))
        phi=2*(np.arange(c["m"])*np.pi/c["m"]-np.arctan2(y,x))
        ref=np.sin(phi) if c["kind"]=="odd" else np.cos(phi)
        vec=u[:,-1]*np.sign(u[:,-1]@ref)
        yield i,j,vec,float(vals[-1])


def spectrum(u,c):
    return np.fft.fft2(u,axes=(1,2))/c["n"]**2


def projection(z,axes):
    return np.stack([z[:,i,j]@v for i,j,v,_ in axes],axis=-1)


def sample(c,u,axes):
    z=spectrum(u,c)
    coeff=projection(z,axes)
    power=np.sum(abs(z)**2,axis=-1)
    power[:,0,0]=0
    spatial=power.sum(axis=(1,2))
    share=2*np.sum(abs(coeff)**2,axis=-1)/np.maximum(spatial,1e-50)
    return z,coeff,power,spatial,share


def dominant(c,power,z):
    n=c["n"]
    i,j=np.unravel_index(power.argmax(),power.shape)
    i,j=[int(t if t<=n//2 else t-n) for t in (i,j)]
    if i<0 or (i==0 and j<0):
        i,j=-i,-j
    x,y=wave(c,i,j)
    phi=2*(np.arange(c["m"])*np.pi/c["m"]-np.arctan2(y,x))
    a,b=abs(z[i,j]@np.cos(phi))**2,abs(z[i,j]@np.sin(phi))**2
    parity="bulk" if c["m"]==1 else ("even" if a>9*b else "odd" if b>9*a else "mixed")
    return dict(mode=[i,j],q=float(np.hypot(x,y)),parity=parity,
                azimuth_deg=float(np.rad2deg(np.arctan2(y,x))%180))


def preview(u):
    # Signed first angular moment, plus the sine component for orientation fields.
    m=u.shape[-1]
    a=u@np.cos(2*np.arange(m)*np.pi/m)/m
    b=u@np.sin(2*np.arange(m)*np.pi/m)/m
    scale=max(float(np.hypot(a,b).max()),1.e-30)
    raw=np.rint(np.stack([a,b],-1)*127/scale).astype(np.int8)
    return dict(scale=scale,xy_i8=base64.b64encode(raw.tobytes()).decode("ascii"))


def run(c,eps,seeds,end=1800,dt=1.):
    if end<32 or dt not in (1.,.5):
        raise ValueError("Run must include 32 time units")
    u=initial(c,seeds)
    k=build(c)
    axes=list(star(c))
    mu=c["critical_mu"]*(1+eps)
    z0=projection(spectrum(u,c),axes)
    trace=[]
    for t in range(int(end/dt)+1):
        time=t*dt
        if time in {0,32,200,600,1200,end-200,end}:
            z,coeff,power,spatial,share=sample(c,u,axes)
            if time==32:
                slope=np.log(np.linalg.norm(coeff,axis=1)/np.linalg.norm(z0,axis=1))/32
            if time==end-200:
                prev=u.copy()
            trace.append((int(time),np.sqrt(spatial/c["m"])))
        if time<end:
            u=step(u,k,mu,dt,c["bias"])
    result=[]
    for s,seed in enumerate(seeds):
        amps=np.abs(coeff[s])/np.sqrt(c["m"])
        family=classify(amps,c["angle"])
        if trace[-1][1][s]<.001:
            family="unresolved"
        elif share[s]<.8:
            family="off-star"
        phase=None
        if family=="hexagonal":
            phase=float(np.angle(np.prod(coeff[s]),deg=True))
        change=None
        if end>=200:
            change=float(np.linalg.norm(u[s]-prev[s])/max(np.linalg.norm(u[s]),1e-30))
        result.append(dict(seed=seed,early_rate=float(slope[s]),rms=[float(x[s]) for _,x in trace],
                           times=[t for t,_ in trace],family=family,amplitudes=amps.tolist(),
                           star_share=float(share[s]),phase_deg=phase,last_change=change,
                           dominant=dominant(c,power[s],z[s]),field=preview(u[s])))
    return result


def experiments():
    for kind in KINDS:
        for angle in ANGLES:
            c=setup(kind,angle)
            yield "below",c,-EPS,SEEDS,400,1.
            yield "primary",c,EPS,SEEDS,1800,1.
            yield "stronger",c,2*EPS,SEEDS[:2],1200,1.
            yield "time",c,EPS,SEEDS[:2],1800,.5
            yield "space",setup(kind,angle,n=13),EPS,SEEDS[:2],1800,1.
            if kind!="bulk":
                yield "orientation",setup(kind,angle,m=48),EPS,SEEDS[:2],1800,1.
        yield "larger",setup(kind,90,cells=3),EPS,SEEDS[:2],1800,1.
        for b in (-.12,.12):
            yield "asymmetry",setup(kind,120,bias=b),EPS,SEEDS[:2],1800,1.
        if kind!="bulk":
            for angle in ANGLES:
                yield "finite",setup(kind,angle,kernel="finite"),EPS,SEEDS,1800,1.
                for scale in (.95,1.05):
                    yield "detuned",setup(kind,angle,scale=scale,kernel="finite"),EPS,SEEDS[:2],1800,1.


def report():
    trials=[]
    for label,c,eps,seeds,end,dt in experiments():
        rows=run(c,eps,seeds,end,dt)
        print(label,c["kind"],c["angle"],[r["family"] for r in rows],flush=True)
        trials.append(dict(test=label,domain=c,excess=eps,end=end,dt=dt,runs=rows))
    return dict(format="bressloff-emergence-v1",model_family="bressloff_orientation_hypercolumn",
                source_key="bressloff-2001",implementation_status="spectral_field_from_noise",
                public_claim_level="diagnostic",rights_status="generated fields and metrics only",
                calibration_claim_allowed=False,trials=trials)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    args.out.write_text(json.dumps(report(),indent=2,allow_nan=False)+"\n",encoding="utf-8",newline="\n")
