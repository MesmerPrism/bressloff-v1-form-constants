"""Independent nonlinear test using the feedback variable D1 a + D2 b."""
import argparse
import base64
import json
from pathlib import Path
import numpy as np
from scipy.special import expit
from scipy.fft import rfft2, irfft2

from coupled_benchmark import spectrum
from temporal import drive


def symbols():
    x,y = np.meshgrid(np.fft.rfftfreq(32)*2*np.pi,np.fft.fftfreq(32)*2*np.pi)
    def gaussian(s):
        v = np.arange(-3*s,3*s+1)
        w = np.exp(-(v/s)**2)
        return (np.cos(x[...,None]*v)@(w/w.sum()))*(np.cos(y[...,None]*v)@(w/w.sum()))
    h2 = ((np.cos(2*x)-np.cos(2*y))**2+(np.sin(2*x)*np.sin(2*y))**2)/4
    ge = gaussian(2)
    return np.array([ge,gaussian(5),h2*ge])[:,None]


SYMBOLS = symbols()


def initial(seeds):
    u = np.zeros((3,len(seeds),32,32))
    for j,v in enumerate(seeds):
        for k in range(32*32*2):
            v = (1664525*v+1013904223) % 2**32
            u[k%2,j,k//64,k//2%32] = .2+.03*(v/2**32-.5)
    return u


def rhs(u,y,gain=2.):
    e,i,q = u
    v = rfft2(u[:2])
    ge,gi,feedback = irfft2(SYMBOLS*v[[0,1,0]])
    return np.array([(expit(10*ge-8.5*gi+y-2+gain*q)-e)/10,
                     (expit(12*ge-3*gi-3.5)-i)/20, (feedback-q)/12])


def project(sheet,n):
    r = 2*(np.arange(n)+.5)/n-1
    x,y = np.meshgrid(r,r)
    u = (np.log(np.maximum(.02,np.hypot(x,y)))/(2*np.pi)%1)*32
    v = (np.arctan2(y,x)/(2*np.pi)%1)*32
    a,b = u.astype(int)%32, v.astype(int)%32
    dx,dy = u%1,v%1
    return ((1-dy)*((1-dx)*sheet[b,a]+dx*sheet[b,(a+1)%32])
             +dy*((1-dx)*sheet[(b+1)%32,a]+dx*sheet[(b+1)%32,(a+1)%32]))


def simulate(hz,case,n,seeds,seconds=2):
    if n%4 or hz*seconds != round(hz*seconds):
        raise ValueError("Quarter-period frames require a whole number of steps")
    u = initial(seeds)
    y = drive(hz,n,"baseline" if case == "constant" else case,"native")
    if case == "constant":
        y.fill(y.mean())
    dt = 1000/(hz*n)
    start = int(hz*seconds)*n
    frames = []
    for j in range(start+3*n//4+1):
        if j >= start and j%(n//4) == 0:
            frames.append(u[0].copy())
        if len(frames) == 4:
            break
        mid = u+dt*.5*rhs(u,y[2*(j%n)])
        u += dt*rhs(mid,y[2*(j%n)+1])
    sd = np.std(frames,axis=(-1,-2)).mean(0)
    fine = np.mean([[spectrum(project(s,192))[0] for s in f] for f in frames],axis=0)
    sample = np.round(np.clip(frames[0][0],0.,1.)*255).astype(np.uint8)
    return dict(hz=hz,case=case,steps=n,dt_ms=dt,sd=sd.tolist(),fine12=fine.tolist(),
                first_seed_e_at_start_u8=base64.b64encode(sample.tobytes()).decode("ascii"),
                resolved=bool(np.all(sd>=.001)))


def report():
    seeds = [1,2,3,4]
    rows = []
    for case in ["baseline","constant","retinal","adaptation","relay_10","cascade"]:
        for hz in [11,40]:
            for n in [max(128,4*round(500/hz)),max(256,8*round(500/hz))]:
                item = simulate(hz,case,n,seeds)
                print(case,hz,n,np.mean(item["sd"]),flush=True)
                rows.append(item)
    return dict(format="temporal-fields-v1",model_family="rule_orientation_reduced_hybrid",
                source_key="coupled_protocol_v1",implementation_status="nonlinear_input_controls",
                public_claim_level="diagnostic",rights_status="generated_metrics_only",
                calibration_claim_allowed=False,seeds=seeds,start_s=2,phases=[0,.25,.5,.75],
                sd_threshold=.001,checks=rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    args = cli.parse_args()
    args.out.write_text(json.dumps(report(),indent=2,allow_nan=False)+"\n",
                        encoding="utf-8",newline="\n")
