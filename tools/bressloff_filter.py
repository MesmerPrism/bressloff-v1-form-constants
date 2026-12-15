"""One fixed Gaussian Chebyshev test on the complement of the two translations."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.fft import fft2
from scipy.signal import resample
import bressloff_gaps as g
from bressloff_gaps import s


LOWER,UPPER=-1.02,-.00156
DEGREE=2460
SEED=71002570442540
THRESHOLD=-.0015


def slope_transfer(folder):
    a=np.load(folder/"restart-297.npy",allow_pickle=False)
    b=np.load(folder/"restart-396.npy",allow_pickle=False)
    if a.shape!=b.shape or a.shape!=(99,99,48):
        raise ValueError("Unexpected saved field")
    k=np.arange(-98,99)
    def coefficients(u,p):
        x=resample(resample(u,p,axis=0),p,axis=1)
        return fft2(s.b.response(x,.01)[1],norm="forward")[np.ix_(k,k)]
    errors=[float(np.sum(abs(coefficients(u,297)-coefficients(v,990))))
            for u,v in zip(a.T,b.T,strict=True)]
    return dict(response_grid=990,coefficient_difference=max(errors))


def recurrence(action,q,sq,initial,n):
    def project(x):
        return x-(sq@x)@q
    def step(x):
        return project((2*action(x)-(LOWER+UPPER)*x)/(UPPER-LOWER))
    prev=project(initial)
    v=step(prev)
    for k in range(2,n+1):
        prev,v=v,2*step(v)-prev
        if k%300==0:
            print(k,np.linalg.norm(v),flush=True)
        if not np.all(np.isfinite(v)):
            raise ArithmeticError("Nonfinite polynomial")
    return v


def calculate(folder):
    f=s.load(folder,99)
    blk=g.Limit(f,(0.,0.))
    h=f.a.h
    k=blk.ix
    spectrum=fft2(f.u,axes=(0,1),norm="forward")[np.ix_(k,k)].real
    x,y=s.wave(h.c,*np.meshgrid(k,k,indexing="ij"))
    t=np.stack([spectrum*a[:,:,None] for a in (x,y)]).reshape(2,-1)
    def weight(v):
        return blk.multiply(v.reshape(blk.shape)).ravel()
    st=np.stack([weight(v) for v in t])
    basis=np.linalg.inv(np.linalg.cholesky(t@st.T))
    q,sq=basis@t,basis@st
    err=float(np.linalg.norm(q@sq.T-np.eye(2)))
    def action(v):
        return blk.action(v.reshape(blk.shape)).ravel()-v
    a=np.random.default_rng(SEED).standard_normal(t.shape[1])
    v=recurrence(action,q,sq,a,DEGREE)
    return dict(seed=SEED,degree=DEGREE,lower=LOWER,upper=UPPER,translation_gram_error=err,
                start_norm=float(np.linalg.norm(a)),end_norm=float(np.linalg.norm(v)),
                weighted_norm=float(np.sqrt(v@weight(v))),min_slope=float(f.slope.min()),
                max_slope=float(f.slope.max()),local_lower=float(np.linalg.eigvalsh(h.local)[0]),
                kernel_norm=float(f.a.mu*(np.linalg.norm(h.local,2)+abs(h.diag).max())))


def analyze(p,t):
    if (p["degree"]!=DEGREE or p["seed"]!=SEED or p["lower"]!=LOWER or p["upper"]!=UPPER
            or not p["translation_gram_error"]<1.e-12 or not p["min_slope"]>.05
            or not p["max_slope"]<1.001 or not p["local_lower"]>-.01
            or not p["kernel_norm"]<1.2 or not 0.<p["weighted_norm"]<1.e4
            or not p["start_norm"]>0. or not 0.<p["end_norm"]<1.e4
            or t["response_grid"]!=990 or not 0<=t["coefficient_difference"]<2.e-8):
        raise ValueError("Check polynomial outcome and input budgets")
    delta=2*(THRESHOLD-UPPER)/(UPPER-LOWER)
    amplification=float(np.cosh(DEGREE*np.arccosh(1+delta)))
    defect=1.e-9
    factor=np.sqrt(2/(np.pi*.05))
    ideal=1.e4/amplification
    error=defect*(1+1/delta)
    a=2*np.exp(-.045*(990-98))/(1-np.exp(-.045*990))
    analytic=1/((1-.01**2)*np.cos(1.4)**2)
    alias=99**2*analytic*(2*a+a*a)
    perturbation=1.2*np.sqrt(1.001/.05)*(2.e-8+alias)
    root_cost=1.2*np.sqrt(1.001/.05)*99*np.sqrt(48)*1.e-8*4/(3*np.sqrt(3)*(1-.01**2))
    if not perturbation+root_cost<3.e-5:
        raise ArithmeticError("Increase transfer allowance")
    xy,z=g.vertices(g.w.read("gaps")["rows"])
    root_area=g.partition(xy,z+3.e-5,g.curvature()["used"])
    return dict(format="bressloff-filter-v1",model_family="bressloff_orientation_hypercolumn",
        source_key="bressloff-2001",source_url="https://doi.org/10.1098/rstb.2000.0769",
        rights_status="generated summary metrics only",calibration_claim_allowed=False,
        implementation_status="Gaussian Chebyshev check of the translation complement",
        public_claim_level="conditional numerical diagnostic",n=99,p=297,m=48,aperture_nodes=96,
        kind="even",cell_degrees=120,bias=.01,excess=.10,kernel="finite",
        polynomial=p,transfer=t,threshold=THRESHOLD,amplification=amplification,
        miss_exact=float(factor*ideal),assumed_step_error=defect,
        miss_with_defects=float(factor*(ideal+error)),slope_alias_bound=float(alias),
        transfer_budget=float(perturbation),even_gap=float(-THRESHOLD-perturbation),
        root_gap=float(-THRESHOLD-perturbation-root_cost),
        area_transfer_budget=3.e-5,root_area=root_area)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--states",type=Path)
    cli.add_argument("--work",type=Path,required=True)
    cli.add_argument("--assemble",action="store_true")
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    args.work.mkdir(exist_ok=True,parents=True)
    if not args.assemble:
        if not args.states:
            cli.error("--states is needed to recompute the measurements")
        s.op.st.arc.write(args.work/"filter.json",calculate(args.states))
        s.op.st.arc.write(args.work/"transfer.json",slope_transfer(args.states))
    s.op.st.arc.write(args.out,analyze(*(json.loads((args.work/name).read_bytes())
                                       for name in ("filter.json","transfer.json"))))
