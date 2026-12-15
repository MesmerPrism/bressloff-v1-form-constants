"""Test the inversion-odd spectrum along reconstructed unequal Figure 38 branches."""
import argparse
from collections import defaultdict
from fractions import Fraction
from itertools import product
from pathlib import Path
import json

import numpy as np
from scipy.fft import ifft2,ifftshift
from scipy.sparse.linalg import eigs,LinearOperator

import bressloff_connection as cn
from bressloff_connection import b,pad,s
from bressloff_annulus import Compression
from bressloff_orientation_stability import read
from bressloff_exchange import coefficients


def polynomial():
    """Exact 2 gamma(4 pi/3) - gamma(0) for cos x + b cos(3x)."""
    modes=[(-1,0),(1,0),(-3,1),(3,1)]
    square=defaultdict(Fraction)
    for (i,p),(k,q) in product(modes,repeat=2):
        square[i+k,p+q]+=Fraction(1,4)
    coeff=[Fraction(0) for _ in range(5)]
    for ((i,p),u),((k,q),v) in product(square.items(),repeat=2):
        if i+k==0:
            # 2 cos(4 pi k/3) - 1 equals 1 or -2.
            coeff[p+q]+=u*v*(1 if k%3==0 else -2)
    return coeff


def integrate(beta):
    x=2*np.pi*np.arange(64)/64
    def profile(t):
        return np.cos(t)+beta*np.cos(3*t)
    a=profile(x)**2
    return float(np.mean(a*(2*profile(x-4*np.pi/3)**2-a)))


def overlap():
    coeff=list(map(float,polynomial()))
    steps=[-.2,-.01,0.,.01,.2]
    error=max(abs(np.polynomial.polynomial.polyval(x,coeff)-integrate(x)) for x in steps)
    h=b.Hexagon("even",19,48)
    c=coefficients("even",48,q=h.c["critical_q"])
    u=h.waves[0].reshape(h.mode.shape)[0,0].real
    v=h.waves[1].reshape(h.mode.shape)[0,0].real
    direct=float(np.mean(u**2*(2*v**2-u**2)))
    if not error<1.e-13 or abs(c["gap_constant"]-direct)>1.e-11:
        raise ValueError("Check overlap")
    return dict(toy_polynomial=coeff,samples=steps,max_error=float(error),finite_direct=direct,
                finite_bias_squared=c["gap_bias_squared"],finite_total=h.d,eta=h.eta)


class Odd(Compression):
    """Odd Fourier coefficients represent real perturbations after multiplication by i."""
    def action(self,v):
        odd=.5*(v-v[::-1,::-1])
        y=super().action(odd)
        return .5*(y-y[::-1,::-1])

    def pair(self):
        size=int(np.prod(self.shape))
        mat=LinearOperator((size,size),matvec=lambda z:self.action(z.reshape(self.shape)).ravel(),dtype=float)
        values,vs=eigs(mat,k=2,which="LR",ncv=32,tol=2.e-11,maxiter=180,
                      v0=np.random.default_rng(42).standard_normal(size))
        for i in np.argsort(-values.real):
            lam=values[i]
            v=vs[:,i].real.copy()
            v/=np.linalg.norm(v)
            err=float(np.linalg.norm(mat@v-lam.real*v))
            if not (abs(lam.imag)<1.e-11 and err<1.e-9 and lam.real>0):
                raise ArithmeticError((lam,err))
            yield float(lam.real-1),err,v.reshape(self.shape)


def phase_share(h,amps,delta):
    # The phase derivative is proportional to a sum of sine waves / signed amplitude.
    if min(abs(amps))<1.e-10:
        raise ValueError("Undefined phase at zero amplitude")
    grad=(1/amps)@h.waves.imag
    return float((grad@delta.ravel())**2/((grad@grad)*np.sum(delta**2)))


def probe(a,u,rate,v):
    delta=ifft2(ifftshift(1j*v,axes=(0,1)),axes=(0,1),norm="forward").real
    step=2.e-4/abs(delta).max()
    def diff(t):
        return (pad.independent_rhs(a,u+t*delta)-pad.independent_rhs(a,u-t*delta))/(2*t)
    # Check the full, unprojected equation in physical space.
    rhs=(4*diff(step/2)-diff(step))/3
    obs=float(np.sum(delta*rhs)/np.sum(delta**2))
    defect=float(np.linalg.norm(rhs-rate*delta)/np.linalg.norm(delta))
    return delta,obs,defect


def measure(h,u,e):
    a=pad.Padded(h,h.n*3,e)
    residual=float(np.max(abs(a.rhs(u))))
    independent=float(np.max(abs(pad.independent_rhs(a,u))))
    amp=h.waves.real@u.ravel()/u.size
    x,y,z=amp
    blk=Odd(s.Field(a,u),(0.,0.))
    (rate,err,v),(second,err2,w)=blk.pair()
    trans=max(float(np.linalg.norm(s.Sector.action(blk,t.reshape(blk.shape)).ravel()-t))
              for t in blk.t)
    delta,obs,defect=probe(a,u,rate,v)
    other,obs2,defect2=probe(a,u,second,w)
    row=dict(n=h.n,m=h.m,p=a.p,excess=float(e),x=float(x),y=float(y),z=float(z),
             ratio=float(2*x/(y+z)),product=float(x*y*z),residual=residual,independent=independent,
             rate=rate,eigen_residual=err,finite_difference_residual=defect,
             observed_rate=obs,translation_residual=trans,
             translation_leak=float(np.linalg.norm(blk.st@v.ravel())),
             even_leak=float(np.linalg.norm(cn.even(v))),
             phase_share=phase_share(h,amp,delta),
             second=second,second_error=err2,second_observed=obs2,second_defect=defect2,
             second_share=phase_share(h,amp,other),
             cubic_phase_rate=float(-h.eta*(x*y/z+x*z/y+y*z/x)))
    row["sign"]=s.spec.sign(row)
    return row


def recover(h,branch,target):
    """Use X/Y near the hexagon, Y near the roll, or fixed gain at the splice."""
    x,y,e=target["x"],target["y"],target["excess"]
    guess=cn.arc.seed(h,x,y,e)
    if branch=="splice":
        return cn.Corrector(h).correct(guess.u,e),e
    if branch=="hexagon":
        u,_,_=h.solve(h.c["critical_mu"]*(1+e),h.cubic(e)["cubic_amplitude"])
        return b.even(u),e
    normal,value=([0.,1.],y) if branch=="roll" else ([1.,-target["ratio"]],0.)
    point=cn.constrained(h,guess,normal,value)
    return point.u,point.e


def targets():
    d=read("connection")
    yield 19,"splice",0,d["low"][0]
    for i in [22,26,27,28,32,39,40,46]:
        yield 19,"unequal",i,d["low"][i]
    yield 19,"hexagon",0,d["junction"]["hexagon"]
    for i,q in enumerate(d["roll"]["rows"]):
        yield 19,"roll",i,q
    yield 25,"splice",0,d["low"][0]
    for i in [27,39,40]:
        yield 25,"unequal",i,d["low"][i]
    yield 25,"roll",0,d["roll"]["rows"][0]


def run(work):
    for n,branch,i,q in targets():
        h=b.Hexagon("even",n,48)
        u,e=recover(h,branch,q)
        row=dict(branch=branch,index=i,**measure(h,u,e))
        print(row,flush=True)
        if work:
            pad.st.arc.write(work/f"{n}-{branch}-{i}.json",row)
        yield row


def assemble(rows):
    coeff=overlap()
    lookup={}
    differences=[]
    for r,(n,branch,i,q) in zip(rows,targets(),strict=True):
        x,y,z=r["x"],r["y"],r["z"]
        if not (x*y*z and y+z):
            raise ValueError("Undefined phase")
        cubic=-coeff["eta"]*(x*y/z+x*z/y+y*z/x)
        if not ((n,48,3*n,branch,i)==(r["n"],r["m"],r["p"],r["branch"],r["index"])
                and all(abs(r[k]-q[k])<2.e-8 for k in ("x","y","z","excess"))
                and abs(r["product"]-x*y*z)<1.e-19
                and abs(r["ratio"]-2*x/(y+z))<1.e-12
                and abs(r["cubic_phase_rate"]-cubic)<1.e-12
                and all(0<=r[k]<5.e-12 for k in ("residual","independent"))
                and 0<=r["translation_residual"]<1.e-8
                and all(0<=r[k]<1.e-10 for k in ("translation_leak","even_leak"))
                and 0<=r["phase_share"]<=1+1.e-12 and 0<=r["second_share"]<=1+1.e-12
                and all(0<=r[k]<1.e-9 for k in ("eigen_residual","finite_difference_residual",
                                                 "second_error","second_defect"))
                and r["sign"]==s.spec.sign(r)!="unresolved"
                and r["rate"]>r["second"]
                and abs(r["rate"]-r["observed_rate"])<=r["finite_difference_residual"]+1.e-14
                and abs(r["second"]-r["second_observed"])<=r["second_defect"]+1.e-14):
            raise ValueError(f"Inconsistent state or unresolved rate at {n} {branch} {i}")
        if n>19:
            baseline=lookup[branch,i]
            differences.append(dict(branch=branch,index=i,rate=r["rate"]-baseline["rate"],
                                    excess=r["excess"]-baseline["excess"]))
        lookup[branch,i]=r
    summary=dict(positive_product_max_rate=max(r["rate"] for r in rows if r["product"]>0),
                 negative_product_min_rate=min(r["rate"] for r in rows if r["product"]<0),
                 largest_second=max(r["second"] for r in rows),
                 min_phase_share=min(r["phase_share"] for r in rows),
                 max_second_share=max(r["second_share"] for r in rows),
                 max_nonlinear_defect=max(max(r["finite_difference_residual"],r["second_defect"]) for r in rows),
                 max_translation_residual=max(r["translation_residual"] for r in rows),
                 max_stationary_residual=max(max(r["independent"],r["residual"]) for r in rows),
                 differences_25_minus_19=differences)
    return dict(format="bressloff-triad-v1",model_family="bressloff_orientation_hypercolumn",
                source_key="bressloff-2001",source_url="https://doi.org/10.1098/rstb.2000.0769",
                implementation_status="two inversion-odd rates after removing translations",
                public_claim_level="sampled one-cell phase stability only",rights_status="generated summary metrics only",
                calibration_claim_allowed=False,kernel="finite",bias=.01,kind="even",cell_degrees=120,m=48,
                aperture_nodes=96,samples_per_mode=3,excess="mu / mu_c - 1",time="decay time units",
                reference="bressloff-connection-v1",overlap=coeff,rows=rows,summary=summary)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--work",type=Path,help="Also save each individual row here")
    cli.add_argument("--assemble",action="store_true",help="Recheck saved rows instead of recomputing")
    args=cli.parse_args()
    if args.assemble:
        if not args.work:
            cli.error("--assemble requires --work")
        rows=[json.loads((args.work/f"{n}-{branch}-{i}.json").read_bytes()) for n,branch,i,_ in targets()]
    else:
        rows=list(run(args.work))
    result=assemble(rows)
    print(result["summary"])
    pad.st.arc.write(args.out,result)


if __name__=="__main__":
    main()
