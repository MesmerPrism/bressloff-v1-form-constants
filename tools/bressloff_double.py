"""One antiperiodic sector of the oversampled 99-mode Figure 38 restart."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.fft import ifft2, irfft2, rfft2
from bressloff_emergence import lateral, wave
from bressloff_sidebands import Block
import bressloff_oversample as op
from bressloff_oversample import b
import bressloff_oversample_stability as spec


class Half(Block):
    """Reuse the real Fourier block with the shifted response and a finite band."""
    def __init__(self,a,u):
        h=a.h
        if a.p<=h.n or h.c["kind"]!="even" or b.relative(b.even(u),u)>1.e-12:
            raise ValueError("Expected the inversion-centered oversampled even branch")
        self.root=np.sqrt(b.response(a.lift(u),h.bias)[1])
        self.sheet=SimpleNamespace(shape=self.root.shape,size=self.root.size,mu=a.mu)
        self.local=h.local
        r=h.n//2
        # Half-index shift pairs -r-1 with r. Both band edges are needed.
        i,j=np.arange(-r-1,r+1),np.arange(-r,r+1)
        self.indices=np.ix_(i,j)
        self.diagonal=np.array([[lateral("even",h.m,*wave(h.c,x+.5,y))
                                 for y in j] for x in i])

    def action(self,v):
        w=self.multiply(v)[self.indices]
        z=np.zeros_like(v)
        z[self.indices]=w@self.local+self.diagonal*w
        return self.sheet.mu*self.multiply(z)-v


def expand(v, imag=False):
    p=v.shape[0]
    phase=np.exp(1j*np.pi*np.arange(p)/p)[:,None,None]
    z=phase*ifft2(v,axes=(0,1),norm="ortho")
    y=z.imag if imag else z.real
    return np.concatenate([y,-y])


def full_rhs(a):
    """Direct nonlinear operator on a two-cell strip, including even and odd modes."""
    h=a.h
    r=h.n
    shape=(2*r+1,r,h.m)
    ks=np.rint(np.fft.fftfreq(2*r+1)*(2*r+1))
    diag=np.array([[lateral("even",h.m,*wave(h.c,i/2,j))
                    for j in range(r//2+1)] for i in ks])

    def rhs(z):
        f=b.interpolate(b.response(z,h.bias)[0],shape)
        y=f@h.local+irfft2(rfft2(f,axes=(0,1))*diag,s=shape[:2],axes=(0,1))
        return a.mu*b.interpolate(y,z.shape)-z
    return rhs


def study(u):
    h=b.Hexagon("even",99,48)
    a=op.Padded(h,297)
    obs=spec.observe(a,u)
    spec.check_reference(obs,spec.references()["restart",297])
    blk=Half(a,u)
    rate,err,v=blk.leading()
    print("eigenpair",rate,err,flush=True)
    physical=max((expand(v),expand(v,True)),key=np.linalg.norm)/np.tile(blk.root,(2,1,1))
    lift_error=b.relative(b.interpolate(b.interpolate(physical,(199,99,48)),physical.shape),physical)
    base=np.tile(a.lift(u),(2,1,1))
    rhs=full_rhs(a)
    base_error=float(np.max(abs(rhs(base))))
    du=physical*(1.e-5/np.max(abs(physical)))
    diff=(rhs(base+du)-rhs(base-du))/2
    check=float(np.linalg.norm(diff-rate*du)/np.linalg.norm(du))
    if not (base_error<5.e-12 and lift_error<1.e-8 and check<1.e-8 and abs(rate)>10*max(check,err)):
        raise ArithmeticError((rate,err,lift_error,base_error,check))
    return dict(format="bressloff-double-v1",model_family="bressloff_orientation_hypercolumn",
                source_key="bressloff-2001",source_url="https://doi.org/10.1098/rstb.2000.0769",
                implementation_status="one antiperiodic sector of the oversampled Jacobian",
                public_claim_level="conditional numerical diagnostic",calibration_claim_allowed=False,
                rights_status="generated summary metrics only",kind="even",kernel="finite",bias=.01,
                cell_degrees=120,cells=[2,1],shift=[.5,0.],excess=.10,n=99,p=297,m=48,
                retained=[199,99],response=[594,297],field=obs,rate=rate,eigen_residual=err,
                lift_error=lift_error,base_residual=base_error,finite_difference_residual=check,
                seed=42,amplitude=1.e-5,reference="bressloff-oversample-stability-v1")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--field",type=Path,required=True,help="Path to restart-297.npy")
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    op.st.arc.write(args.out,study(np.load(args.field,allow_pickle=False)))
