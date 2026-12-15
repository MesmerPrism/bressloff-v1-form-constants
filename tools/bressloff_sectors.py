"""Longer periods of the corrected Figure 38 field in a retained Fourier basis."""
import argparse
from math import gcd
import json
from pathlib import Path
import numpy as np
from scipy.fft import fft2, rfft2, irfft2, next_fast_len
from scipy.sparse.linalg import LinearOperator, eigs

from bressloff_emergence import lateral, wave
import bressloff_oversample as op
from bressloff_oversample import b
import bressloff_oversample_stability as spec


def residue(d,i,j):
    if d<2 or not (i%d or j%d):
        raise ValueError("Expected a nonzero sector")
    i,j=min((i%d,j%d),(-i%d,-j%d))
    k=gcd(d,i,j)
    return d//k,(i-d if 2*i>d else i)//k,(j-d if 2*j>d else j)//k


def complete(d):
    return sorted({residue(d,i,j) for i in range(d) for j in range(d) if i or j})


def indices(n,q):
    # Both band edges at a half step are needed to preserve conjugacy.
    k=np.arange(-(n//2)-1,n//2+2)
    return k[np.abs(k+q)<=n/2]


class Field:
    def __init__(self,a,u):
        self.a=a
        self.u=u
        if a.p<2*a.h.n+1 or a.h.c["kind"]!="even" or b.relative(b.even(u),u)>1.e-12:
            raise ValueError("Need a centered even solution on a dense response grid")
        self.slope=b.response(a.lift(u),a.h.bias)[1]
        z=fft2(self.slope,axes=(0,1),norm="forward")
        if np.max(abs(z.imag))>1.e-12 or not np.all(self.slope>0):
            raise ArithmeticError("Expected real slope coefficients and positive slopes")
        self.c=z.real.copy()
        self.cached=None

    def symbol(self,shape):
        # Toeplitz multiplication needs only differences of retained indices.
        # Embed each dimension in a real circular convolution of length >= 2L-1.
        if self.cached is None or self.cached[0]!=shape:
            size=tuple(next_fast_len(2*l-1,real=True) for l in shape[:2])
            x,y=[np.arange(1-l,l) for l in shape[:2]]
            c=np.zeros((shape[2],*size))
            c[:,x[:,None],y]=self.c[np.ix_(x,y)].transpose(2,0,1)
            self.cached=shape,(size,rfft2(c))
        return self.cached[1]


class Sector:
    def __init__(self,field,shift):
        h=field.a.h
        sx,sy=shift
        self.shift=shift
        self.ix,self.iy=indices(h.n,sx),indices(h.n,sy)
        self.shape=len(self.ix),len(self.iy),h.m
        self.size,self.symbol=field.symbol(self.shape)
        self.local=h.local
        self.mu=field.a.mu
        self.diag=np.array([[lateral("even",h.m,*wave(h.c,i+sx,j+sy))
                             for j in self.iy] for i in self.ix])

    def multiply(self,v):
        z=rfft2(v.transpose(2,0,1),s=self.size)
        z*=self.symbol
        w=irfft2(z,s=self.size,overwrite_x=True)
        return w[:,:self.shape[0],:self.shape[1]].transpose(1,2,0).copy()

    def action(self,v):
        y=self.multiply(v)
        return self.mu*(y@self.local+y*self.diag)

    def leading(self):
        # K times the projected positive response derivative has real spectrum,
        # but their product need not be symmetric. Keep the identity shift.
        size=int(np.prod(self.shape))
        mat=LinearOperator((size,size),matvec=lambda v:self.action(v.reshape(self.shape)).ravel(),dtype=float)
        values,vs=eigs(mat,k=1,which="LR",ncv=26,tol=2.e-11,maxiter=180,
                       v0=np.random.default_rng(42).standard_normal(size))
        value=values[0]
        v=vs[:,0].real.copy()
        v/=np.linalg.norm(v)
        err=float(np.linalg.norm(mat@v-value.real*v))
        if not (abs(value.imag)<1.e-11 and err<1.e-9 and value.real>0):
            raise ArithmeticError((value,err))
        return float(value.real-1),err,v.reshape(self.shape)


def source(folder,n):
    if n==99:
        return folder/"restart-297.npy"
    if n==117:
        return folder/"cutoff-117.npy"
    return folder/f"n{n}-m48-p{3*n}.npy"


def load(folder,n):
    report=json.loads((b.ROOT/"reports/bressloff-bandwidth.json").read_bytes())
    ref,=[r for r in report["rows"]+[report["extension"]]
          if (r["n"],r["m"],r["p"],r["aperture_nodes"])==(n,48,3*n,96)]
    u=np.load(source(folder,n),allow_pickle=False)
    a=op.Padded(b.Hexagon("even",n,48),3*n)
    obs=spec.observe(a,u)
    spec.check_reference(obs,ref["field"])
    return Field(a,u)


def key(n,case):
    return "-".join(map(str,(n,*case)))


def solve(field,case):
    d,i,j=case
    blk=Sector(field,(i/d,j/d))
    rate,err,v=blk.leading()
    return dict(n=field.a.h.n,p=field.a.p,d=d,i=i,j=j,rate=rate,eigen_residual=err),v


SHORT=sorted(set().union(*(complete(d) for d in (2,3,4))))
DIRECTIONS=((2,1),(1,-1),(1,0),(0,1),(1,1))
LONG=[(d,i,j) for d in (8,32,128) for i,j in DIRECTIONS]
FINE=complete(2)+[c for c in LONG if c[0]==128]


def task(n,case):
    return dict(n=n,p=3*n,d=case[0],i=case[1],j=case[2])


def check(field,case,row,v):
    from bressloff_sector_probe import probe
    n=field.a.h.n
    if not task(n,case).items()<=row.items() or not (row["eigen_residual"]<1.e-9):
        raise ValueError("Unexpected or unresolved sector")
    d,i,j=case
    shift=i/d,j/d
    x,y=[indices(n,t) for t in shift]
    out=probe(field.a,field.u,shift,x,y,v,row["rate"])
    if not out["finite_difference_residual"]<1.e-8:
        raise ArithmeticError(out)
    return dict(row,**out,sign=spec.sign(dict(row,**out)))


def compute(field,case,work):
    n=field.a.h.n
    label=key(n,case)
    print(label,flush=True)
    file=work/(label+".json")
    vector=work/(label+".npy")
    if file.exists() and vector.exists():
        row=json.loads(file.read_bytes())
        v=np.load(vector,allow_pickle=False)
    else:
        row,v=solve(field,case)
        np.save(vector,v,allow_pickle=False)
        op.st.arc.write(file,row)
    checked=check(field,case,row,v)
    op.st.arc.write(work/"checked"/file.name,checked)
    return checked


def summary(rows):
    by_key={(r["n"],r["d"],r["i"],r["j"]):r for r in rows}
    keys=[(n,*case) for n,cases in CHECKS.items() for case in cases]
    if set(keys)!=set(by_key) or len(keys)!=len(rows):
        raise ValueError("Incomplete or duplicated sector list")
    for r in rows:
        if (not np.isfinite(r["rate"]) or not np.isfinite(r["observed_rate"]) or
                abs(r["observed_rate"]-r["rate"])>r["finite_difference_residual"]+1.e-14 or
                r["p"]!=3*r["n"] or r["sign"]!=spec.sign(r) or
                not r["eigen_residual"]<1.e-9 or not r["finite_difference_residual"]<1.e-8):
            raise ValueError("Invalid sector record")
    prior=json.loads((b.ROOT/"reports/bressloff-double.json").read_bytes())
    match=abs(prior["rate"]-by_key[99,2,1,0]["rate"])
    if not match<1.e-9:
        raise ArithmeticError("Disagreement with the two-cell reference")
    groups=[]
    for n in CHECKS:
        for d in sorted({c[0] for c in CHECKS[n]}):
            cases=complete(d) if d<=4 else [c for c in LONG if c[0]==d]
            samples=[by_key[n,*c] for c in cases]
            best=max(samples,key=lambda r:r["rate"])
            groups.append(dict(n=n,period=d,complete_nonzero=d<=4,
                               tested=len(samples),positive=sum(r["sign"]=="positive" for r in samples),
                               unresolved=sum(r["sign"]=="unresolved" for r in samples),
                               maximum=best["rate"],representative=[best[k] for k in ("d","i","j")]))
    return dict(format="bressloff-sectors-v1",model_family="bressloff_orientation_hypercolumn",
                source_key="bressloff-2001",source_url="https://doi.org/10.1098/rstb.2000.0769",
                implementation_status="Bloch sectors of the corrected oversampled field",
                public_claim_level="conditional numerical diagnostic",calibration_claim_allowed=False,
                rights_status="generated summary metrics only",kind="even",kernel="finite",bias=.01,
                cell_degrees=120,excess=.10,m=48,aperture_nodes=96,seed=42,solver_tolerance=2.e-11,
                reference="bressloff-bandwidth-v1",double_rate_error=match,
                sign_rule="unresolved within ten times the larger eigenpair or finite difference residual",
                groups=groups,rows=[by_key[k] for k in keys])


CHECKS={99:SHORT+LONG,135:SHORT+LONG,171:FINE}


def report(work):
    rows=[json.loads((work/"checked"/(key(n,c)+".json")).read_bytes())
          for n,cases in CHECKS.items() for c in cases]
    return summary(rows)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--states",type=Path,help="Directory from Figure38-bandwidth-fields.zip")
    cli.add_argument("--work",required=True,type=Path,help="Use a fresh folder to recompute all eigenvectors")
    cli.add_argument("--out",type=Path)
    cli.add_argument("--group",choices=["short","long","fine","all","assemble"],default="all")
    cli.add_argument("--n",type=int,choices=[99,135,171])
    args=cli.parse_args()
    args.work.mkdir(exist_ok=True,parents=True)
    if args.group!="assemble":
        if args.states is None:
            cli.error("--states is required to solve or verify fields")
        jobs=[]
        for n,cases in CHECKS.items():
            if args.n is not None and n!=args.n:
                continue
            if args.group=="all":
                jobs.append((n,cases))
            elif args.group=="fine" and n==171:
                jobs.append((n,FINE))
            elif args.group in ("short","long") and n in (99,135):
                jobs.append((n,SHORT if args.group=="short" else LONG))
        if not jobs:
            cli.error("Incompatible resolution and group")
        for n,cases in jobs:
            field=load(args.states,n)
            for case in cases:
                compute(field,case,args.work)
            del field
    if args.group=="assemble" and not args.out:
        cli.error("--out is needed to assemble the report")
    if args.out:
        op.st.arc.write(args.out,report(args.work))
