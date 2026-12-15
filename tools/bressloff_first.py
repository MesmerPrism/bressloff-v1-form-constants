"""Bound the first unstable repetition by screening all nonzero Bloch residues."""
import argparse
import json
from pathlib import Path
import math

from bressloff_multicell import Rectangle, Sector
from bressloff_sidebands import sectors
from bressloff_emergence import spread
import numpy as np
from scipy.linalg.lapack import dpotrf


GAP = .020
RESERVE = 1.e-5
INNER = 1.80
OUTER = 12.
KEEP = 14
TOL = 1.e-11


def representatives(limit):
    for d in range(2,limit+1):
        for i,j in sectors(d):
            yield d,i,j,1 if (2*i)%d==(2*j)%d==0 else 2


def diag(points,m):
    offsets,w = spread()
    theta = np.arange(m)[:,None]*np.pi/m+offsets
    a = .5*(points[:,0,None,None]*np.cos(theta)+points[:,1,None,None]*np.sin(theta))**2
    return .2*((np.exp(-a)-np.exp(-9*a))@w)


def outer_check(h,start=INNER):
    if not (h.n==13 and h.m==24 and h.c["angle"]==120 and
            2.5*np.sqrt(.75)*h.c["critical_q"]>INNER and
            np.sqrt(3)*h.n/2*h.c["critical_q"]<OUTER):
        raise ValueError("Check wave number bounds for this grid")
    r,dr = np.linspace(start,OUTER,341,retstep=True)
    theta,da = np.linspace(0,np.pi/h.m,41,retstep=True)
    pts = np.stack((r[:,None]*np.cos(theta),r[:,None]*np.sin(theta)),axis=-1).reshape(-1,2)
    maximum = -np.inf
    for p in np.array_split(pts,30):
        k = h.local+np.eye(h.m)*diag(p,h.m)[:,None,:]
        maximum = max(maximum,float(np.linalg.eigvalsh(k)[:,-1].max()))
    # |dK/dq| <= .2*(1+3)/sqrt(e), ||d²K/dq²|| <= .2*(1+9)
    penalty = (2*dr**2+(2*OUTER**2+.5*OUTER)*da**2)/8
    margin = 1-h.bias**2-h.mu*(maximum+penalty)
    if margin<GAP:
        raise ArithmeticError("Outer shell not separated")
    return dict(sample_max=maximum,radial_step=float(dr),angle_step=float(da),
                interpolation_allowance=float(penalty),minimum_gap=float(margin))


def screen(sheets,shifts):
    """Lower bounds for the congruent stability matrix, one per shift and field."""
    h=sheets[0]
    m,n=h.m,h.n
    q=h.c["critical_q"]
    if any((s.m,s.n,s.c["critical_q"])!=(m,n,q) for s in sheets):
        raise ValueError("Grids must match")
    lattice=np.indices((5,5)).reshape(2,-1).T-2
    xy=(shifts+.5)%1-.5
    waves=(xy[:,None,:]+lattice)@np.array([[q,0.],[-q*.5,q*np.sqrt(.75)]])
    radius2=(waves**2).sum(axis=2)
    order=np.argsort(radius2,axis=1)
    if np.min(np.take_along_axis(radius2,order[:,KEEP:],axis=1))<INNER**2:
        raise ArithmeticError("More low spatial modes needed")
    pick=order[:,:KEEP]
    freq=lattice[pick]
    points=np.take_along_axis(waves,pick[:,:,None],axis=1)
    values=diag(points.reshape(-1,2),m).reshape(-1,KEEP,m)
    k=h.local+values[...,None,:]*np.eye(m)
    ev,vec=np.linalg.eigh(k)
    eig=ev[:,:,-2:].reshape(len(shifts),-1)
    basis=vec[:,:,:,-2:].transpose(0,1,3,2).reshape(len(shifts),-1,m)
    i,j=(freq[:,:,None]-freq[:,None,:]).transpose(3,0,1,2)
    ans=[]
    for s in sheets:
        c=1-s.bias**2
        if c-s.mu*np.max(ev[:,:,-3])<GAP:
            raise ArithmeticError("Angular gap violated")
        v=1/s.root**2-c
        a=GAP-RESERVE
        w=np.fft.fft2(a*v/(a+v),axes=(0,1),norm="forward")
        if abs(w.imag).max()>1.e-13:
            raise ValueError("Expected inversion symmetry")
        matrix=np.einsum("niam,nijm,njbm->niajb",basis.reshape(-1,KEEP,2,m),
                        w.real[i,j],basis.reshape(-1,KEEP,2,m)).reshape(len(shifts),2*KEEP,2*KEEP)
        ii=np.arange(2*KEEP)
        matrix[:,ii,ii]+=c-s.mu*eig
        ans.append(np.minimum(RESERVE,np.linalg.eigvalsh(matrix)[:,0]))
    return np.array(ans)


class Schur:
    """Uniform lower Schur bound after eliminating the outer Fourier shell."""
    def __init__(self,h,cap):
        self.q,self.m=h.c["critical_q"],h.m
        self.mu=h.mu
        lattice=np.indices((h.n,h.n)).reshape(2,-1).T-h.n//2
        x,y=lattice.T
        retain=x*x-x*y+y*y<=cap
        self.freq=lattice[retain]
        start,gap=(2.55,.04) if cap>=9 else (INNER,GAP)
        if (np.sqrt((x*x-x*y+y*y)[~retain].min())-np.sqrt(.75))*self.q<start:
            raise ValueError("Invalid exterior shell")
        # The base field is inversion-even, so Fourier convolution is real.
        c=1-h.bias**2
        v=1/h.root**2-c
        i,j=(self.freq[:,None,:]-self.freq[None,:,:]).transpose(2,0,1)
        def block(field):
            w=np.fft.fft2(field,axes=(0,1),norm="forward")
            if abs(w.imag).max()>1.e-13:
                raise ValueError("Expected inversion symmetry")
            return w.real[i,j].transpose(2,0,1)
        loss=block(v)
        penalty=(block(v*v)-loss@loss)/gap
        length=len(self.freq)
        size=length*h.m
        matrix=np.zeros((length,h.m,length,h.m))
        idx=np.arange(h.m)
        matrix[:,idx,:,idx]=loss-penalty
        idx=np.arange(length)
        matrix[idx,:,idx,:]+=(c-TOL)*np.eye(h.m)-h.mu*h.local
        self.fixed=matrix.reshape(size,size)
        self.xy=np.array([[self.q,0.],[-self.q*.5,self.q*np.sqrt(.75)]])

    def positive(self,shift):
        """Check positive definiteness with a small numerical guard."""
        p=(self.freq+((shift+.5)%1-.5))@self.xy
        a=self.fixed.copy(order="F")
        a.ravel(order="F")[::1+len(a)]-=self.mu*diag(p,self.m).ravel()
        _,info=dpotrf(a,clean=0,overwrite_a=1)
        if info<0:
            raise ArithmeticError("Invalid Cholesky call")
        return info==0


def classify(reduced,sheets):
    """Run the two Cholesky screens on candidates from the first stage."""
    solvers=[[Schur(h,cap) for cap in (7,9)] for h in sheets]
    for d,i,j,lo,hi in reduced:
        pair=[]
        for k,bound in enumerate((lo,hi)):
            if bound>TOL:
                step=0
            else:
                point=np.array([i,j])/d
                step=next((ix for ix,test in enumerate(solvers[k],1) if test.positive(point)),3)
            pair.append(step)
        yield d,i,j,*pair


LIMITS=(91,63)
RATIOS=(.25,.5)


def primitive(d,i,j):
    a=math.gcd(d,i,j)
    return d//a,i//a,j//a


def primary(sheets):
    rows=np.array([(d,i,j) for d,i,j,_ in representatives(max(LIMITS)) if math.gcd(d,i,j)==1])
    for off in range(0,len(rows),48):
        data=rows[off:off+48]
        group=sheets[:1] if data[0,0]>LIMITS[1] else sheets
        ans=screen(group,data[:,1:]/data[:,0:1])
        for (d,i,j),l in zip(data,ans.T):
            yield int(d),int(i),int(j),l[0],l[-1] if d<=LIMITS[1] else RESERVE
        if off%9600==0:
            print(off,"of",len(rows),"independent shifts screened",flush=True)


def full_positive(h,sector):
    """Direct definite test in the sector's native Fourier order."""
    m,n=h.m,h.n
    v=np.fft.fft2(1/h.root**2,axes=(0,1),norm="forward")
    if abs(v.imag).max()>1.e-13:
        raise ArithmeticError("Non-real Fourier series")
    a=np.zeros((n*n,m,n*n,m))
    u=np.indices((n,n)).reshape(2,-1).T
    i,j=(u[:,None]-u[None,:]).transpose(2,0,1)
    channels=np.arange(m)
    a[:,channels,:,channels]=v.real[i,j].transpose(2,0,1)
    modes=np.arange(n*n)
    a[modes,:,modes,:]-=h.mu*h.local
    a=a.reshape((h.size,h.size))
    a.flat[::h.size+1]-=h.mu*sector.diagonal.ravel()+TOL
    _,info=dpotrf(a.T,clean=0,overwrite_a=1)
    if info<0:
        raise ArithmeticError("Invalid Cholesky call")
    return info==0


def field(h,limit,decisions):
    sizes=[]
    resolved={}
    probes=[]
    fine=Rectangle(h.row["ratio"],19,48)
    for d in range(2,limit+1):
        counts=[0]*5
        growing=[]
        for i,j in sectors(d):
            key=primitive(d,i,j)
            step=decisions[key]
            if step==3:
                if key not in resolved:
                    block=Sector(h,*key)
                    rate,err,_=block.leading()
                    if abs(rate)<TOL or err>TOL or (rate<0 and not full_positive(h,block)):
                        raise ArithmeticError(("Unresolved sector",key,rate,err))
                    resolved[key]=3 if rate<0 else 4
                step=resolved[key]
                if step==4:
                    growing.append([i,j])
            counts[step]+=1 if (2*i)%d==(2*j)%d==0 else 2
        if sum(counts)!=d*d-1:
            raise ArithmeticError("Incomplete enumeration")
        sizes.append(dict(cells=d,multiplicities=counts,growing=growing))
    first=next(row["cells"] for row in sizes if row["growing"])
    keys=set(key for key,status in resolved.items() if status==4)
    for _,i,j in list(keys):
        keys.add((first-1,i,j if j<=first//2 else j-1))
    for d,i,j in sorted(keys):
        rate,err,_=Sector(h,d,i,j).leading()
        refined,rerr,_=Sector(fine,d,i,j).leading()
        if rate*refined<=0. or max(err,rerr)>TOL:
            raise ArithmeticError("Check sign under refinement")
        probes.append(dict(cells=d,residue=[i,j],rate=rate,fine=refined,residual=max(err,rerr)))
    return dict(ratio=h.row["ratio"],limit=limit,first=first,excess=h.row["excess"],
                sizes=sizes,probes=probes,independent=len(decisions))


def report(sheets,results):
    decisions=[{},{}]
    reps=(row[:3] for row in representatives(max(LIMITS)) if math.gcd(*row[:3])==1)
    for expected,row in zip(reps,results,strict=True):
        if expected!=tuple(row[:3]) or any(step not in range(4) for step in row[3:]):
            raise ValueError("Invalid preliminary results")
        for k,limit in enumerate(LIMITS):
            if expected[0]<=limit:
                decisions[k][expected]=row[3+k]
    worst=max(sheets,key=lambda h:h.mu)
    checks=[outer_check(worst,start) for start in (INNER,2.55)]
    if checks[1]["minimum_gap"]<.04:
        raise ArithmeticError("Second shell not separated")
    fields=[field(h,limit,table) for h,limit,table in zip(sheets,LIMITS,decisions,strict=True)]
    return dict(format="bressloff-first-v1",model_family="bressloff_orientation_hypercolumn",
                source_key="bressloff-2001",implementation_status="all sectors through first growing repetition",
                public_claim_level="conditional numerical diagnostic",calibration_claim_allowed=False,
                rights_status="generated summary metrics only",source_url="https://doi.org/10.1098/rstb.2000.0769",
                kernel="finite",bias=.01,n=13,m=24,fine_n=19,fine_m=48,tolerance=TOL,
                scope="integer D by D repetitions at fixed single-cell sampling",
                stages=["angular projection","Schur 7","Schur 9","full positive","growing"],
                exterior_checks=checks,fields=fields)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    path=cli.parse_args().out
    sheets=[Rectangle(r,13,24) for r in RATIOS]
    data=report(sheets,classify(primary(sheets),sheets))
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes((json.dumps(data,indent=2,allow_nan=False)+"\n").encode())
