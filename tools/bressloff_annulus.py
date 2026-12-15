"""Transfer of long-wave bounds to an exactly integrated finite Fourier root."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.fft import fft2

import bressloff_gaps as g
from bressloff_gaps import w,s
from bressloff_sector_probe import action as nonlinear_action


RADIUS=.07
VERTICES=((1,0),(1,1),(0,1))


class Compression(g.Limit):
    """Project off the sampled translations on input and output."""
    def __init__(self,f,shift):
        super().__init__(f,shift)
        x,y=s.wave(f.a.h.c,*np.meshgrid(self.ix,self.iy,indexing="ij"))
        z=fft2(f.u,axes=(0,1),norm="forward")[np.ix_(self.ix,self.iy)].real
        t=np.stack([z*v[:,:,None] for v in (x,y)]).reshape(2,-1)
        st=np.stack([self.weight(v) for v in t])
        q=np.linalg.inv(np.linalg.cholesky(t@st.T))
        self.t,self.st=q@t,q@st

    def weight(self,v):
        return self.multiply(v.reshape(self.shape)).ravel()

    def project(self,v):
        return v-(self.st@v)@self.t

    def action(self,v):
        p=self.project(v.ravel()).reshape(self.shape)
        return self.project(super().action(p).ravel()).reshape(self.shape)


def vertices(f,work):
    for i,(x,y) in enumerate(VERTICES):
        shift=(x*RADIUS,y*RADIUS)
        blk=Compression(f,shift)
        rate,err,v=blk.leading()
        rhs=nonlinear_action(f.a,f.u,shift,blk.ix,blk.iy,blk.project(v.ravel()).reshape(blk.shape))
        # nonlinear_action already subtracts the leak; v lies in the complement.
        defect=float(np.linalg.norm(blk.project(rhs.ravel())-rate*v.ravel()))
        overlap=float(np.linalg.norm(blk.st@v.ravel()))
        row=dict(shift=list(shift),rate=rate,eigen_residual=err,probe_residual=defect,overlap=overlap)
        print(row,flush=True)
        s.op.st.arc.write(work/f"vertex-{i}.json",row)
        del blk,v,rhs


def second_solve(blk,rhs):
    """Solve -QH0Q v=Q rhs on the odd complement in the slope metric."""
    def restrict(x):
        z=x.reshape(blk.shape)
        return blk.project((.5*(z-z[::-1,::-1])).ravel())
    x=np.zeros_like(rhs)
    r=restrict(rhs)
    p=r.copy()
    z=blk.weight(p)
    old=r@z
    for it in range(1,1001):
        a=z.reshape(blk.shape)
        ap=restrict(p-blk.mu*(a@blk.local+blk.diag*a).ravel())
        den=z@ap
        if not den>0:
            raise ArithmeticError("Nonpositive curvature on odd complement")
        alpha=old/den
        x+=alpha*p
        r=restrict(r-alpha*ap)
        if np.linalg.norm(r)<1.e-11*np.linalg.norm(rhs)+1.e-15:
            x=restrict(x)
            err=float(np.linalg.norm(x-blk.action(x.reshape(blk.shape)).ravel()-blk.project(rhs)))
            if err>=1.e-8:
                raise ArithmeticError("Corrector error")
            return x,err,it
        y=blk.weight(r)
        new=r@y
        beta=new/old
        p=r+beta*p
        z=y+beta*z
        old=new
    raise ArithmeticError("CG iteration limit")


def correctors(f,work):
    blk=Compression(f,(0.,0.))
    deriv=w.derivatives(f.a.h).reshape(5,-1)
    first,second=[],[]
    for l,t in enumerate(blk.st):
        rhs2=[blk.mu*d*t for d in deriv[2:]]
        for j in range(2):
            rhs=blk.mu*deriv[j]*t
            v,err,n=w.solve(blk,rhs.reshape(blk.shape))
            print("W",l,j,err,n,flush=True)
            first.append(err)
            np.save(work/f"w-{l}-{j}.npy",v.ravel())
            sw=blk.weight(v)
            for i in range(2):
                rhs2[i+j]+=blk.mu*deriv[i]*sw
        for j,rhs in enumerate(rhs2):
            v,err,n=second_solve(blk,rhs)
            print("V",l,j,err,n,np.sqrt(v@blk.weight(v)),flush=True)
            second.append(err)
            np.save(work/f"v-{l}-{j}.npy",v)
    s.op.st.arc.write(work/"errors.json",dict(first=first,second=second))


def higher(h):
    """Coefficients of the lateral multiplier at degree three and four."""
    from math import comb,factorial
    offsets,weights=w.spread()
    phi=np.pi*np.arange(h.m)[:,None]/h.m+offsets
    a,b=np.cos(phi),np.sin(phi)
    q=h.c["critical_q"]
    r=h.n//2
    k=np.arange(-r,r+1)
    result={n:np.empty((n+1,h.n,h.n,h.m)) for n in (3,4)}
    for l,i in enumerate(k):
        x,y=s.wave(h.c,i,k)
        t=x[:,None,None]*a+y[:,None,None]*b
        z=t*t
        narrow,broad=np.exp(-.5*z),np.exp(-4.5*z)
        f3=t*((3-z)*narrow-81*(3-9*z)*broad)
        f4=(z*z-6*z+3)*narrow-81*(81*z*z-54*z+3)*broad
        for n,tensor in ((3,f3),(4,f4)):
            d=.2*q**n*tensor/factorial(n)
            for j in range(n+1):
                result[n][j,l]=(d*(comb(n,j)*a**(n-j)*b**j))@weights
    return result


def enclosure(norms,r,vertices_used):
    """Test 0 < rho <= r, intersecting with the hexagon if using vertices."""
    if not 0<=r<=RADIUS:
        raise ValueError("Outside measurement hexagon")
    a,b,c,d,e,f=.077,.72,1.08,1.48,1.88,2.21
    delta,u=8.5e-6,1.3e-5
    k,j=norms["w_norm"]+1.e-6,norms["v_norm"]+1.e-6
    err=1.e-9
    # E2 and E4 retain cancellation in the first two graph equations.
    energy2=-.00645+k*err+u*((2+u)*b+2*a*k)+delta*k*k
    quartic=float(np.linalg.norm(np.asarray(norms["energy"]).reshape(-1,2),2))
    energy4=quartic+1.e-6+j*err+u*((2+u)*d+2*c*k+2*b*j)+delta*j*j
    energy6=f*(1+u)**2+2*e*(1+u)*k+d*(k*k+2*(1+u)*j)+2*c*k*j+b*j*j
    base=.0015-r*a-r*r*b
    if vertices_used:
        # The disk fits if r<=RADIUS*cos(pi/6). For r up to the
        # circumradius this estimate applies only inside the hexagon.
        base=max(base,.0015-.67*RADIUS**2/6)
    margin=base-delta
    if margin<=0:
        raise ValueError("Complement separation lost")
    leak1=err+u*a+delta*k
    leak2=err+u*b+delta*j
    leak3=norms["third"]+1.e-6+u*c
    leak4=norms["fourth"]+1.e-6+u*d
    leak5=(1+u)*e+d*k+c*j
    coupling=(leak1+r*leak2+r**2*leak3+r**3*leak4+r**4*leak5)**2/margin
    total=energy2+r*r*energy4+r**4*energy6+coupling
    return dict(radius=r,vertex_bounds=vertices_used,margin=margin,energy2=energy2,
                energy4=energy4,energy6=energy6,coupling=coupling,upper_over_r2=total,
                leak=[leak1,leak2,leak3,leak4,leak5])


def radius(norms,cap,vertices_used):
    lo,hi=0.,cap
    for _ in range(45):
        mid=(lo+hi)/2
        try:
            ok=enclosure(norms,mid,vertices_used)["upper_over_r2"]<0.
        except ValueError:
            ok=False
        if ok:
            lo=mid
        else:
            hi=mid
    r=float(np.floor(lo*10000)/10000)
    if r<=0:
        raise ArithmeticError("No disk found")
    return enclosure(norms,r,vertices_used)


def transfer(field_difference):
    from math import factorial
    filt=w.read("filter")
    gap=w.read("gaps")
    root=w.read("neutrality")
    if not (field_difference<=2.e-12 and filt["polynomial"]["min_slope"]>=.64
            and filt["threshold"]<=-.0015 and filt["even_gap"]>=.001
            and root["existence"]["rms_radius"]<=1.e-8 and root["existence"]["solution_sigma_min"]>.249
            and gap["graph"]["velocity"]<=.077 and gap["graph"]["curvature"]<-.00645
            and gap["curvature"]["moment"]<=.707 and gap["curvature"]["bound"]<=.67):
        raise ValueError("Check hypotheses")
    # Use the same error allowances as the archived transfer calculation.
    ds=2.e-8+filt["slope_alias_bound"]+4*99*np.sqrt(48)*1.e-8/(3*np.sqrt(3)*(1-.01**2))
    delta=ds/(.64-ds)
    u=ds/.64+1.001*np.sqrt(2)*49*(1.e-8+2.e-12)/(.64*.249)
    moments=[0,0,1,1.59577,3,6.38308,15]
    coeff=[.2*(1+3**n)*moments[n]*1.004**n*1.001*.707/factorial(n) for n in range(2,7)]
    if not (delta<8.5e-6 and u<1.3e-5 and np.all(np.array(coeff)<[.72,1.08,1.48,1.88,2.21])):
        raise ArithmeticError("Increase transfer budgets")
    return dict(slope_change=float(ds),operator_change=float(delta),basis_change=float(u),
                coefficients=coeff)


def assemble(vertices,norms,errors,field_difference):
    if len(vertices)!=3:
        raise ValueError("Need three compression checks")
    for v,(i,j) in zip(vertices,VERTICES,strict=True):
        if not (v["shift"]==[i*RADIUS,j*RADIUS] and v["rate"]+1.e-8<=-.0015 and
                0<=v["eigen_residual"]<1.e-9 and 0<=v["probe_residual"]<1.e-9 and
                0<=v["overlap"]<1.e-12):
            raise ValueError("Invalid vertex")
    if not (len(errors["first"])==4 and len(errors["second"])==6 and
            np.linalg.norm(errors["first"]+errors["second"])<1.e-10 and
            norms["gram"]<1.e-12 and norms["orthogonality"]<1.e-10 and norms["pencil_error"]<1.e-10 and
            np.asarray(norms["energy"]).shape==(5,2,2) and np.isfinite(norms["energy"]).all() and
            all(0.<norms[k]<1000 for k in ("w_norm","v_norm","third","fourth"))):
        raise ValueError("Check corrector inputs")
    bud=transfer(field_difference)
    disk=radius(norms,RADIUS*np.sqrt(.75),True)
    base=radius(norms,RADIUS,False)
    corners=enclosure(norms,RADIUS,True)
    return dict(format="bressloff-annulus-v1",model_family="bressloff_orientation_hypercolumn",
        source_key="bressloff-2001",source_url="https://doi.org/10.1098/rstb.2000.0769",
        rights_status="generated summary metrics only",calibration_claim_allowed=False,
        implementation_status="second-order graph transferred to the exactly projected stationary field",
        public_claim_level="conditional numerical diagnostic",n=99,m=48,aperture_nodes=96,
        kind="even",cell_degrees=120,bias=.01,excess=.10,kernel="finite",
        references=["bressloff-filter-v1","bressloff-neutrality-v1","bressloff-gaps-v1"],
        assumption="One-cell gap, field and numerical error budgets. Extended disk also requires three compressed vertex bounds.",
        radius=disk["radius"],lower_radius_exclusive=0.,independent=base,disk=disk,
        full_hexagon=corners["upper_over_r2"]<0.,corners=corners,
        field_difference=field_difference,transfer=bud,vertices=vertices,norms=norms,errors=errors)


def report(work):
    def read(name):
        return json.loads((work/(name+".json")).read_bytes())
    return assemble([read(f"vertex-{i}") for i in range(3)],read("norms"),read("errors"),
                    read("fields")["difference"])


def fields(states,work):
    u,v=[np.load(states/f"restart-{p}.npy",allow_pickle=False) for p in (297,396)]
    if u.shape!=v.shape or u.shape!=(99,99,48):
        raise ValueError("Incorrect saved fields")
    s.op.st.arc.write(work/"fields.json",dict(difference=float(np.linalg.norm(u-v)/np.sqrt(u.size))))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--states",type=Path)
    cli.add_argument("--work",type=Path,required=True)
    cli.add_argument("--out",type=Path)
    cli.add_argument("--group",choices=("all","vertices","correctors","norms","assemble"),default="all")
    args=cli.parse_args()
    args.work.mkdir(exist_ok=True,parents=True)
    if args.group!="assemble":
        if args.states is None:
            cli.error("--states is required")
        f=s.load(args.states,99)
        f.symbol(f.u.shape)
        del f.c,f.slope
        if args.group in ("vertices","all"):
            vertices(f,args.work)
        if args.group in ("correctors","all"):
            correctors(f,args.work)
        if args.group in ("norms","all"):
            fields(args.states,args.work)
            s.op.st.arc.write(args.work/"norms.json",estimate(f,args.work))
    elif not args.out:
        cli.error("--out is needed to assemble the report")
    if args.out:
        s.op.st.arc.write(args.out,report(args.work))


def estimate(f,work):
    """Bound direction-dependent residuals and fourth order energy by tensor norms."""
    op=Compression(f,(0.,0.))
    h=f.a.h
    def load(stem,n):
        return np.array([[np.load(work/f"{stem}-{l}-{j}.npy",allow_pickle=False)
                          for l in range(2)] for j in range(n+1)])
    vectors=[op.t[None],load("w",1),load("v",2)]
    slopes=[np.array([[op.weight(t) for t in pair] for pair in vec]) for vec in vectors]
    def bound(vec):
        # ||sum m_j(e) U_j|| <= ||[U_0 ... U_n]||, since sum m_j^2 <= 1.
        a=vec.reshape(-1,op.t.shape[1])
        return float(np.sqrt(1.001*np.linalg.eigvalsh(a@a.T)[-1]))
    low=w.derivatives(h)
    deriv={1:low[:2],2:low[2:],**higher(h)}
    norms={}
    fourth=np.zeros((5,2,2))
    for n in (2,3,4):
        residual=np.zeros((n+1,2,op.t.shape[1]))
        for i,sy in enumerate(slopes[:n]):
            for j,pair in enumerate(sy):
                for k,diag in enumerate(deriv[n-i]):
                    residual[j+k]+=op.mu*diag.ravel()*pair
        if n==2:
            ref=np.array(w.read("longwave")["models"][0]["pencil"])
            pencil_error=float(np.max(abs(residual@op.st.T-ref)))
            continue
        norms[n]=bound(residual)
        for i,sy in enumerate(slopes[4-n]):
            for j,pair in enumerate(residual):
                fourth[i+j]+=sy@pair.T
    result=dict(w_norm=bound(vectors[1]),v_norm=bound(vectors[2]),third=norms[3],
                fourth=norms[4],energy=fourth.tolist(),
                orthogonality=float(np.linalg.norm(vectors[2]@op.st.T)),
                gram=float(np.linalg.norm(op.t@op.st.T-np.eye(2))),pencil_error=pencil_error)
    return result


if __name__=="__main__":
    main()
