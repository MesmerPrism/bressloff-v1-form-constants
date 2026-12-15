"""Directional quadratic growth of the two translations on the oversampled cell."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.fft import fft2
from scipy.optimize import minimize_scalar
import bressloff_sectors as s
from bressloff_emergence import spread, wave


def even(z):
    return .5*(z+z[::-1,::-1])


def derivatives(h):
    """First and quadratic coefficients in Cartesian shift / critical wavenumber."""
    r=h.n//2
    k=np.arange(-r,r+1)
    offsets,weights=spread()
    phi=np.pi*np.arange(h.m)[:,None]/h.m+offsets
    a,b=np.cos(phi),np.sin(phi)
    q=h.c["critical_q"]
    result=np.empty((5,h.n,h.n,h.m))
    for l,i in enumerate(k):
        x,y=wave(h.c,i,k)
        t=x[:,None,None]*a+y[:,None,None]*b
        z=t*t
        narrow,broad=np.exp(-.5*z),np.exp(-4.5*z)
        first=.2*q*t*(9*broad-narrow)
        second=.1*q*q*((z-1)*narrow+(9-81*z)*broad)
        for j,c in enumerate((a,b,a*a,2*a*b,b*b)):
            result[j,l]=((first if j<2 else second)*c)@weights
    return result


def solve(blk,rhs):
    """CG in the slope metric. All sources are inversion-even."""
    v=np.zeros_like(rhs)
    r=even(rhs)
    p=r.copy()
    z=blk.multiply(r)
    old=np.vdot(r,z)
    bound=1.e-11*np.linalg.norm(rhs)+1.e-15
    for it in range(1,1501):
        ap=p-blk.mu*(z@blk.local+blk.diag*z)
        den=np.vdot(z,ap)
        if not den>0:
            raise ArithmeticError("Nonpositive curvature on the damped subspace")
        alpha=old/den
        v+=alpha*p
        r=even(r-alpha*ap)
        if np.linalg.norm(r)<bound:
            v=even(v)
            err=float(np.linalg.norm(v-blk.action(v)-rhs))
            if not err<1.e-10:
                raise ArithmeticError("Corrector residual")
            return v,err,it
        y=blk.multiply(r)
        new=np.vdot(r,y)
        beta=new/old
        p=r+beta*p
        z=y+beta*z
        old=new
    raise ArithmeticError("CG iteration limit")


def pencil(f):
    blk=s.Sector(f,(0.,0.))
    h=f.a.h
    k=blk.ix
    z=fft2(f.u,axes=(0,1),norm="forward")[np.ix_(k,k)].real
    x,y=wave(h.c,*np.meshgrid(k,k,indexing="ij"))
    # Drop the common imaginary unit of the two spatial derivatives.
    t=np.stack([z*v[:,:,None] for v in (x,y)]).reshape(2,-1)
    def weight(v):
        return blk.multiply(v.reshape(blk.shape)).ravel()
    w=np.stack([weight(v) for v in t])
    basis=np.linalg.inv(np.linalg.cholesky(t@w.T))
    t,w=basis@t,basis@w
    ortho=float(np.linalg.norm(t@w.T-np.eye(2)))
    residual=np.stack([blk.action(v.reshape(blk.shape)).ravel()-v for v in t])
    pinning=w@residual.T
    error=float(np.linalg.norm(residual))
    if not (error<1.e-8 and ortho<1.e-12):
        raise ArithmeticError((error,ortho))
    symbols=derivatives(h).reshape(5,-1)
    direct=np.array([(blk.mu*d*w)@w.T for d in symbols[2:]])
    forcing=[blk.mu*d*w for d in symbols[:2]]
    linear=float(max(np.linalg.norm(w@g.T) for g in forcing))
    feedback=np.zeros_like(direct)
    checks=[]
    for j,g in enumerate(forcing):
        for l,rhs in enumerate(g):
            v,err,it=solve(blk,rhs.reshape(blk.shape))
            print(h.n,j,l,it,err,flush=True)
            checks.append(dict(axis=j,mode=l,iterations=it,residual=err))
            sw=weight(v)
            for i,src in enumerate(forcing):
                # The mixed coefficient includes both derivative orderings.
                feedback[i+j,:,l]+=src@sw
    raw=direct+feedback
    symmetry=float(np.max(abs(raw-raw.transpose(0,2,1))))
    if max(symmetry,linear)>1.e-9:
        raise ArithmeticError(("Check parity and reciprocity",linear,symmetry))
    mat=.5*(raw+raw.transpose(0,2,1))
    return dict(n=h.n,p=f.a.p,m=h.m,pencil=mat.tolist(),direct=direct.tolist(),
                feedback=feedback.tolist(),translation_residual=error,
                projected_zero=pinning.tolist(),orthogonality_error=ortho,
                first_order_residual=linear,reciprocity_error=symmetry,solves=checks)


def rates(pencil,degrees):
    a=np.deg2rad(np.asarray(degrees))[...,None,None]
    x,y=np.cos(a),np.sin(a)
    return np.linalg.eigvalsh(x*x*pencil[0]+x*y*pencil[1]+y*y*pencil[2])[...,::-1]


def envelope(mat):
    # For P=A+B cos(2t)+C sin(2t) an angular step h (radians) changes
    # either eigenvalue by at most 2h (||B|| + ||C||).
    lipschitz=float(np.linalg.norm(mat[0]-mat[2],2)+np.linalg.norm(mat[1],2))
    n=32768
    deg=np.arange(n)*180/n-90
    vals=rates(mat,deg)[:,0]
    idx=int(np.argmax(vals))
    peak=minimize_scalar(lambda t:-rates(mat,t)[0],bounds=(deg[idx]-180/n,deg[idx]+180/n),
                         method="bounded",options={"xatol":1.e-10})
    return dict(samples=n,maximum=float(-peak.fun),degrees=float((peak.x+90)%180-90),
                sampled_maximum=float(vals[idx]),lipschitz=lipschitz,
                upper_bound=float(vals[idx]+lipschitz*np.pi/(2*n)),
                minimum_sampled=float(np.min(vals)))


def peak_test(f,model,scale=128,reflected=False):
    """Test the least damped predicted direction at a fixed physical wave number."""
    from bressloff_sector_probe import probe
    mat=np.array(model["pencil"])
    info=envelope(mat)
    degrees=-info["degrees"] if reflected else info["degrees"]
    angle=np.deg2rad(degrees)
    j=np.sin(angle)/np.sqrt(.75)
    shift=((np.cos(angle)+j/2)/scale,j/scale)
    blk=s.Sector(f,shift)
    rate,err,v=blk.leading()
    control=probe(f.a,f.u,shift,blk.ix,blk.iy,v,rate)
    predicted=float(rates(mat,degrees)[0]/scale**2)
    row=dict(n=model["n"],degrees=degrees,shift=list(shift),predicted=predicted,
             rate=rate,eigen_residual=err,relative_error=abs(predicted/rate-1),**control)
    row["sign"]=s.spec.sign(row)
    return row


NS=(99,135)
GAPS=((1,2),(3,1),(3,2),(1,-2),(2,-1),(1,3),(2,3))
NEW=[c for c in s.complete(8) if c not in s.CHECKS[99]]+[
    (d,i,j) for d in (128,32) for i,j in GAPS]
ALL=s.complete(8)+[c for c in s.LONG+NEW if c[0] in (32,128)]


def read(stem):
    return json.loads((s.b.ROOT/f"reports/bressloff-{stem}.json").read_bytes())


def direction(case):
    d,i,j=case
    x,y=(i-.5*j)/d,np.sqrt(.75)*j/d
    return float((np.rad2deg(np.arctan2(y,x))+90)%180-90),float(x*x+y*y)


def validate(r):
    if (r["sign"]!=s.spec.sign(r) or not np.isfinite(r["rate"]) or
            not 0<=r["eigen_residual"]<1.e-9 or not 0<=r["finite_difference_residual"]<1.e-8 or
            not abs(r["rate"]-r["observed_rate"])<=r["finite_difference_residual"]+1.e-14):
        raise ValueError("Unverified growth rate")


def verify_model(model,env):
    n=model["n"]
    peak=model["peak"]
    checks=model.get("orientation_checks",[])
    longer=model.get("longer",[])
    if [r["scale"] for r in longer]!=([256,1024] if n==99 else []):
        raise ValueError("Missing or unexpected wavelength")
    if [r["m"] for r in checks]!=([72,96] if n==99 else []):
        raise ValueError("Missing or unexpected orientation check")
    for r,side in [(peak,1),(model["reflected"],-1)]+[(r,1) for r in checks+longer]:
        validate(r)
        degrees=side*env["degrees"]
        angle=np.deg2rad(degrees)
        j=np.sin(angle)/np.sqrt(.75)
        scale=r.get("scale",128)
        shift=np.array([np.cos(angle)+j/2,j])/scale
        predicted=rates(np.array(model["pencil"]),degrees)[0]/scale**2
        if (r["n"]!=n or not abs(r["degrees"]-degrees)<1.e-5 or
                not np.allclose(r["shift"],shift,atol=2.e-9,rtol=0) or
                not abs(r["predicted"]-predicted)<1.e-13 or
                not abs(r["relative_error"]-abs(r["predicted"]/r["rate"]-1))<1.e-12):
            raise ValueError("Invalid long-wave comparison")
    raw=np.array(model["direct"])+np.array(model["feedback"])
    if (model["p"]!=3*n or model["m"]!=48 or
            not model["translation_residual"]<1.e-8 or not model["reciprocity_error"]<1.e-9 or
            not model["first_order_residual"]<1.e-9 or not model["orthogonality_error"]<1.e-12 or
            not np.allclose(model["pencil"],.5*(raw+raw.transpose(0,2,1)),atol=1.e-13,rtol=0) or
            sorted((r["axis"],r["mode"]) for r in model["solves"] if r["residual"]<1.e-10)
            !=[(0,0),(0,1),(1,0),(1,1)]):
        raise ValueError("Invalid translation expansion")


def assemble(models,new):
    old=read("sectors")["rows"]
    lookup={(r["n"],r["d"],r["i"],r["j"]):r for r in new}
    keys=[(n,*c) for n in NS for c in NEW]
    if len(new)!=len(keys) or set(lookup)!=set(keys) or [m["n"] for m in models]!=list(NS):
        raise ValueError("Incomplete or duplicated checks")
    lookup.update({(r["n"],r["d"],r["i"],r["j"]):r for r in old})
    comparisons=[]
    coverage=[]
    results=[]
    for model in models:
        n=model["n"]
        mat=np.array(model["pencil"])
        env=envelope(mat)
        verify_model(model,env)
        results.append(dict(model,envelope=env))
        for d in (8,32,128):
            rows=[]
            # Earlier periods divide eight and represent nine of its sectors.
            cases=s.complete(8) if d==8 else [c for c in ALL if c[0]==d]
            for case in cases:
                r=lookup[n,*case]
                validate(r)
                if r["p"]!=3*n:
                    raise ValueError("Wrong quadrature")
                rows.append(r)
                if d!=8:
                    angle,norm2=direction(case)
                    pred=float(norm2*rates(mat,angle)[0])
                    comparisons.append(dict(n=n,d=d,i=case[1],j=case[2],degrees=angle,
                                            length_squared=norm2,rate=r["rate"],predicted=pred,
                                            relative_error=abs(pred/r["rate"]-1)))
            top=max(rows,key=lambda r:r["rate"])
            coverage.append(dict(n=n,period=d,complete_nonzero=d==8,tested=len(rows),
                                 positive=sum(r["sign"]=="positive" for r in rows),
                                 unresolved=sum(r["sign"]=="unresolved" for r in rows),
                                 maximum=top["rate"],representative=[top[k] for k in ("d","i","j")]))
    return dict(format="bressloff-longwave-v1",model_family="bressloff_orientation_hypercolumn",
                source_key="bressloff-2001",source_url="https://doi.org/10.1098/rstb.2000.0769",
                implementation_status="all nonzero shifts on 8 by 8 repeats and directional translation expansion",
                public_claim_level="conditional numerical diagnostic",calibration_claim_allowed=False,
                rights_status="generated summary metrics only",kind="even",kernel="finite",bias=.01,
                cell_degrees=120,excess=.10,m=48,aperture_nodes=96,seed=42,reference="bressloff-sectors-v1",
                sign_rule="unresolved within ten times the larger eigenpair or finite difference residual",
                models=results,coverage=coverage,comparisons=comparisons,new_cases=[lookup[k] for k in keys])


def report(work):
    def get(path):
        return json.loads(path.read_bytes())
    models=[dict(get(work/f"pencil-{n}.json"),peak=get(work/f"peak-{n}.json"),
                 reflected=get(work/f"reflected-{n}.json")) for n in NS]
    models[0]["orientation_checks"]=[get(work/f"angles-{m}.json") for m in (72,96)]
    models[0]["longer"]=[get(work/f"length-{scale}.json") for scale in (256,1024)]
    new=[get(work/"checked"/(s.key(n,c)+".json")) for n in NS for c in NEW]
    return assemble(models,new)


def calculate(states,work,n,group):
    field=s.load(states,n)
    work.mkdir(parents=True,exist_ok=True)
    if group in ("all","pencil"):
        model=pencil(field)
        s.op.st.arc.write(work/f"pencil-{n}.json",model)
        s.op.st.arc.write(work/f"peak-{n}.json",peak_test(field,model))
        s.op.st.arc.write(work/f"reflected-{n}.json",peak_test(field,model,reflected=True))
        if n==99:
            for scale in (256,1024):
                row=dict(peak_test(field,model,scale),scale=scale)
                s.op.st.arc.write(work/f"length-{scale}.json",row)
    for case in NEW:
        if group=="all" or (group=="eight" and case[0]==8) or (group=="long" and case[0]!=8):
            s.compute(field,case,work)
    if n==99 and group in ("all","pencil"):
        import bressloff_orientation_stability as angular
        del field
        for m in (72,96):
            # Keep the direction selected at 48 orientations fixed.
            check=dict(peak_test(angular.load(states,m),model),m=m)
            s.op.st.arc.write(work/f"angles-{m}.json",check)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--states",type=Path)
    cli.add_argument("--work",type=Path,required=True)
    cli.add_argument("--n",type=int,choices=NS)
    cli.add_argument("--group",choices=["pencil","eight","long","all","assemble"],default="all")
    cli.add_argument("--out",type=Path)
    args=cli.parse_args()
    if args.group!="assemble":
        if not args.states:
            cli.error("--states is required to solve or check a field")
        for n in NS if args.n is None else [args.n]:
            calculate(args.states,args.work,n,args.group)
    elif not args.out:
        cli.error("--out is needed to assemble the report")
    if args.out:
        s.op.st.arc.write(args.out,report(args.work))
