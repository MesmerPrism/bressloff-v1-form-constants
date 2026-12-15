"""Join the corrected Figure 38 restart to the low-gain unequal triad."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.fft import fft2,ifft2,fftshift,ifftshift
from scipy.sparse.linalg import LinearOperator,gmres

import bressloff_oversample as pad
from bressloff_oversample import b
import bressloff_sectors as s
import bressloff_continuation as arc


def even(z):
    return .5*(z+z[::-1,::-1])


class Corrector:
    """Fixed-gain Newton solve with a two-mode preconditioner per wavevector."""

    def __init__(self,h):
        self.h=h
        k=np.arange(-(h.n//2),h.n//2+1)
        self.diag=np.array([[s.lateral("even",h.m,*s.wave(h.c,i,j)) for j in k] for i in k])
        vals,vecs=np.linalg.eigh(h.local+self.diag[...,None,:]*np.eye(h.m))
        self.top=vals[...,-2:].copy()
        self.vecs=vecs[...,-2:].copy()

    def coeff(self,v):
        return fftshift(fft2(v,axes=(0,1),norm="forward").real,axes=(0,1)).copy()

    def values(self,z):
        return ifft2(ifftshift(z,axes=(0,1)),axes=(0,1),norm="forward").real

    def linearize(self,a,u):
        field=s.Field(a,u)
        # Reuse the precomputed unshifted lateral kernel across Newton steps.
        blk=CachedSector(field,self.diag)
        self.mean=float(field.slope.mean())
        return lambda z:blk.action(z)-z

    def correct(self,u,e,verbose=False):
        a=pad.Padded(self.h,self.h.n*3,e)
        u=b.even(u)
        for it in range(13):
            rhs=a.rhs(u)
            err=float(np.max(abs(rhs)))
            if verbose:print("Newton",a.h.n,it,err,flush=True)
            if err<2.e-13:
                return u
            action=self.linearize(a,u)
            def apply(v):
                z=v.reshape(u.shape)
                return (-action(even(z))+z-even(z)).ravel()
            factor=1/np.maximum(min(.004,.25*e),1-a.mu*self.mean*self.top)-1
            def pre(v):
                z=v.reshape(u.shape)
                low=np.einsum("xyoi,xyo->xyi",self.vecs,z)
                return (z+np.einsum("xyoi,xyi->xyo",self.vecs,factor*low)).ravel()
            dim=(u.size,u.size)
            delta,flag=gmres(LinearOperator(dim,matvec=apply,dtype=float),self.coeff(rhs).ravel(),
                            M=LinearOperator(dim,matvec=pre,dtype=float),rtol=2.e-7,atol=1.e-14,
                            restart=90,maxiter=4)
            if flag:
                raise ArithmeticError("Unresolved GMRES")
            u=b.even(u+self.values(delta.reshape(u.shape)))
        raise ArithmeticError("Unresolved correction")


class CachedSector(s.Sector):
    def __init__(self,field,diag):
        self.shape=field.u.shape
        self.size,self.symbol=field.symbol(self.shape)
        self.local,self.diag,self.mu=field.a.h.local,diag,field.a.mu


LEVELS=[.1,.095,.09,.08,.07,.06,.05,.04,.03,.025,.02,.0175,.015,b.anchors("small")[-1]["excess"]]


def path(calc,seed,gains,folder,name):
    u=seed
    for i,e in enumerate(gains):
        if i==0:
            pred=u
        elif i==1:
            pred=u*np.sqrt(e/gains[0])
        else:
            pred=u+(u-v)*(e-gains[i-1])/(gains[i-1]-gains[i-2])
        start=float(np.max(abs(pad.Padded(calc.h,3*calc.h.n,e).rhs(pred))))
        v,u=u,calc.correct(pred,e)
        x,y,z=calc.h.waves.real@u.ravel()/u.size
        print(name,i,e,start,x,y,z,flush=True)
        np.save(folder/(name+str(i)+".npy"),u,allow_pickle=False)
    return u


def reference():
    doc=json.loads((b.ROOT/"reports/bressloff-continuation.json").read_bytes())
    ref,=[t for t in doc["tracks"] if t["kind"]=="even" and t["n"]==19 and t["m"]==48]
    return ref


def point(h,u,e):
    x,y,z=h.waves.real@u.ravel()/u.size
    return arc.Point(u,float(x),float((y+z)/2),float(e))


def constrained(h,p,normal,target):
    # The final scalar coordinate is excess gain. All field equations
    # are evaluated on a triple response grid, with the original band retained.
    nx,ny=normal
    row=np.array([nx,ny/2,ny/2])@h.waves.real
    weight=.01/np.linalg.norm(row)
    row*=weight
    u,e=b.even(p.u),p.e
    for _ in range(12):
        a=pad.Padded(h,3*h.n,e)
        f,slope=b.response(a.lift(u),h.bias)
        col=h.c["critical_mu"]*a.native(f).ravel()
        rhs=np.r_[(1+e)*col-u.ravel(),weight*u.size*target-row@u.ravel()]
        if np.max(abs(rhs))<8.e-15:
            return point(h,u,e)
        scale=.01/np.linalg.norm(col)
        def action(v):
            du=b.even(v[:-1].reshape(u.shape))
            z=v[:-1]-a.mu*a.native(slope*a.lift(du)).ravel()-col*(scale*v[-1])
            return np.r_[z,row@du.ravel()]
        jac=gmres(LinearOperator((u.size+1,)*2,matvec=action,dtype=float),rhs,
                  rtol=2.e-8,atol=2.e-15,restart=110,maxiter=4)
        delta,flag=jac
        if flag:
            raise ArithmeticError("Unresolved constrained solve")
        u=b.even(u+delta[:-1].reshape(u.shape))
        e+=scale*delta[-1]
    raise ArithmeticError("No convergence at "+str(e))


def through(h,a,b_,normal,target):
    alpha=(target-normal@b_.xy)/(normal@(b_.xy-a.xy))
    pred=point(h,b_.u+alpha*(b_.u-a.u),b_.e+alpha*(b_.e-a.e))
    return constrained(h,pred,normal,target)


RATIOS=(.5,.6,.65,.675,.679,.679739,.6805,.69,.72,.76,.8,.85,.9,.95,
        .98,.99,.995,.9975,1.0025,1.005,1.01,1.02,1.05,1.1,1.2)


def near(folder,n=19):
    h=b.Hexagon("even",n,48)
    anchor=reference()["positive"][0]
    calc=Corrector(h)
    u=arc.seed(h,anchor["x"],anchor["y"],anchor["excess"]).u
    u=calc.correct(u,anchor["excess"])
    track=[point(h,u,anchor["excess"])]
    def record():
        p=track[-1]
        print("low",n,len(track)-1,p.e,p.x,p.y,p.x/p.y,flush=True)
        np.savez(folder/f"near-{n}-{len(track)-1}.npz",u=p.u,e=p.e)
    record()
    for ref in reference()["positive"][1:22]:
        if len(track)==1:
            p=track[-1]
            pred=p.u*(ref["y"]/p.y)
            q=constrained(h,point(h,pred,ref["excess"]),[0.,1.],ref["y"])
        else:
            q=through(h,*track[-2:],np.array([0.,1.]),ref["y"])
        track.append(q)
        record()
    for ratio in RATIOS:
        q=through(h,*track[-2:],np.array([1.,-ratio]),0.)
        track.append(q)
        record()
    return track


def load_near(folder,n):
    path=[]
    for i in range(22+len(RATIOS)):
        with np.load(folder/f"near-{n}-{i}.npz",allow_pickle=False) as data:
            u,e=data["u"],float(data["e"])
        path.append((u,e))
    return path


def shape(a,u):
    from bressloff_orientation_stability import Restricted
    from bressloff_sector_probe import probe
    f=s.Field(a,u)
    blk=Restricted(f,(0.,0.))
    rate,err,v=blk.leading()
    r=probe(a,u,(0.,0.),blk.ix,blk.iy,v,rate)
    state=ifft2(ifftshift(v,axes=(0,1)),axes=(0,1),norm="forward").real
    amps=a.h.waves.real@state.ravel()
    share=2*np.sum((amps-amps.mean())**2)/(state.size*np.sum(state**2))
    r.update(rate=rate,eigen_residual=err,difference_share=float(share))
    r["sign"]=s.spec.sign(r)
    if not (err<1.e-9 and r["finite_difference_residual"]<1.e-9 and
            r["sign"] in ("positive","negative")):
        raise ArithmeticError("Unresolved shape mode")
    return r


def measure(h,u,e):
    a=pad.Padded(h,3*h.n,e)
    x,y,z=h.waves.real@u.ravel()/u.size
    sign=1 if y>0 else -1
    y,z=y*sign,z*sign
    main=float(np.max(abs(a.rhs(u))))
    other=float(np.max(abs(pad.independent_rhs(a,u))))
    if not (main<5.e-12 and other<5.e-12 and x>0 and y>0 and z>0 and
            b.relative(u,b.even(u))<1.e-12):
        raise ArithmeticError("Stationarity, inversion or phase check failed")
    return dict(excess=float(e),x=float(x),y=float(y),z=float(z),yz_sign=sign,
                ratio=float(2*x/(y+z)),residual=main,independent=other,
                mirror_error=b.mirror_error(u),rms=float(np.linalg.norm(u)/np.sqrt(u.size)))


def junction(h,path):
    def ratio(c):
        return path[22+RATIOS.index(c)]
    def at(c):
        return shape(pad.Padded(h,h.n*3,ratio(c)[1]),ratio(c)[0])
    def extrap(q):
        a,b_,c,d=(ratio(r)[q] for r in (.995,.9975,1.0025,1.005))
        return (4*(b_+c)-(a+d))/6
    est=extrap(1)
    z=extrap(0)
    def hexagon(e):
        pred=h.cubic(e)["cubic_amplitude"]
        v,_,_=h.solve(h.c["critical_mu"]*(1+e),pred)
        v=b.even(v)
        r=measure(h,v,e)
        if abs(r["ratio"]-1)>1.e-5:
            raise ArithmeticError("Missing symmetric hexagon")
        return v,r
    sides=[]
    for e in [est-2.e-7,est+2.e-7]:
        v,r=hexagon(e)
        sides.append(dict(field=r,mode=shape(pad.Padded(h,3*h.n,e),v)))
    l,r=[x["mode"]["rate"] for x in sides]
    if not (l<0<r and min(x["mode"]["difference_share"] for x in sides)>.95):
        raise ArithmeticError("No crossing on hexagon")
    exchange=est-2.e-7-4.e-7*l/(r-l)
    v,obs=hexagon(exchange)
    left,right=at(.679),at(.6805)
    if not (left["rate"]<0<right["rate"] and
            ratio(.679739)[1]<min(ratio(r)[1] for r in (.679,.6805))):
        raise ArithmeticError("Unresolved turn")
    ref=reference()
    return dict(estimate=est,extrapolated=measure(h,z,est),exchange=exchange,
                hexagon=obs,relative_l2=b.relative(z,v),bracket=sides,
                archived_gain_change=exchange-ref["hexagons"][0]["excess"],
                fold=dict(ratio=.679739,excess=ratio(.679739)[1],
                          archived_gain_change=ratio(.679739)[1]-ref["fold"]["excess"],
                          bracket=[.679,.6805],left=left,right=right))


def normalized(u,r):
    return u if r["yz_sign"]==1 else pad.st.half_cell(u)


def difference(u,r,v,q):
    if abs(r["excess"]-q["excess"])>1.e-14:
        raise ValueError("Compare only at equal gain")
    return b.distance(normalized(u,r),normalized(v,q))


def load_restart(states):
    u=np.load(states/"restart-297.npy",allow_pickle=False)
    h=b.Hexagon("even",99,48)
    obs=measure(h,u,.10)
    r=json.loads((b.ROOT/"reports/bressloff-oversample-stability.json").read_bytes())
    ref,=[t["field"] for t in r["rows"] if t["name"]=="restart" and t["p"]==297]
    if abs(obs["x"]-ref["x"])>1.e-11 or abs(obs["ratio"]-ref["ratio"])>1.e-11:
        raise ValueError("Unrecognized 10% restart")
    return u


def high(states,folder,n,direction):
    h=b.Hexagon("even",n,48)
    if direction=="forward":
        ref=reference()["positive"][0]
        u=arc.seed(h,ref["x"],ref["y"],ref["excess"]).u
        gains=LEVELS[::-1] if n==45 else LEVELS[:4:-1]
        path(Corrector(h),u,gains,folder,f"forward-{n}-")
    elif n==45:
        u=b.interpolate(load_restart(states),h.mode.shape)
        path(Corrector(h),u,LEVELS,folder,"reverse-45-")
    else:
        calc=b.Solver(h)
        u=load_restart(states)
        e=.1
        for t in LEVELS[1:6]:
            a=pad.Padded(h,297,t)
            pred=u*np.sqrt(t/e) if e==.1 else u+(u-v)*(t-e)/(e-f)
            v,f=u,e
            u,_=pad.correct(a,calc,b.even(pred))
            e=t
            np.save(folder/("down-"+str(e)+".npy"),u,allow_pickle=False)


def load_high(states,folder,n,i,direction):
    if n==99 and direction=="reverse":
        if i==0:
            return np.load(states/"restart-297.npy",allow_pickle=False)
        return np.load(folder/("down-"+str(LEVELS[i])+".npy"),allow_pickle=False)
    j=i if direction=="reverse" else len(LEVELS)-1-i
    return np.load(folder/f"{direction}-{n}-{j}.npy",allow_pickle=False)


def near_metrics(folder):
    h=b.Hexagon("even",19,48)
    path=load_near(folder,19)
    ref=reference()["positive"]
    samples=[]
    for i,(u,e) in enumerate(path):
        r=measure(h,u,e)
        if i<22:
            r["archive_x_error"]=float(abs(r["x"]-ref[i]["x"]))
            r["archive_gain_error"]=float(abs(e-ref[i]["excess"]))
        else:
            r["constraint"]=RATIOS[i-22]
        samples.append(r)
    return samples


def high_metrics(states,folder):
    cells={n:b.Hexagon("even",n,48) for n in (45,99)}
    load_restart(states)
    rows=[]
    for i,e in enumerate(LEVELS):
        row={"excess":e}
        values={}
        for n in (45,99):
            for direction in ("reverse","forward"):
                if n==99 and ((direction=="reverse" and i>5) or (direction=="forward" and i<5)):
                    continue
                u=load_high(states,folder,n,i,direction)
                r=measure(cells[n],u,e)
                row[f"{direction}_{n}"]=r
                values[n,direction]=(u,r)
            if n==45 or i==5:
                row[f"match_{n}"]=difference(*values[n,"reverse"],*values[n,"forward"])
        fine=values[99,"reverse" if i<=5 else "forward"]
        row["between_cutoffs"]=difference(*values[45,"reverse"],*fine)
        if i==len(LEVELS)-1:
            low=load_near(folder,19)[0]
            coarse=low[0],measure(b.Hexagon("even",19,48),*low)
            row["anchor_19_45"]=difference(*coarse,*values[45,"forward"])
            row["anchor_19_99"]=difference(*coarse,*fine)
        rows.append(row)
        print("checked",i,e,row["match_45"],row.get("match_99"),row["between_cutoffs"],flush=True)
    return rows


LIFT_POINTS=(3,7,10,14,18,21,22+RATIOS.index(.679739),22+RATIOS.index(.9975),22+RATIOS.index(1.0025))


def refine(folder,turn=False):
    """Re-correct selected low-gain states at identical gain in a wider band."""
    h=b.Hexagon("even",45,48)
    calc=Corrector(h)
    path=load_near(folder,19)
    info=[]
    for i in ((26,27,28) if turn else LIFT_POINTS):
        u,e=path[i]
        p=b.even(b.interpolate(u,h.mode.shape))
        w=calc.correct(p,e)
        info.append(dict(index=i,correction=b.relative(w,p),field=measure(h,w,e)))
        if turn:
            info[-1]["mode"]=shape(pad.Padded(h,135,e),w)
    return info


def splice(folder):
    h=b.Hexagon("even",19,48)
    h2=b.Hexagon("even",45,48)
    path=load_near(folder,19)
    u,e=path[0]
    v=b.even(pad.st.half_cell(load_high(None,folder,45,len(LEVELS)-1,"reverse")))
    coarsened=b.even(b.interpolate(v,h.mode.shape))
    w=Corrector(h).correct(coarsened,e)
    first=measure(h,w,e)
    transfer=b.even(b.interpolate(u,h2.mode.shape))
    z=Corrector(h2).correct(transfer,e)
    second=measure(h2,z,e)
    samples=[]
    for i in LIFT_POINTS:
        u0,e0=path[i]
        p=b.even(b.interpolate(u0,h2.mode.shape))
        a=pad.Padded(h2,h2.n*3,e0)
        samples.append(dict(index=i,excess=e0,interpolated_residual=float(abs(a.rhs(p)).max())))
    return dict(excess=e,match_19=b.relative(w,u),match_45=b.relative(z,v),
                from_45=first,from_19=second,lifted=samples)


def roll_side():
    h=b.Hexagon("even",19,48)
    starts,root=arc.from_roll(h)
    neg=[constrained(h,p,[0.,1.],y) for p,y in zip(starts,[.0001,.0002],strict=True)]
    for y in (.0004,.0008,.0016,.0032):
        neg.append(through(h,*neg[-2:],np.array([0.,1.]),y))
    rows=[]
    for p in neg:
        a=pad.Padded(h,57,p.e)
        x,y,z=h.waves.real@p.u.ravel()/p.u.size
        rows.append(dict(excess=p.e,x=float(x),y=float(y),z=float(z),
                         residual=float(np.max(abs(a.rhs(p.u)))),
                         independent=float(np.max(abs(pad.independent_rhs(a,p.u))))))
    # Cancel the odd powers of the small wave before taking its zero limit.
    def sym(p):
        return .5*(p.u+pad.st.half_cell(p.u))
    u=(4*sym(neg[0])-sym(neg[1]))/3
    e=(4*neg[0].e-neg[1].e)/3
    roll=arc.Roll("even",h.n,48)
    roll.mode*=-1
    v,_,_=roll.solve(h.c["critical_mu"]*(1+root["excess"]),h.bias,abs(root["x"]))
    ref=np.broadcast_to(v[:,None,:],u.shape)
    p=neg[0]
    return dict(rows=rows,limit=e,reference=root,
                residual=float(np.max(abs(pad.Padded(h,57,e).rhs(u)))),
                reference_residual=float(np.max(abs(pad.Padded(h,57,root["excess"]).rhs(ref)))),
                relative_l2=b.relative(u,ref),first_mode=shape(pad.Padded(h,57,p.e),p.u))


def validate_field(r):
    if (not all(np.isfinite(v) for v in r.values()) or not min(r["x"],r["y"],r["z"],r["excess"])>0
            or not r["yz_sign"] in (-1,1) or not abs(r["ratio"]-2*r["x"]/(r["y"]+r["z"]))<1.e-12
            or not 0<=r["residual"]<5.e-12 or not 0<=r["independent"]<5.e-12):
        raise ValueError("Invalid stationary field")


def assemble(high_rows,low_rows,check,link,roll,refined,turn):
    if len(high_rows)!=len(LEVELS) or len(low_rows)!=22+len(RATIOS):
        raise ValueError("Incomplete continuation")
    fields=[]
    for i,r in enumerate(high_rows):
        if r["excess"]!=LEVELS[i]:
            raise ValueError("Mismatched gain")
        for key in ["reverse_45","forward_45"]+(["forward_99"] if i>=5 else [])+(["reverse_99"] if i<=5 else []):
            obs=r[key]
            if (obs["excess"]!=r["excess"] or obs["yz_sign"]!=(1 if key.startswith("forward") else -1)
                    or not 0.<obs["ratio"]<.03):
                raise ValueError("Lost weak wave or phase")
            fields.append(obs)
        if not (0<=r["match_45"]<1.e-7 and 0<=r["between_cutoffs"]<.01):
            raise ValueError("Inconsistent coarse path")
    if not (0<=high_rows[5]["match_99"]<1.e-7 and high_rows[-1]["excess"]==low_rows[0]["excess"]==link["excess"]
            and max(link["match_19"],link["match_45"])<1.e-7):
        raise ValueError("Failed equal-gain match")
    for p,r in zip(reference()["positive"][:22],low_rows[:22],strict=True):
        if abs(p["x"]-r["x"])>1.e-7 or abs(p["y"]-.5*(r["y"]+r["z"]))>1.e-7 or abs(p["excess"]-r["excess"])>1.e-7:
            raise ValueError("Lost reference branch")
    for ratio,r in zip(RATIOS,low_rows[22:],strict=True):
        if not abs(r["ratio"]-ratio)<1.e-9:
            raise ValueError("Missed amplitude constraint")
    fields.extend(low_rows)
    for i,r in zip((26,27,28),turn,strict=True):
        f=r["field"]
        if (not i==r["index"] or not f["excess"]==low_rows[i]["excess"]
                or not 0<=r["correction"]<1.e-4 or not abs(f["ratio"]-low_rows[i]["ratio"])<1.e-4
                or not f["yz_sign"]==1):
            raise ValueError("Mismatch under turn refinement")
        fields.append(f)
    for i,r,a in zip(LIFT_POINTS,refined,link["lifted"],strict=True):
        f=r["field"]
        if (not i==r["index"]==a["index"] or not f["excess"]==low_rows[i]["excess"]==a["excess"]
                or not 0<=r["correction"]<1.e-4 or not abs(f["ratio"]-low_rows[i]["ratio"])<1.e-4
                or not f["yz_sign"]==1):
            raise ValueError("Mismatch under fixed-gain refinement")
        fields.append(f)
    fields.extend([check["extrapolated"],check["hexagon"],link["from_45"],link["from_19"]])
    fields.extend(side["field"] for side in check["bracket"])
    for r in fields:
        validate_field(r)
    fold=check["fold"]
    pairs=[(side["mode"] for side in check["bracket"]),(fold["left"],fold["right"]),
           (turn[0]["mode"],turn[2]["mode"])]
    for left,right in pairs:
        for index,r in enumerate([left,right]):
            if (not r["sign"]==s.spec.sign(r)==("negative","positive")[index] or
                    not 0<=r["eigen_residual"]<1.e-9 or not 0<=r["finite_difference_residual"]<1.e-9
                    or not r["difference_share"]>.95):
                raise ValueError("Unresolved stability exchange")
    if (not check["relative_l2"]<1.e-6 or not abs(check["estimate"]-check["exchange"])<1.e-8
            or not fold["excess"]<min(low_rows[26]["excess"],low_rows[28]["excess"])
            or not fold["excess"]==low_rows[27]["excess"]):
        raise ValueError("Junction mismatch")
    mode=roll["first_mode"]
    root=roll["reference"]
    if (len(roll["rows"])!=6 or not 0<=roll["relative_l2"]<1.e-6
            or not abs(roll["limit"]-root["excess"])<1.e-8
            or not 0<=roll["residual"]<5.e-12 or not 0<=roll["reference_residual"]<5.e-12
            or not abs(root["paired_rate"])<1.e-9 or not root["transverse_rate"]>1.e-6
            or not mode["sign"]==s.spec.sign(mode)=="positive"
            or not 0<=mode["eigen_residual"]<1.e-9 or not 0<=mode["finite_difference_residual"]<1.e-9):
        raise ValueError("Unresolved roll limit")
    for i,r in enumerate(roll["rows"]):
        y=.0001*(2**i)
        if (not r["x"]<0 or not abs(r["y"]-y)<1.e-9 or not abs(r["z"]-y)<1.e-9
                or not 0<=r["residual"]<5.e-12 or not 0<=r["independent"]<5.e-12):
            raise ValueError("Invalid negative triad")
    fields.extend(roll["rows"])
    return dict(format="bressloff-connection-v1",model_family="bressloff_orientation_hypercolumn",
                source_key="bressloff-2001",source_url="https://doi.org/10.1098/rstb.2000.0769",
                implementation_status="bidirectional corrected stationary paths and local shape crossings",
                public_claim_level="numerical hexagon-side connection only",rights_status="generated summary metrics only",
                calibration_claim_allowed=False,kernel="finite",bias=.01,kind="even",cell_degrees=120,m=48,
                aperture_nodes=96,samples_per_mode=3,excess="mu / mu_c - 1",
                low_n=19,high_n=[45,99],join_gain=LEVELS[5],max_match_45=max(r["match_45"] for r in high_rows),
                max_residual=max(r["residual"] for r in fields),max_independent=max(r["independent"] for r in fields),
                low=low_rows,high=high_rows,junction=check,splice=link,roll=roll,refined=refined,turn=turn)


def report(work):
    return assemble(*(json.loads((work/(name+".json")).read_bytes())
                      for name in ("high-metrics","near-metrics","junction","splice","roll","replay45","replay45-turn")))


def run(states,work,group):
    work.mkdir(parents=True,exist_ok=True)
    for n in (45,99):
        for direction in ("forward","reverse"):
            if group in ("all",f"{direction}-{n}"):
                high(states,work,n,direction)
    if group in ("all","near"):
        near(work)
    if group in ("all","refine"):
        pad.st.arc.write(work/"replay45.json",refine(work))
        pad.st.arc.write(work/"replay45-turn.json",refine(work,turn=True))
    if group in ("all","check"):
        for stem,r in [("near-metrics",near_metrics(work)),("splice",splice(work)),("roll",roll_side()),
                       ("junction",junction(b.Hexagon("even",19,48),load_near(work,19))),
                       ("high-metrics",high_metrics(states,work))]:
            pad.st.arc.write(work/(stem+".json"),r)



def plot(file):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FormatStrFormatter
    r=json.loads((b.ROOT/"reports/bressloff-connection.json").read_bytes())
    ink="#182d42"
    teal="#007669"
    rust="#b74825"
    gray="#455d70"
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"text.color":ink,
                         "axes.labelcolor":gray,"xtick.color":gray,"ytick.color":gray})
    fig,(a,d)=plt.subplots(1,2,figsize=(13.5,6.8),gridspec_kw={"width_ratios":[1.45,1.]})
    fig.subplots_adjust(left=.085,right=.963,top=.72,bottom=.22,wspace=.265)
    fig.text(.055,.923,"FIGURE 38    /    STATIONARY SOLUTIONS OF THE ORIENTATION MODEL",color=teal,weight="bold")
    fig.text(.055,.85,"The unequal pattern meets the hexagon after a turn in gain.",size=20,weight="bold")
    for ax in (a,d):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=7)
        ax.grid(axis="y",color="#dce4e8")
        ax.set_axisbelow(True)
    rows=[p.get("reverse_99") or p["forward_99"] for p in r["high"]]+r["low"][1:]
    a.set_title("Two large waves and a smaller third wave",loc="left",weight="bold",pad=16)
    a.set_xscale("log")
    a.set_yscale("log")
    for key,color,label in [("y",teal,"Mean amplitude of the pair (Y)"),("x",rust,"Third amplitude (X)")]:
        values=[p["x"] if key=="x" else .5*(p["y"]+p["z"]) for p in rows]
        a.plot([100*p["excess"] for p in rows],values,"o-",ms=3,c=color,lw=2,label=label)
    a.set(xticks=[.07,.1,.2,.5,1,2,5,10],yticks=[.001,.002,.005,.01,.02,.05,.1,.2],
          xlabel="Gain above onset (%)",xlim=(.053,13),ylim=(.0008,.3))
    for axis in (a.xaxis,a.yaxis):
        axis.set_major_formatter(FormatStrFormatter("%g"))
        axis.set_minor_locator(matplotlib.ticker.NullLocator())
    a.legend(frameon=False,loc="upper left",fontsize=10)
    d.set_title("Where the amplitudes become equal",loc="left",weight="bold",pad=16)
    low=r["low"][20:]
    d.plot([100*p["excess"] for p in low],[p["ratio"] for p in low],"o-",ms=4,color=teal,lw=2)
    d.axhline(1.,ls="--",color=gray,lw=1)
    d.set(xlim=(.062,.083),ylim=(.21,1.31),xlabel="Gain above onset (%)",
          xticks=[.064,.068,.072,.076,.080],yticks=[.25,.5,.75,1,1.25])
    d.xaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    d.text(.0623,1.22,"Amplitude ratio X / Y",ha="left",color=gray,fontsize=10)
    x,y=r["junction"]["exchange"]*100,1.
    xf,yf=r["junction"]["fold"]["excess"]*100,r["junction"]["fold"]["ratio"]
    d.scatter([x,xf],[y,yf],s=56,color=rust,zorder=4)
    for point,where,label in [((x,y),(.077,.86),"Hexagon"),((xf,yf),(.072,.61),"Turn in gain")]:
        d.annotate(label,point,xytext=where,arrowprops=dict(arrowstyle="->",color=ink),fontsize=10)
    fig.text(.055,.093,"Left uses logarithmic axes. Right magnifies the turn near onset. Each dot is a corrected solution. Lines connect successive samples.",color=ink,fontsize=10.4)
    fig.text(.055,.05,"A separate family approaches the roll with a negative product of the three amplitudes. A connection to that family remains open.",color=gray,fontsize=10.4)
    file.parent.mkdir(exist_ok=True,parents=True)
    fig.savefig(file,dpi=150)
    plt.close(fig)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--states",type=Path)
    cli.add_argument("--work",type=Path)
    cli.add_argument("--group",choices=("forward-45","reverse-45","forward-99","reverse-99",
                                        "near","refine","check","all","assemble"),default="all")
    cli.add_argument("--out",type=Path)
    cli.add_argument("--plot",type=Path)
    args=cli.parse_args()
    if args.plot:
        plot(args.plot)
    else:
        if not args.work:
            cli.error("--work is required for a calculation")
        if args.group!="assemble":
            if not args.states and args.group not in ("near","forward-45","forward-99","refine"):
                cli.error("Supply --states for corrected restart or checks")
            run(args.states,args.work,args.group)
        elif not args.out:
            cli.error("--out is needed to assemble the report")
        if args.out:
            pad.st.arc.write(args.out,report(args.work))
