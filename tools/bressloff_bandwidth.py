"""Separate spatial, response and orientation sampling of one Figure 38 field."""
import argparse
import json
from pathlib import Path

import numpy as np
import bressloff_oversample as op
from bressloff_oversample import b
from bressloff_emergence import star, critical, wave
from bressloff_endpoint import LIMITS, coefficient
from scipy.special import roots_legendre


def aperture(h, order, q):
    pts, weights=roots_legendre(order)
    phi=np.pi*(np.arange(h.m)[:,None]/h.m + pts/3)
    co,si=np.cos(phi),np.sin(phi)
    diag=np.empty_like(h.diag)
    c=dict(h.c,critical_q=q)
    for i in range(-(h.n//2),h.n//2+1):
        for j in range(h.n//2+1):
            x,y=wave(c,i,j)
            d=.5*(x*co+y*si)**2
            diag[i,j]=.1*((np.exp(-d)-np.exp(-9*d))@weights)
    return diag


def control_cell(n, m, order=768):
    """Lock the wavelength and gain to the 48-angle cell and integrate the aperture more finely."""
    h=b.Hexagon("even",n,m)
    q,mu=critical("even",48,"finite")
    h.c.update(critical_q=q, critical_mu=mu)
    h.diag=aperture(h,order,q)
    x,y=2*np.pi*np.indices((n,n))/n
    waves=[np.exp(1j*(i*x+j*y))[:,:,None]*v*np.sqrt(m) for i,j,v,_ in star(h.c)]
    h.waves=np.array(waves).reshape(3,-1)
    h.mode=2*sum(waves).real
    return h


def compare(u, a, v, c):
    """Transfer the coarse field including the periodic angular coordinate."""
    for field,info in ((u,a),(v,c)):
        if field.shape != (info["n"],info["n"],info["m"]):
            raise ValueError("Wrong shape")
    j,k=a["field"],c["field"]
    if (j["excess"] != k["excess"] or abs(a["mu"]-c["mu"])>1.e-13 or
            j["native_y"]*k["native_y"]<=0):
        raise ValueError("Mismatched gain or spatial phase")
    pred=b.interpolate(u,v.shape)
    metrics=dict(field=b.relative(pred,v), wave=b.relative(coefficient(pred),coefficient(v)),
                 projection=float(abs(j["x"]-k["x"])/abs(k["x"])))
    return dict(**metrics,within=all(metrics[key]<=lim for key,lim in LIMITS.items()))


def solve(a, u):
    return op.correct(a,b.Solver(a.h),u)


def tag(n,m,p,control=False):
    return ("locked-" if control else "")+f"n{n}-m{m}-p{p}"


def measure(a, v, hist, origin, control=False):
    h=a.h
    result=dict(n=h.n,m=h.m,p=a.p,mu=a.mu,key=tag(h.n,h.m,a.p,control),
                source=origin,history=hist,**op.observe(a,v))
    return result


def base_fields(states=None):
    if states is not None:
        return {key:np.load(states/(key+".npy"),allow_pickle=False)
                for key in ("restart-297","cutoff-117")}
    v=op.sources()["restart"]
    for p in (198,297):
        v,_=solve(op.Padded(op.st.cell(99),p),v)
    fine=op.st.cell(117)
    u,_=solve(op.Padded(fine,351),b.interpolate(v,fine.mode.shape))
    return {"restart-297":v, "cutoff-117":u}


def first_extension():
    v=base_fields()["cutoff-117"]
    h=op.st.cell(135)
    return solve(op.Padded(h,405),b.interpolate(v,h.mode.shape))[0]


def bases(fields):
    prev=json.loads((b.ROOT/"reports/bressloff-oversample.json").read_bytes())
    refs={r["n"]:r["field"] for r in prev["corrections"]+prev["cutoff"]
          if r["p"]==3*r["n"]}
    result={}
    for n,key in ((99,"restart-297"),(117,"cutoff-117")):
        u=fields[key]
        a=op.Padded(op.st.cell(n),3*n)
        row=dict(n=n,m=48,p=3*n,mu=a.mu,key=key,**op.observe(a,u))
        if (row["field"]["native_y"]>=0 or
                any(abs(row["field"][j]-refs[n][j])>1.e-10 for j in ("x","ratio","mode_rms"))):
            raise ValueError(f"Different anchor {key}")
        row.update(q=a.h.c["critical_q"],aperture_nodes=96)
        result[key]=row
    result["cutoff-117"]["change"]=compare(fields["restart-297"],result["restart-297"],
                                          fields["cutoff-117"],result["cutoff-117"])
    result["cutoff-117"]["source"]="restart-297"
    return result


# Each entry specifies the sole predictor. The final three use a common
# physical wavelength and a refined angular aperture integral.
STEPS=(
    ("cutoff-117",135,48,405,False),
    ("n135-m48-p405",135,48,540,False),
    ("n135-m48-p405",153,48,459,False),
    ("restart-297",99,72,297,False),
    ("n99-m72-p297",99,96,297,False),
    ("n135-m48-p405",135,72,405,False),
    ("restart-297",99,48,297,True),
    ("n99-m72-p297",99,72,297,True),
    ("n99-m96-p297",99,96,297,True),
)


def run(fields, compute):
    rows=bases(fields)
    for source,n,m,p,control in STEPS:
        h=control_cell(n,m) if control else b.Hexagon("even",n,m)
        a=op.Padded(h,p)
        key=tag(n,m,p,control)
        print(key,flush=True)
        pred=b.interpolate(fields[source],h.mode.shape)
        v,hist=compute(key,a,pred)
        row=measure(a,v,hist,source,control)
        if (abs(hist[0]-np.max(abs(a.rhs(pred))))>1.e-12 or
                abs(hist[-1]-row["field"]["residual"])>1.e-13):
            raise ArithmeticError("Inconsistent iteration history")
        row.update(q=h.c["critical_q"],aperture_nodes=768 if control else 96,
                   change=compare(fields[source],rows[source],v,row))
        if control:
            # At the fixed physical wavelength test angular quadrature
            # once more at a higher order on the same stationary field.
            h.diag=aperture(h,1024,h.c["critical_q"])
            row["residual_1024"]=float(np.max(abs(a.rhs(v))))
            if not row["residual_1024"]<5.e-9:
                raise ArithmeticError("Aperture control requires refinement")
        fields[key]=v
        rows[key]=row
    extra=[]
    for lo,hi in ((48,72),(72,96),(48,96)):
        x,y=(tag(99,m,297,True) for m in (lo,hi))
        extra.append(dict(source=x,target=y,change=compare(fields[x],rows[x],fields[y],rows[y])))
    wider=[]
    for x,y in (("restart-297","n135-m48-p405"),("cutoff-117","n153-m48-p459")):
        wider.append(dict(source=x,target=y,change=compare(fields[x],rows[x],fields[y],rows[y])))
    return dict(format="bressloff-bandwidth-v1",model_family="bressloff_orientation_hypercolumn",
                source_key="bressloff-2001",source_url="https://doi.org/10.1098/rstb.2000.0769",
                implementation_status="retained spatial and angular refinement of the oversampled field",
                public_claim_level="conditional numerical diagnostic",calibration_claim_allowed=False,
                rights_status="generated summary metrics only",kind="even",kernel="finite",bias=.01,
                cell_degrees=120,cells=1,excess=.10,limits=LIMITS,reference="bressloff-oversample-v1",
                rows=list(rows.values()),locked_angles=extra,wider_steps=wider)


def extend(report,fields,compute):
    """Test one further 18-mode step and the corresponding 36-mode comparison."""
    lookup={r["key"]:r for r in report["rows"]}
    source,wide="n153-m48-p459","n135-m48-p405"
    h=b.Hexagon("even",171,48)
    a=op.Padded(h,513)
    pred=b.interpolate(fields[source],h.mode.shape)
    v,hist=compute(tag(171,48,513),a,pred)
    row=measure(a,v,hist,source)
    if (abs(hist[0]-np.max(abs(a.rhs(pred))))>1.e-12 or
            abs(hist[-1]-row["field"]["residual"])>1.e-13):
        raise ArithmeticError("Inconsistent extension history")
    row.update(q=h.c["critical_q"],aperture_nodes=96,
               change=compare(fields[source],lookup[source],v,row),
               wide_source=wide,wide_change=compare(fields[wide],lookup[wide],v,row),
               residual_684=float(np.max(abs(op.Padded(h,684).rhs(v)))))
    return dict(report,extension=row)


def study(states=None,save=None):
    def compute(key,a,pred):
        v,hist=solve(a,pred)
        op.st.save_field(save,key,v)
        return v,hist
    fields=base_fields(states)
    report=run(fields,compute)
    return extend(report,fields,compute)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--states",type=Path,help="Directory containing restart-297.npy and cutoff-117.npy")
    cli.add_argument("--save",type=Path,help="Optional directory for new fields")
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    op.st.arc.write(args.out,study(args.states,args.save))
