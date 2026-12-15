"""Refine spatial bandwidth and lateral aperture together on the corrected branch."""
import argparse
import json
from pathlib import Path
import numpy as np
import bressloff_continuum as c
import bressloff_sector_probe as sp
from bressloff_continuum import bw,s,w,sr

GRIDS=(207,225)
write=s.op.st.arc.write


def tail_multiplier(r):
    """Uniform angular integral bound from one full period of the nonnegative kernel."""
    if not r>8:
        raise ValueError("The projection window must be strictly inside the wave radius")
    return .2*np.sqrt(2/np.pi)/np.sqrt(r*r-64)+.3*np.exp(-32)


def high_modes():
    """High-frequency compression in response coordinates, continuous aperture only."""
    src=w.read("continuum")
    h=bw.b.Hexagon("even",11,48)
    eig=np.linalg.eigvalsh(h.local)
    if (not np.allclose(h.local,h.local.T,rtol=0.,atol=1.e-14)
            or eig[-1]>1.000000001 or eig[-3]>.664
            or not 0<src["mu"]<=.995394 or src["bias"]!=.01
            or src["q"]<1.0036 or src["m"]!=48):
        raise ValueError("Check local spectrum and model constants")
    k=.995394/(1-.01**2)
    def upper(r):
        return k*(1.000000001+tail_multiplier(r))-1
    cell=np.sqrt(.75)
    count=int(np.floor(np.pi*(40/1.0036+cell)**2/cell))
    return dict(upper=upper(40),outside_207=upper(cell*1.0036*207/2),
                outside_225=upper(cell*1.0036*225/2),other_angles=k*(.664+.2)-1,
                dimension=2*count)


def gaussian_pair(d):
    # Skip |projection| >= 10. Normalized aperture error <= .2 exp(-50).
    inside=d<50.
    comp=d[inside]
    result=np.zeros_like(d)
    result[inside]=np.exp(-comp)-np.exp(-9*comp)
    return result


def shifted_symbol(h,ix,shift,order):
    nodes,weights=c.roots_legendre(order)
    phi=np.pi*(np.arange(h.m)[:,None]/h.m+nodes/3)
    co,si=np.cos(phi),np.sin(phi)
    table=np.empty((len(ix),len(ix),h.m))
    for l,i in enumerate(ix+shift[0]):
        for k,j in enumerate(ix+shift[1]):
            x,y=s.wave(h.c,i,j)
            table[l,k]=.1*(gaussian_pair(.5*(x*co+y*si)**2)@weights)
    return table


def full_symbol(h):
    indices=np.arange(-(h.n//2),h.n//2+1)
    j=indices[None,:]
    return h.diag[np.where(j<0,-indices[:,None],indices[:,None]),abs(j)]


def reference(n):
    rows=w.read("continuum")["new"]
    row,=[r for r in rows if r["field"]["n"]==n]
    return row


def correct(states,work,n):
    ref=reference(n)["field"]
    source=states/(ref["key"]+".npy")
    if c.digest(source)!=ref["sha256"]:
        raise ValueError("Different native starting field")
    u=np.load(source,allow_pickle=False)
    plan=c.schedule(ref["q"],n)
    print("Aperture",n,plan,flush=True)
    h=bw.control_cell(n,48,plan["nodes"])
    a=s.op.Padded(h,3*n)
    if a.mu!=ref["mu"] or h.c["critical_q"]!=ref["q"]:
        raise ValueError("Incompatible gain or wavelength")
    v,hist,it=c.correct(a,u,diagonal=full_symbol(h))
    info=bw.measure(a,v,hist,ref["key"],True)
    info.update(q=h.c["critical_q"],schedule=plan,newton=it,
                source_sha256=ref["sha256"],change=bw.compare(u,ref,v,info))
    target=work/f"corrected-{n}.npy"
    np.save(target,v,allow_pickle=False)
    info["sha256"]=c.digest(target)
    write(target.with_suffix(".json"),info)
    print("Field",n,hist,info["change"],flush=True)


def load_field(work,n):
    target=work/f"corrected-{n}.npy"
    info=json.loads(target.with_suffix(".json").read_bytes())
    if c.digest(target)!=info["sha256"]:
        raise ValueError("Field checksum mismatch")
    return np.load(target,allow_pickle=False),info


def measure(work,n,*,kernel=shifted_symbol):
    u,info=load_field(work,n)
    order=info["schedule"]["nodes"]
    base=sr.baseline()
    h=bw.b.Hexagon("even",n,48)
    a=s.op.Padded(h,3*n)
    if a.mu!=info["mu"] or h.c["critical_q"]!=info["q"]:
        raise ValueError("Gain or wavelength changed")
    # The field block uses the response slope only. Replace the entire
    # sector multiplier before any Jacobian action, including at the probe.
    f,slopes=c.field_block(a,u)
    blk=s.Sector(f,tuple(base["shift"]))
    if not np.array_equal(blk.ix,blk.iy):
        raise ValueError("Expected identical signed index sets")
    blk.diag=kernel(h,blk.ix,blk.shift,order)
    print("Shifted multiplier ready",n,flush=True)
    rate,err,v=blk.leading()
    print("Eigenpair",n,rate,err,flush=True)
    check=sp.probe(a,u,blk.shift,blk.ix,blk.iy,v,rate,order=order+128)
    row=dict(n=n,m=48,p=3*n,q=h.c["critical_q"],mu=a.mu,sha256=info["sha256"],
             aperture_nodes=order,verification_order=order+128,slopes=slopes,
             rate=rate,eigen_residual=err,shift=list(blk.shift),degrees=base["degrees"],**check)
    row["sign"]=s.spec.sign(row)
    w.validate(row)
    write(work/f"rate-{n}.json",row)
    print("Checked",row,flush=True)


def compare_rates(x,y):
    def radius(r):
        return sr.radius(r["eigen_residual"],**r["slopes"])
    delta=sr.change(x,y)
    if delta is None:
        raise ValueError("Undefined change at zero reference rate")
    lo,hi=sr.interval(x["rate"],y["rate"],radius(x),radius(y))
    result="unresolved"
    if hi is not None and hi<=sr.BENCHMARK:
        result="below"
    elif lo>sr.BENCHMARK:
        result="above"
    return dict(relative=delta,interval=[lo,hi],within=delta<=sr.BENCHMARK,classification=result)


def validate_change(row):
    if not (all(np.isfinite(row[k]) and row[k]>=0 for k in bw.LIMITS) and
            row["within"]==all(row[k]<=limit for k,limit in bw.LIMITS.items())):
        raise ValueError("Invalid field comparison")


def validate_row(source,n,row,ref):
    orig=ref["field"]
    a,r=row["field"],row["rate"]
    plan=c.schedule(source["q"],n)
    if (a["schedule"]!=plan or a["source_sha256"]!=orig["sha256"]
            or a["source"]!=orig["key"] or a["sha256"]!=r["sha256"]
            or a["field"]["native_y"]>=0 or a["field"]["excess"]!=.1
            or not 0<=a["independent_residual"]<5.e-12
            or not 0<=a["field"]["residual"]<2.e-13
            or len(a["newton"])!=len(a["history"])-1
            or any(not 0<=x["residual"]<1.e-10 for x in a["newton"])
            or not abs(a["history"][-1]-a["field"]["residual"])<1.e-13):
        raise ValueError("Invalid corrected solution or provenance")
    for obs in (a,r):
        if (obs["n"],obs["m"],obs["p"],obs["mu"],obs["q"])!=(n,48,3*n,source["mu"],source["q"]):
            raise ValueError("Wrong grid, wavelength or gain")
    if (r["aperture_nodes"]!=plan["nodes"] or r["verification_order"]!=plan["nodes"]+128
            or any(r[k]!=ref["rate"][k] for k in ("degrees","shift","phase_pairs",
                     "max_perturbation","richardson_ratio"))
            or not 0<=r["imaginary_residual"]<=r["finite_difference_residual"]
            or not abs(abs(r["observed_rate"]-r["rate"])-r["rate_error"])<=1.e-18):
        raise ValueError("Incompatible perturbation or numerical check")
    validate_change(a["change"])
    w.validate(r)


def assemble(rows,change):
    source=w.read("continuum")
    if len(rows)!=2:
        raise ValueError("Need both spatial cutoffs")
    validate_change(change)
    aperture=[]
    for row,n in zip(rows,GRIDS,strict=True):
        ref=reference(n)
        validate_row(source,n,row,ref)
        r=row["rate"]
        aperture.append(dict(n=n,**compare_rates(ref["rate"],r)))
    params={k:source[k] for k in ("model_family","source_key","source_url","public_claim_level",
        "rights_status","calibration_claim_allowed","kind","kernel","bias","excess","cell_degrees",
        "m","q","mu","seed","solver_tolerance","rate_benchmark","field_limits","sign_rule",
        "shift_magnitude","relative_change_denominator")}
    return dict(format="bressloff-joint-v1",**params,references=[source["format"]],
        implementation_status="corrected stationary fields and shifted growth under joint refinement",
        rows=rows,field_and_operator_changes=aperture,spatial_field=change,
        spatial_rate=compare_rates(rows[0]["rate"],rows[1]["rate"]),
        native_spatial_rate=compare_rates(*[reference(n)["rate"] for n in GRIDS]))


def report(work):
    fields=[]
    rows=[]
    for n in GRIDS:
        u,info=load_field(work,n)
        r=json.loads((work/f"rate-{n}.json").read_bytes())
        fields.extend((u,info))
        rows.append(dict(field=info,rate=r))
    return assemble(rows,bw.compare(*fields))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--states",type=Path)
    cli.add_argument("--work",type=Path,required=True)
    cli.add_argument("--out",type=Path)
    cli.add_argument("--group",choices=("all","field","rate","assemble"),default="all")
    cli.add_argument("--n",type=int,choices=GRIDS)
    args=cli.parse_args()
    if args.group in ("all","field") and not args.states:
        cli.error("--states must contain the 96-node fields")
    if args.group=="assemble" and (not args.out or args.n):
        cli.error("Use --out and both grids for assembly")
    args.work.mkdir(exist_ok=True,parents=True)
    for n in GRIDS if args.n is None else [args.n]:
        if args.group in ("all","field"):
            correct(args.states,args.work,n)
        if args.group in ("all","rate"):
            measure(args.work,n)
    if args.out:
        write(args.out,report(args.work))
