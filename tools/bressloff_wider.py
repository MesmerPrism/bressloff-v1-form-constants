"""Continue the 225-mode restart with the same gain, aperture budget and Bloch vector."""
import argparse
import json
from pathlib import Path
import numpy as np
import bressloff_joint as j
from bressloff_joint import c,bw,s,sr,w,sp,write

GRIDS=(243,261,279)


def symbol(h,ix,iy,shift,order):
    """Same Gauss nodes as the dense sum. Skip projections above 10 in magnitude."""
    t,weight=c.roots_legendre(order)
    angles=t*np.pi/3
    phi=np.pi*(np.arange(h.m)[:,None]/h.m+t/3)
    co,si=np.cos(phi),np.sin(phi)
    periodic=np.concatenate((angles-np.pi,angles,angles+np.pi))
    x,y=s.wave(h.c,ix[:,None]+shift[0],iy[None,:]+shift[1])
    x,y=np.broadcast_arrays(x,y)
    result=np.zeros((x.size,h.m))
    x,y=x.ravel(),y.ravel()
    for start in range(0,len(x),96):
        a,b=x[start:start+96],y[start:start+96]
        radius=np.hypot(a,b)
        half=np.arcsin(10/np.maximum(radius,10))[:,None]
        # Center the window on the direction perpendicular to the wave.
        delta=np.arctan2(b,a)[:,None]-np.pi*np.arange(h.m)/h.m
        center=delta%np.pi-np.pi/2
        left=np.searchsorted(periodic,center-half-1.e-12)
        right=np.searchsorted(periodic,center+half+1.e-12)
        # When all angles are admissible use exactly one full copy.
        all_nodes=radius<=10
        left[all_nodes],right[all_nodes]=order,2*order
        count=(right-left).ravel()
        end=np.cumsum(count)
        if end[-1]==0:
            continue
        offsets=end-count
        sel=np.repeat(np.arange(len(count)),count)
        node=(np.arange(len(sel))+(left.ravel()-offsets)[sel])%order
        channel=sel%h.m
        point=sel//h.m
        d=.5*(a[point]*co[channel,node]+b[point]*si[channel,node])**2
        terms=weight[node]*(np.exp(-d)-np.exp(-9*d))
        target=result[start:start+len(a)].reshape(-1)
        target[count>0]=.1*np.add.reduceat(terms,offsets[count>0])
    return result.reshape(len(ix),len(iy),h.m)


def field(states,work,n):
    src=w.read("joint")["rows"][-1]["field"]
    u,info=j.load_field(states,225)
    if src["sha256"]!=info["sha256"]:
        raise ValueError("Unexpected 225-mode input")
    h=s.b.Hexagon("even",n,48)
    a=s.op.Padded(h,3*n)
    plan=c.schedule(h.c["critical_q"],n)
    print("Stationary rule",n,plan,flush=True)
    ix=np.rint(np.fft.fftfreq(n)*n)
    h.diag=symbol(h,ix,np.arange(n//2+1),(0.,0.),plan["nodes"])
    v,hist,it=c.correct(a,s.b.interpolate(u,h.mode.shape),diagonal=j.full_symbol(h))
    row=bw.measure(a,v,hist,src["key"],True)
    row.update(q=h.c["critical_q"],schedule=plan,newton=it,
               source_sha256=src["sha256"],change=bw.compare(u,src,v,row))
    path=work/f"corrected-{n}.npy"
    np.save(path,v,allow_pickle=False)
    row["sha256"]=c.digest(path)
    write(path.with_suffix(".json"),row)
    print("Verified field",n,hist,row["change"],flush=True)


def rate(work,n):
    j.measure(work,n,kernel=lambda h,k,v,o:symbol(h,k,k,v,o))


PAIRS=((207,243),(225,243),(225,261),(243,261),(243,279),(261,279))


def assemble(rows,changes):
    source=w.read("joint")
    previous=source["rows"]
    if len(rows)!=len(GRIDS) or set(changes)!=set(PAIRS):
        raise ValueError("Incomplete grid sequence")
    rates={x["rate"]["n"]:x["rate"] for x in previous}
    for n,row in zip(GRIDS,rows,strict=True):
        j.validate_row(source,n,row,previous[-1])
        rates[n]=row["rate"]
        if (225,n) in changes and row["field"]["change"]!=changes[225,n]:
            raise ValueError("Inconsistent restart comparison")
    pairs=[]
    for low,high in PAIRS:
        j.validate_change(changes[low,high])
        pairs.append(dict(coarse=low,fine=high,field=changes[low,high],
                          rate=j.compare_rates(rates[low],rates[high])))
    params={k:source[k] for k in ("model_family","source_key","source_url","public_claim_level",
        "rights_status","calibration_claim_allowed","kind","kernel","bias","excess","cell_degrees",
        "m","q","mu","seed","solver_tolerance","rate_benchmark","field_limits","sign_rule",
        "shift_magnitude","relative_change_denominator")}
    return dict(format="bressloff-wider-v1",**params,references=[source["format"]],
                implementation_status="18- and 36-mode spatial increments at fixed orientation count",
                rows=rows,comparisons=pairs)


def report(states,work):
    fields={}
    rows=[]
    for ref in w.read("joint")["rows"]:
        n=ref["field"]["n"]
        fields[n]=j.load_field(states,n)
        if fields[n][1]!=ref["field"]:
            raise ValueError("Prior field metadata does not match joint study")
    for n in GRIDS:
        fields[n]=j.load_field(work,n)
        r=json.loads((work/f"rate-{n}.json").read_bytes())
        rows.append(dict(field=fields[n][1],rate=r))
    for n,(u,info) in fields.items():
        if u.shape!=(n,n,48) or not np.isfinite(u).all():
            raise ValueError("Unexpected orientation field")
    return assemble(rows,{(a,b):bw.compare(*fields[a],*fields[b]) for a,b in PAIRS})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--states",type=Path)
    cli.add_argument("--work",type=Path,required=True)
    cli.add_argument("--out",type=Path)
    cli.add_argument("--group",choices=("all","field","rate","assemble"),default="all")
    cli.add_argument("--n",type=int,choices=GRIDS)
    args=cli.parse_args()
    if args.group!="rate" and not args.states:
        cli.error("--states must contain the joint study fields")
    if args.group=="assemble" and not args.out:
        cli.error("Use --out for assembly")
    if args.out and (args.n or not args.states):
        cli.error("Assembly requires all grids and --states")
    args.work.mkdir(exist_ok=True,parents=True)
    for n in GRIDS if args.n is None else [args.n]:
        if args.group in ("all","field"):
            field(args.states,args.work,n)
        if args.group in ("all","rate"):
            rate(args.work,n)
    if args.out:
        write(args.out,report(args.states,args.work))
