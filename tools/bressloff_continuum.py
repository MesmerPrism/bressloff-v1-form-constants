"""Spatial convergence of one fixed Bloch disturbance on the corrected 10% field."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.fft import fft2, ifft2, fftshift, ifftshift
from scipy.special import roots_legendre
import bressloff_bandwidth as bw
import bressloff_spatial_rates as sr
from bressloff_spatial_rates import w,s


NEW=(189,207,225)
ANCHOR=bw.tag(171,48,513)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def field_block(a,u):
    f=s.Field(a,u)
    slopes=dict(minimum=float(f.slope.min()),maximum=float(f.slope.max()))
    f.symbol(u.shape)
    del f.c,f.slope
    return f,slopes


def correct(a,u,*,diagonal=None):
    history=[]
    iterations=[]
    for step in range(7):
        rhs=a.rhs(u)
        error=float(abs(rhs).max())
        history.append(error)
        print(a.h.n,step,error,flush=True)
        if error<2.e-13:
            return u,history,iterations
        f,_=field_block(a,u)
        blk=s.Sector(f,(0.,0.))
        if diagonal is not None:
            if diagonal.shape!=blk.shape:
                raise ValueError("Expected the full signed band for the Newton operator")
            blk.diag=diagonal
        spec=fftshift(fft2(rhs,axes=(0,1),norm="forward"),axes=(0,1))
        if abs(spec.imag).max()>1.e-12:
            raise ArithmeticError("Lost inversion symmetry")
        dz,err,it=w.solve(blk,spec.real.copy())
        iterations.append(dict(iterations=it,residual=err))
        du=ifft2(ifftshift(dz,axes=(0,1)),axes=(0,1),norm="forward").real
        u=bw.b.even(u+du)
        del f,blk
    raise ArithmeticError("Newton limit")


def solve(states,work,n):
    anchor=bw.tag(171,48,513)
    source=states/(anchor+".npy")
    u=np.load(source,allow_pickle=False)
    print("grid",n,flush=True)
    h=bw.b.Hexagon("even",n,48)
    a=bw.op.Padded(h,3*n)
    v,hist,it=correct(a,bw.b.interpolate(u,h.mode.shape))
    info=bw.measure(a,v,hist,anchor)
    info.update(q=h.c["critical_q"],aperture_nodes=96,newton=it,
                source_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    target=work/(info["key"]+".npy")
    np.save(target,v,allow_pickle=False)
    info["sha256"]=hashlib.sha256(target.read_bytes()).hexdigest()
    s.op.st.arc.write(target.with_suffix(".json"),info)
    print("solved field",info,flush=True)
    f,slopes=field_block(a,v)
    rate=sr.measure(f)
    rate.update(slopes=slopes,sha256=info["sha256"])
    print("rate",rate,flush=True)
    s.op.st.arc.write(work/f"rate-{n}.json",rate)


def extrapolate(lo,hi,x,y,power,target=None):
    """Two-point y(n)=limit+amplitude*n^(-power) sensitivity calculation."""
    if not (0<lo<hi and power>0 and (target is None or target>hi)):
        raise ValueError("Invalid training or prediction grid")
    z=0. if target is None else (hi/target)**power
    return y+(y-x)*(1-z)/((hi/lo)**power-1)


def prediction(rate,radius,lo,hi,power):
    x,y=rate[lo]["rate"],rate[hi]["rate"]
    limit=extrapolate(lo,hi,x,y,power)
    d=1/((hi/lo)**power-1)
    width=(1+d)*radius[hi]+d*radius[lo]
    heldout=[]
    for n in NEW:
        if n>hi:
            pred=extrapolate(lo,hi,x,y,power,n)
            candidate=rate[n]["rate"]
            factor=(1-(hi/n)**power)*d
            bound=(1+factor)*radius[hi]+factor*radius[lo]
            heldout.append(dict(n=n,predicted=pred,actual=candidate,
                                change=abs(pred/candidate-1),
                                interval=sr.interval(pred,candidate,bound,radius[n])))
    return dict(training=[lo,hi],power=power,limit=limit,radius_from_rates=width,
                heldout=heldout,relative_to_last=abs(limit/rate[NEW[-1]]["rate"]-1))


def aperture_test(order,theta,r):
    x,wts=roots_legendre(order)
    t=r*np.cos(theta-x*np.pi/3)
    return float(.1*wts@(np.exp(-.5*t*t)-np.exp(-4.5*t*t)))


def witness(q,j):
    nodes,_=w.spread()
    k=len(nodes)//2
    phi=nodes[k]
    a,b=q*np.cos(phi),q*np.cos(phi-2*np.pi/3)
    i=int(round(1.-b*j/a))
    x,y=q*(i-.5*j),q*np.sqrt(.75)*j
    r=float(np.hypot(x,y))
    theta=float(np.arctan2(y,x))
    cut=8.
    ends=r*np.cos(theta+np.array([-np.pi/3,np.pi/3]))
    if not (np.pi/3<theta<2*np.pi/3 and ends[0]>cut and ends[1]<-cut):
        raise ValueError("Cannot bound aperture on this wave")
    # Change variables t = r cos(theta - angle) on a monotone interval.
    # Bound the central Jacobian and the positive Gaussian tail separately.
    mass=np.sqrt(2*np.pi)*(math.erf(cut/np.sqrt(2))-math.erf(3*cut/np.sqrt(2))/3)
    lo=.2*mass/(r*2*np.pi/3)
    hi=lo/np.sqrt(1-(cut/r)**2)+.2*np.exp(-.5*cut**2)
    sampled=float(s.lateral("even",48,x,y)[0])
    others=[aperture_test(t,theta,r) for t in (192,384,768)]
    return dict(i=i,j=j,wave_number=r,projection=float(a*i+b*j),native=sampled,
                exact_range=[float(lo),float(hi)],absolute_lower=float(max(0.,lo-sampled,sampled-hi)),
                orders=others)


def aperture(q):
    nodes,weights=w.spread()
    k=len(nodes)//2
    t=q*np.cos(nodes[k])
    contribution=.2*weights[k]*(np.exp(-.5*t*t)-np.exp(-4.5*t*t))
    return dict(node=k,angle=float(nodes[k]),weight=float(weights[k]),
                projection_target=float(t),operator_limsup_lower=float(contribution),
                orders=[192,384,768],modes=[witness(q,j) for j in [85,94,103,112,512,1024]])


def schedule(q,n,tolerance=1.e-8):
    """Sufficient order in exact arithmetic, uniform over the shifted band."""
    r=np.sqrt(.75)*q*n
    candidate=3*np.arange(10,401)/(100*np.pi*r)
    # |Im (R cos(theta - pi*z/3))| on the Bernstein ellipse rho=exp(h).
    imag=r*np.sinh(np.pi*np.sinh(candidate)/3)
    log_constant=np.log(1.6)+4.5*imag**2-np.log(-np.expm1(-candidate))
    m=np.ceil((log_constant-np.log(tolerance))/(2*candidate)).astype(int)
    best=int(np.argmin(m))
    h=float(candidate[best])
    nodes=int(m[best])
    return dict(n=n,max_wave_number=float(r),h=h,nodes=nodes,tolerance=tolerance,
                bound=float(np.exp(log_constant[best]-2*h*nodes)))


def defect(u,h,order):
    """Fixed-field defect under aperture refinement, with all other samples unchanged."""
    a=bw.op.Padded(h,3*h.n)
    response=bw.b.response(a.lift(u),h.bias)[0]
    projected=a.project(response)
    old=a.mu*a.native(response)-u
    diag=bw.aperture(h,order,h.c["critical_q"])
    change=a.mu*a.values(a.spectrum(response)*(diag-h.diag),h.n)
    delta=float(np.max(abs(h.diag-diag)))
    h.diag=diag
    new=a.mu*a.native(response)-u
    def rms(v):
        return float(np.sqrt(np.mean(v**2)))
    return dict(n=h.n,m=h.m,p=a.p,nodes=order,mu=a.mu,q=h.c["critical_q"],
                projected_rms=rms(projected),diagonal_change=delta,
                original_max=float(abs(old).max()),original_rms=rms(old),
                corrected_max=float(abs(new).max()),corrected_rms=rms(new),
                field_rms=rms(u),closure_max=float(abs(new-old-change).max()))


def check_aperture(work):
    n=NEW[-1]
    path=work/(bw.tag(n,48,3*n)+".npy")
    u=np.load(path,allow_pickle=False)
    h=bw.b.Hexagon("even",n,48)
    plan=schedule(h.c["critical_q"],n)
    row=defect(u,h,plan["nodes"])
    row.update(sha256=digest(path),
               rms_radius=abs(row["mu"])*row["projected_rms"]*plan["bound"])
    s.op.st.arc.write(work/"defect.json",row)
    print(row,flush=True)


def shifted_diagonal(h,k,shift,order):
    """High-order shifted symbol in Cartesian coordinates."""
    nodes,weights=roots_legendre(order)
    phi=np.pi*(np.arange(h.m)[:,None]/h.m+nodes/3)
    co,si=np.cos(phi),np.sin(phi)
    diag=np.empty(h.mode.shape)
    for l,i in enumerate(k+shift[0]):
        for n,j in enumerate(k+shift[1]):
            x,y=s.wave(h.c,i,j)
            d=.5*(x*co+y*si)**2
            diag[l,n]=.1*((np.exp(-d)-np.exp(-9*d))@weights)
    return diag


def control_probe(a,u,blk,v,rate,order):
    """Check two real perturbations of the nonlinear response and an independent polar symbol."""
    h,p=a.h,a.p
    mask=np.ix_(blk.ix%p,blk.iy%p)
    grid=2*np.pi*np.arange(p)/p
    carrier=np.exp(1j*(blk.shift[0]*grid[:,None]+blk.shift[1]*grid[None,:]))
    signal=np.zeros((p,p,h.m),dtype=complex)
    signal[mask]=v
    wave=ifft2(signal,norm="forward",axes=(0,1))*carrier[:,:,None]
    amp=2.e-4/abs(wave).max()
    base=bw.b.interpolate(u,wave.shape)
    def response(x):
        y=np.tanh(x)
        return y/(1-h.bias*y)
    def finite(x,step):
        return (response(base+step*x)-response(base-step*x))/(2*step)
    def der(x):
        return (4*finite(x,amp/2)-finite(x,amp))/3
    diff=der(wave.real)+1j*der(wave.imag)
    y=fft2(diff*carrier.conj()[:,:,None],axes=(0,1),norm="forward")[mask]
    nodes,wts=roots_legendre(order)
    phi=np.pi*(np.arange(h.m)[:,None]/h.m+nodes/3)
    diag=np.empty_like(blk.diag)
    for l,i in enumerate(blk.ix+blk.shift[0]):
        for n,j in enumerate(blk.iy+blk.shift[1]):
            x=i-j/2
            z=j*np.sqrt(.75)
            t=h.c["critical_q"]*np.hypot(x,z)*np.cos(phi-np.arctan2(z,x))
            diag[l,n]=.1*((np.exp(-.5*t*t)-np.exp(-4.5*t*t))@wts)
    rhs=a.mu*(y@h.local+y*diag)-v
    observed=float(np.vdot(v,rhs).real/np.vdot(v,v))
    return dict(observed_rate=observed,rate_error=abs(rate-observed),
                imaginary_residual=float(np.linalg.norm(rhs.imag)),
                finite_difference_residual=float(np.linalg.norm(rhs-rate*v)),
                diagonal_change=float(np.max(abs(diag-blk.diag))),verification_order=order)


def control(states,work):
    n,m,p=99,48,297
    key=bw.tag(n,m,p,True)
    base=sr.baseline()
    ref,=[r for r in w.read("bandwidth")["rows"] if r["key"]==key]
    path=states/(key+".npy")
    u=np.load(path,allow_pickle=False)
    h=bw.control_cell(n,m,768)
    a=bw.op.Padded(h,p)
    s.spec.check_reference(s.spec.observe(a,u),ref["field"])
    f,slopes=field_block(a,u)
    blk=s.Sector(f,tuple(base["shift"]))
    blk.diag=shifted_diagonal(h,blk.ix,blk.shift,768)
    print("control solver",flush=True)
    rate,err,v=blk.leading()
    row=dict(n=n,m=m,p=p,q=h.c["critical_q"],mu=a.mu,key=key,sha256=digest(path),
             aperture_nodes=768,slopes=slopes,rate=rate,eigen_residual=err,
             shift=list(blk.shift),degrees=base["degrees"],**control_probe(a,u,blk,v,rate,1024))
    row["sign"]=s.spec.sign(row)
    w.validate(row)
    s.op.st.arc.write(work/"control.json",row)
    print(row,flush=True)


def check_reference():
    prev=w.read("spatial-rates")
    base=sr.baseline()
    if (prev["format"]!="bressloff-spatial-rates-v1" or prev["rate_benchmark"]!=sr.BENCHMARK
            or prev["m"]!=48 or prev["aperture_nodes"]!=96 or prev["bias"]!=.01
            or prev["kernel"]!="finite" or prev["kind"]!="even" or prev["excess"]!=.1):
        raise ValueError("Unexpected baseline")
    rate={}
    radius={}
    for r,e in zip(prev["rows"],prev["spectral_distance_radii"],strict=True):
        if r["p"]==3*r["n"]:
            if r["shift"]!=base["shift"] or r["degrees"]!=base["degrees"]:
                raise ValueError("Different fixed direction")
            rate[r["n"]]=r
            radius[r["n"]]=e
    return prev,base,rate,radius


def assemble(rows,locked,stationary):
    prev,base,rate,radius=check_reference()
    if len(rows)!=len(NEW):
        raise ValueError("Missing new spatial grids")
    for n,row in zip(NEW,rows,strict=True):
        a=row["field"]
        r=row["rate"]
        if ((a["n"],a["m"],a["p"],a["aperture_nodes"],a["source"])!=(n,48,3*n,96,ANCHOR)
                or a["key"]!=bw.tag(n,48,3*n) or a["mu"]!=prev["mu"] or a["q"]!=prev["q"]
                or not (a["independent_residual"]<5.e-12 and a["field"]["residual"]<2.e-13)
                or a["field"]["native_y"]>=0 or a["field"]["excess"]!=.10
                or not abs(a["history"][-1]-a["field"]["residual"])<1.e-13
                or len(a["newton"])!=len(a["history"])-1
                or any(not t["residual"]<1.e-10 for t in a["newton"])):
            raise ValueError("Incorrect field, iteration history or branch")
        if ((r["n"],r["m"],r["p"],r["sha256"])!=(n,48,3*n,a["sha256"])
                or any(r[k]!=base[k] for k in ("degrees","shift","phase_pairs",
                                               "max_perturbation","richardson_ratio"))
                or abs(abs(r["rate"]-r["observed_rate"])-r["rate_error"])>1.e-18
                or not 0<=r["imaginary_residual"]<=r["finite_difference_residual"]):
            raise ValueError("Wrong wave vector, field or incomplete rate")
        w.validate(r)
        rate[n]=r
        radius[n]=sr.radius(r["eigen_residual"],**r["slopes"])
    pairs=[]
    for n,row in zip(NEW,rows,strict=True):
        for gap,key in ((18,"adjacent"),(36,"wide")):
            j=n-gap
            x,y=rate[j],rate[n]
            field=row[key]
            if ((field["coarse"],field["fine"])!=(j,n)
                    or field["change"]["within"]!=all(0<=field["change"][k]<=v
                                                       for k,v in bw.LIMITS.items())):
                raise ValueError("Wrong comparison or field limits")
            change=sr.change(x,y)
            bounds=sr.interval(x["rate"],y["rate"],radius[j],radius[n])
            pairs.append(dict(coarse=j,fine=n,field_change=field["change"]["field"],
                              field_within=field["change"]["within"],rate_change=change,
                              interval=bounds,within=change<=sr.BENCHMARK))
    if ((locked["n"],locked["m"],locked["p"],locked["key"])!=(99,48,297,bw.tag(99,48,297,True))
            or locked["shift"]!=base["shift"] or locked["degrees"]!=base["degrees"]
            or locked["mu"]!=prev["mu"] or locked["q"]!=prev["q"]
            or (locked["aperture_nodes"],locked["verification_order"])!=(768,1024)
            or not 0<=locked["diagonal_change"]<1.e-8
            or not 0<=locked["imaginary_residual"]<=locked["finite_difference_residual"]
            or not abs(abs(locked["rate"]-locked["observed_rate"])-locked["rate_error"])<=1.e-18):
        raise ValueError("Wrong aperture control")
    w.validate(locked)
    n=NEW[-1]
    plan=schedule(prev["q"],n)
    check=stationary
    expected=abs(prev["mu"])*check["projected_rms"]*plan["bound"]
    if ((check["n"],check["m"],check["p"],check["nodes"])!=(n,48,3*n,plan["nodes"])
            or check["sha256"]!=rows[-1]["field"]["sha256"]
            or check["q"]!=prev["q"] or check["mu"]!=prev["mu"]
            or not math.isclose(check["rms_radius"],expected,rel_tol=1.e-10)
            or not 0<=check["original_rms"]<=check["original_max"]<2.e-13
            or not 0<=check["corrected_rms"]<=check["corrected_max"]<math.inf
            or not 0<=check["closure_max"]<1.e-12):
        raise ValueError("Invalid fixed-field aperture check")
    er=sr.radius(locked["eigen_residual"],**locked["slopes"])
    shift=dict(change=sr.change(base,locked),
               interval=sr.interval(base["rate"],locked["rate"],radius[99],er))
    forecasts=[prediction(rate,radius,n-36,n,p) for n in (171,NEW[-1]) for p in (1,2,3)]
    return dict(format="bressloff-continuum-v1",model_family=prev["model_family"],
                source_key=prev["source_key"],source_url=prev["source_url"],
                rights_status="generated summary metrics only",calibration_claim_allowed=False,
                implementation_status="wider spatial Fourier cutoffs and held-out rate predictions",
                public_claim_level="conditional numerical diagnostic",references=[prev["format"],"bressloff-bandwidth-v1"],
                kind="even",kernel="finite",bias=.01,excess=.10,cell_degrees=120,m=48,
                aperture_nodes=96,q=prev["q"],mu=prev["mu"],seed=42,solver_tolerance=2.e-11,
                rate_benchmark=sr.BENCHMARK,field_limits=bw.LIMITS,sign_rule=prev["sign_rule"],
                shift_magnitude=1/128,relative_change_denominator="finer rate magnitude",
                new=rows,comparisons=pairs,predictions=forecasts,aperture=aperture(prev["q"]),
                control=locked,control_change=shift,aperture_defect=stationary,
                schedules=[schedule(prev["q"],n) for n in (99,171,*NEW)])


def report(states,work):
    anchor=w.read("bandwidth")
    fields={}
    info={}
    for n in (153,171):
        info[n]=sr.reference(anchor,n,3*n)
        fields[n]=np.load(states/(info[n]["key"]+".npy"),allow_pickle=False)
        if (fields[n].shape!=(n,n,48) or
                not abs(bw.b.mode_rms(fields[n])-info[n]["field"]["mode_rms"])<1.e-10):
            raise ValueError("Incorrect field reference")
    sha=digest(states/(ANCHOR+".npy"))
    rows=[]
    for n in NEW:
        key=bw.tag(n,48,3*n)
        meta=json.loads((work/(key+".json")).read_bytes())
        rate=json.loads((work/f"rate-{n}.json").read_bytes())
        path=work/(key+".npy")
        if meta["source_sha256"]!=sha or digest(path)!=meta["sha256"]:
            raise ValueError("Field bytes differ from checkpoint")
        fields[n]=np.load(path,allow_pickle=False)
        info[n]=meta
        row=dict(field=meta,rate=rate)
        for gap,label in ((18,"adjacent"),(36,"wide")):
            lo=n-gap
            metrics=bw.compare(fields[lo],info[lo],fields[n],info[n])
            row[label]=dict(coarse=lo,fine=n,change=metrics)
        rows.append(row)
    locked=json.loads((work/"control.json").read_bytes())
    if locked["key"]!=bw.tag(99,48,297,True) or locked["sha256"]!=digest(states/(locked["key"]+".npy")):
        raise ValueError("Different aperture input")
    return assemble(rows,locked,json.loads((work/"defect.json").read_bytes()))


def chart_data(d):
    lines={18:[],36:[]}
    for r in w.read("spatial-rates")["comparisons"]:
        if r["kind"]=="spatial":
            n=r["fine"][0]
            lines[n-r["coarse"][0]].append((n,100*r["relative_change"]))
    for r in d["comparisons"]:
        n=r["fine"]
        lines[n-r["coarse"]].append((n,100*r["rate_change"]))
    modes=[(2*r["j"]+1,r["native"],r["orders"][-1],*r["exact_range"])
           for r in d["aperture"]["modes"] if 2*r["j"]+1<=NEW[-1]]
    return lines,modes


def plot(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FormatStrFormatter
    d=w.read("continuum")
    lines,modes=chart_data(d)
    ink="#182d42"
    teal="#007669"
    coral="#b74825"
    grey="#516678"
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"text.color":ink,
                         "axes.labelcolor":grey,"xtick.color":grey,"ytick.color":grey})
    fig,(a,b)=plt.subplots(1,2,figsize=(13.2,6.7))
    fig.subplots_adjust(left=.085,right=.97,top=.72,bottom=.22,wspace=.31)
    fig.text(.055,.923,"FIGURE 38    /    SPATIAL CUTOFF AND ANGULAR INTEGRATION",color=teal,weight="bold")
    fig.text(.055,.844,"A finer spatial grid still leaves angular sampling error.",size=21,weight="bold")
    for ax in (a,b):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=7)
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#dce4e8")
    a.set_title("Change in weak-wave decay rate",loc="left",weight="bold",pad=16)
    for k,color in [(36,coral),(18,teal)]:
        n,vals=np.array(lines[k]).T
        a.plot(n,vals,"o-",lw=2,c=color,label=f"Step of {k} modes")
    a.axhline(100*d["rate_benchmark"],ls="--",lw=1.5,color=grey,label="0.1% benchmark")
    a.set(xticks=n,xlabel="Finer cutoff (modes per axis)",ylim=(0,.85))
    a.yaxis.set_major_formatter(FormatStrFormatter("%.1f%%"))
    a.legend(frameon=True,framealpha=1,facecolor="white",edgecolor="none",loc="upper right",fontsize=10)
    b.set_title("Lateral multiplier at the band edge  × 1,000",loc="left",weight="bold",pad=16)
    n,native,ref,lower,upper=np.array(modes).T
    b.vlines(n,1.e3*ref,1.e3*native,colors="#aec1ca",lw=3)
    b.scatter(n,1.e3*native,marker="o",s=62,color=coral,label="96 nodes",zorder=4)
    b.scatter(n,1.e3*ref,marker="D",s=47,color=teal,label="768 nodes",zorder=4)
    b.set(xticks=n,xlim=(164,232),ylim=(1.4,3.2),xlabel="Spatial cutoff (modes per axis)")
    b.legend(frameon=True,framealpha=1,facecolor="white",edgecolor="none",loc="upper right",fontsize=10)
    fig.text(.055,.098,"Left   A single disturbance at 26.45° and 1/128 of the critical wave number. Changes are relative to the finer rate.",color=grey,fontsize=10.6)
    fig.text(.055,.055,"Right   One high Fourier mode at each cutoff. The 768-node values lie inside the analytic bounds for the continuous aperture.",color=grey,fontsize=10.6)
    path.parent.mkdir(exist_ok=True,parents=True)
    fig.savefig(path,dpi=150)
    plt.close(fig)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--states",type=Path)
    cli.add_argument("--work",type=Path)
    cli.add_argument("--plot",type=Path,help="Generate the chart from the archived report")
    cli.add_argument("--out",type=Path)
    cli.add_argument("--n",type=int,choices=(99,*NEW),help="99 runs just the aperture control")
    cli.add_argument("--assemble",action="store_true")
    args=cli.parse_args()
    if args.plot:
        if args.n or args.work or args.states or args.out or args.assemble:
            cli.error("Use --plot independently of the calculation")
        plot(args.plot)
        cli.exit()
    if args.work is None or args.states is None:
        cli.error("Supply --work and --states")
    args.work.mkdir(exist_ok=True,parents=True)
    if args.assemble and (not args.out or args.n):
        cli.error("Use --assemble with --out and without --n")
    if not args.assemble:
        for n in (99,*NEW) if args.n is None else (args.n,):
            if n==99:
                control(args.states,args.work)
            else:
                solve(args.states,args.work,n)
                if n==NEW[-1]:
                    check_aperture(args.work)
    if args.out:
        s.op.st.arc.write(args.out,report(args.states,args.work))
