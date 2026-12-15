"""Compare Figure 38's dimensionless geometry to stationary amplitude curves."""
import argparse
import io
import json
from pathlib import Path
from zipfile import ZipFile

from bressloff_hexagon import Hexagon, response
from bressloff_rectangle import even
import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres

ROOT=Path(__file__).resolve().parents[1]
HEIGHTS=np.arange(2,14)/20.
BRANCHES=("roll","zero","pi")


def read(name):
    return json.loads((ROOT/f"reports/bressloff-{name}.json").read_bytes())


def landmarks(r):
    # r=(2 gamma_120 - gamma_0)/gamma_0. Normalize by the roll crossing.
    if not r>0:
        raise ValueError("No roll stabilization in the positive-triad cubic system")
    return dict(gain_ratio=3+r,amplitude_ratio=1.,fold_gain=-r*r/(4*(3+2*r)),
                fold_amplitude=r/(2*(3+2*r)))


def cubic(c,p,r,t):
    v=p*(3+2*r)*c*c
    return np.stack((p*c*c,v-t*c,v+t*c))


def score(x,z):
    err=x-z
    def rms(a):
        return float(np.sqrt(np.mean(a*a)))
    return dict(lower_rms=rms(err[:,:7]),upper_rms=rms(err[:,7:]),
                upper_by_branch={name:rms(v[7:]) for name,v in zip(BRANCHES,err,strict=True)})


def compare(x,r,p=1.,t=None):
    if t is None:
        if r<=0:
            raise ValueError("A separate scale is required for a nonpositive gap")
        t=r
    c=HEIGHTS
    fixed=score(x,cubic(c,p,r,t))
    # Fit only the two linear scale factors below and including 0.4.
    basis=[cubic(c,1,r,0),cubic(c,0,r,1)]
    a=np.stack([b[:,:7].ravel() for b in basis],axis=1)
    u,v=np.linalg.lstsq(a,x[:,:7].ravel(),rcond=None)[0]
    if min(u,v)<=0:
        raise ValueError("Invalid common axis scales")
    aligned=dict(p=float(u),t=float(v),**score(x,cubic(c,u,r,v)))
    return dict(fixed=dict(p=p,t=t,**fixed),aligned=aligned)


def free_gap(x):
    """Fit the two curvatures separately, then impose a nonnegative gap."""
    c=HEIGHTS
    bases=[np.stack((c*c,0*c,0*c)),np.stack((0*c,c*c,c*c)),np.stack((0*c,-c,c))]
    matrix=np.stack([b[:,:7].ravel() for b in bases],axis=1)
    p,q,t=np.linalg.lstsq(matrix,x[:,:7].ravel(),rcond=None)[0]
    if min(p,q,t)<=0:
        raise ValueError("Degenerate branch scales")
    r=float((q/p-3)/2)
    free=dict(p=float(p),t=float(t),d_over_a=r,**score(x,cubic(c,p,r,t)))
    # q >= 3p is a half-space, so an excluded optimum projects to q=3p.
    constrained=free if r>=0 else dict(d_over_a=0.,**compare(x,0.,1.,1.)["aligned"])
    return dict(free=free,nonnegative=constrained)


def paths(pdf):
    import fitz
    groups=[]
    with fitz.open(pdf) as doc:
        for page in doc:
            shapes=page.get_drawings()
            for i in range(len(shapes)-10):
                group=shapes[i:i+11]
                if ([len(g["items"]) for g in group]==[2,1,2,4,1,2,4,4,4,4,1]
                        and [g["type"] for g in group]==["s"]*6+["f"]*4+["fs"]):
                    groups.append(group)
    if len(groups)!=1:
        raise ValueError("Expected one Figure 38 vector diagram")
    g=groups[0]
    if [q["dashes"].startswith("[]") for q in g[1:6]]!=[False,True,False,True,False]:
        raise ValueError("Unknown drawing style")
    boxes=np.array([list(q["rect"]) for q in g[6:10]])
    centers=(boxes[:,:2]+boxes[:,2:])/2
    radii=(boxes[:,2:]-boxes[:,:2])/2
    # Paths in drawing order, assembled from the individual Bezier strokes.
    b,c,h,s,t=[q["items"] for q in g[1:6]]
    roll=h[2:]+[("c",*t[0][:0:-1])]+[("c",*s[0][:0:-1])]
    return centers,radii,(roll,b+c+h[:2],t[1:])


def measure(diagram,count):
    centers,radii,strokes=diagram
    h,r,f,o=centers
    dh,dr,df,do=radii
    if not (f[0]<o[0]<r[0]<h[0] and r[1]<h[1]<f[1]<o[1]):
        raise ValueError("Unknown marker ordering")
    scales=np.array([r[0]-o[0],o[1]-r[1]])
    ratios={}
    intervals={}
    for point,radius,keys in ((h,dh,("gain_ratio","amplitude_ratio")),(f,df,("fold_gain","fold_amplitude"))):
        a=(point-o)*[1,-1]
        for j,key in enumerate(keys):
            ratios[key]=float(a[j]/scales[j])
            lo,hi=a[j]-radius[j]-do[j],a[j]+radius[j]+do[j]
            width=dr[j]+do[j]
            corners=[float(x/y) for x in (lo,hi) for y in (scales[j]-width,scales[j]+width)]
            intervals[key]=[min(corners),max(corners)]
    t=np.linspace(0,1,count+1)
    weights=np.stack(((1-t)**3,3*t*(1-t)**2,3*t*t*(1-t),t**3),axis=1)
    curves=[]
    for sequence in strokes:
        seg=[weights@np.array([list(v) for v in curve[1:]]) for curve in sequence]
        if any(np.linalg.norm(b[0]-a[-1])>.01 for a,b in zip(seg,seg[1:])):
            raise ValueError("Discontinuous branch")
        x,y=((np.concatenate(seg)-o)*[1,-1]/scales).T
        if not (np.all(np.diff(y)>=-1.e-10) and y.min()<HEIGHTS[0] and y.max()>HEIGHTS[-1]):
            raise ValueError("Amplitude samples outside common monotonic range")
        curves.append(np.interp(HEIGHTS,y,x))
    return dict(markers=ratios,intervals=intervals),np.array(curves)


def stationary(h,k,c):
    """Prescribe the critical Fourier components and solve for gain and shape."""
    amps=c*np.array(((1,0,0),(1,1,1),(-1,-1,-1))[k])
    w=h.waves.real
    z0=2*amps@w
    z=z0.copy()
    mu=h.c["critical_mu"]
    def complement(v):
        return v-2*(w@v/v.size)@w
    for _ in range(10):
        f,slope=response(z.reshape(h.mode.shape),h.bias)
        col=mu*h.apply(f).ravel()
        inner=z0@col
        gain=(z0@z0)/inner
        res=gain*col-z
        error=float(abs(res).max())
        if error<2.e-13:
            if abs(w@z/z.size-amps).max()>1.e-13:
                raise ArithmeticError("Wrong wave projections")
            return dict(excess=float(gain-1),residual=error)

        def action(v):
            u=even(complement(v).reshape(h.mode.shape))
            a=gain*mu*h.apply(slope*u).ravel()
            return v-complement(a-col*((z0@a)/inner))
        jac=LinearOperator((z.size,)*2,matvec=action,dtype=float)
        step,status=gmres(jac,complement(res),rtol=1.e-9,atol=1.e-14,restart=80,maxiter=8)
        if status:
            raise ArithmeticError("Stationary correction failed")
        z=z0+complement(even((z+step).reshape(h.mode.shape)).ravel())
    raise ArithmeticError(("Stationary residual",k,c,error))


def distance(h,u):
    # For a positive triad two translation phases align all three components.
    coeff=h.waves.conj()@u.ravel()/u.size
    c=np.sort(abs(coeff))
    total=float(np.mean(u*u))
    if not total>0 or np.prod(coeff).real<0 or abs(coeff.imag).max()>1.e-10:
        raise ValueError("Need a real positive-triad field or a pure mode")
    def error(proj):
        return float(np.sqrt(max(0.,1-2*np.dot(proj,proj)/total)))
    errors=dict(roll=error([c[2]]),two=error([np.mean(c[1:])]*2),
                hexagon=error([np.mean(c)]*3),triad=error(c))
    return dict(critical_share=float(2*np.dot(c,c)/total),amplitudes=c.tolist(),errors=errors)


def control(kind,curves):
    """Full field checks at fixed critical amplitudes using the prior crossings."""
    from scipy.optimize import minimize_scalar

    def crossing(name):
        return max((r for r in read(name)["crossings"]
                    if r["kind"]==kind and r["kernel"]=="finite" and r["bias"]==.01),
                   key=lambda r:r["n"])
    roll,hexagon=crossing("exchange"),crossing("hexagon")
    e,c=roll["excess"],roll["amplitude"]
    def branch(h):
        samples=[[stationary(h,k,z*c) for z in HEIGHTS] for k in range(3)]
        return np.array([[r["excess"]/e for r in line] for line in samples]),max(
            r["residual"] for line in samples for r in line)
    coarse,err1=branch(Hexagon(kind,17,24))
    h=Hexagon(kind,25 if kind=="bulk" else 19,48)
    a,d,eta=h.a,h.d,h.eta
    fine,err2=branch(h)
    delta=float(np.max(abs(fine-coarse)))
    center=eta/(2*h.total)
    fold=minimize_scalar(lambda z:stationary(h,1,z*center)["excess"],
                         method="bounded",bounds=(.5,1.5),options={"xatol":1.e-6})
    if not (fold.success and fold.fun<0 and .51<fold.x<1.49):
        raise ArithmeticError("Unresolved subcritical fold")
    # Independent check of the roll and positive-hexagon gain normalizations.
    anchors=[stationary(h,k,r["amplitude"]) for k,r in enumerate([roll,hexagon])]
    discrepancy=max(abs(t["excess"]/r["excess"]-1)
                    for t,r in zip(anchors,[roll,hexagon],strict=True))
    if not discrepancy<2.e-5:
        raise ArithmeticError(("Crossing mismatch",kind,discrepancy))
    return dict(kind=kind,coarse=[17,1 if kind=="bulk" else 24],fine=[h.n,h.m],
                roll_gains_stability=roll["branch"]=="leading",
                roll_excess=e,roll_amplitude=c,leading_rate_at_roll=roll["transverse_rate"],
                hexagon_excess=hexagon["excess"],hexagon_amplitude=hexagon["amplitude"],
                gain_ratio=hexagon["excess"]/e,amplitude_ratio=hexagon["amplitude"]/c,
                fold_gain=float(fold.fun/e),fold_amplitude=float(fold.x*center/c),
                d_over_a=d/a,cubic_landmarks=landmarks(d/a) if d>0 else None,
                cubic=compare(curves,d/a,a*c*c/e,eta*c/e),full_field=score(curves,fine),
                normalized_model_gains={k:v.tolist() for k,v in zip(BRANCHES,fine,strict=True)},
                max_residual=max(err1,err2),refinement=delta,anchor_discrepancy=discrepancy)


def endpoints(states):
    from bressloff_oversample_stability import Padded,observe,check_reference
    ref=read("bandwidth")
    if (ref["kind"],ref["kernel"],ref["bias"],ref["excess"])!=("even","finite",.01,.1):
        raise ValueError("Unexpected endpoint")
    rows=[]
    for n in (99,135,171):
        spec,=[r for r in [*ref["rows"],ref["extension"]]
               if (r["n"],r["m"],r["p"],r["aperture_nodes"])==(n,48,3*n,96)]
        name=spec["key"]+".npy"
        if states.is_dir():
            u=np.load(states/name,allow_pickle=False)
        else:
            with ZipFile(states) as archive:
                u=np.load(io.BytesIO(archive.read(name)),allow_pickle=False)
        h=Hexagon("even",n,48)
        obs=observe(Padded(h,3*n),u)
        check_reference(obs,spec["field"])
        rows.append(dict(n=n,m=48,p=3*n,excess=.1,residual=obs["residual"],
                         ratio=obs["ratio"],**distance(h,u)))
        del h,u
    return rows


def report(published,manuscript,states):
    source=paths(published)
    journal,x=measure(source,4096)
    author,y=measure(paths(manuscript),4096)
    delta=max(float(np.max(abs(x-y))),
              max(abs(v-author["markers"][k]) for k,v in journal["markers"].items()))
    sampling=float(np.max(abs(x-measure(source,1024)[1])))
    if delta>1.e-3 or sampling>1.e-5:
        raise ArithmeticError("Edition or interpolation mismatch")
    return dict(format="bressloff-figure38-v1",model_family="bressloff_orientation_hypercolumn",
                source_key="bressloff-2001",source_url="https://doi.org/10.1098/rstb.2000.0769",
                implementation_status="schematic landmarks, branch shapes and projected endpoint",
                public_claim_level="conditional diagnostic on unnumbered axes",
                rights_status="summary measurements and generated model data only",
                calibration_claim_allowed=False,figure=38,bias=.01,
                heights=HEIGHTS.tolist(),lower_count=7,metric="rms gain displacement in roll onset spans",
                published=journal,manuscript=author,edition_delta=delta,sampling_delta=sampling,
                scalar_limit=dict(markers=landmarks(1.),**compare(x,1.)),fit=free_gap(x),
                controls=[control(kind,x) for kind in ("bulk","even")],endpoints=endpoints(states))


def plot(data,path):
    """Draw generated summaries without reproducing the source illustration."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    ink,teal,coral,grey="#182d42","#007669","#b74825","#516678"
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"text.color":ink,
                         "axes.labelcolor":grey,"xtick.color":grey,"ytick.color":grey})
    fig,(left,right)=plt.subplots(1,2,figsize=(13.6,6.45))
    fig.subplots_adjust(left=.055,right=.95,top=.67,bottom=.26,wspace=.18)
    fig.text(.055,.923,"FIGURE 38    /    SOURCE COMPARISON",color=teal,weight="bold")
    fig.text(.055,.838,"The printed transitions sit closer together than the equations predict.",
             size=20,weight="bold")
    fig.text(.055,.735,"Where does the hexagon lose stability?",size=15,weight="bold")
    fig.text(.542,.735,"What is the corrected field closest to?",size=15,weight="bold")
    for ax in (left,right):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=7)
        ax.set_yticks([])
        ax.set_ylim(-.35,2.95)
        ax.grid(axis="x",color="#dce4e8")
        ax.set_axisbelow(True)
    published=data["published"]
    ratio=published["markers"]["gain_ratio"]
    lo,hi=published["intervals"]["gain_ratio"]
    scalar,even_control=data["controls"]
    if not scalar["roll_gains_stability"] or even_control["roll_gains_stability"]:
        raise ValueError("Unexpected roll crossings")
    items=[("Printed markers",ratio,coral),
           ("Scalar cubic limit",data["scalar_limit"]["markers"]["gain_ratio"],grey),
           ("Full scalar control",scalar["gain_ratio"],teal)]
    for k,(label,value,color) in enumerate(items):
        left.barh(2-k,value,height=.27,color=color)
        left.text(0,2.28-k,label,weight="bold")
        left.text(value+(.28 if k==0 else .09),2-k,f"{value:.2f}",va="center",color=color,weight="bold")
    left.errorbar([ratio],[2],xerr=[[ratio-lo],[hi-ratio]],fmt="none",ecolor=ink,capsize=5)
    left.set(xlim=(0,6.9),xticks=np.arange(7),xlabel="Excess gain at hexagon loss / excess gain at roll stabilization¹")
    end=data["endpoints"][-1]
    for k,(label,name) in enumerate([("Best roll","roll"),("Equal hexagon","hexagon"),
                                      ("Two equal waves","two")]):
        value=end["errors"][name]
        color=teal if k==2 else grey
        right.barh(2-k,value,height=.27,color=color)
        right.text(0,2.28-k,label,weight="bold")
        right.text(value+.012,2-k,f"{value:.1%}",va="center",color=color,weight="bold")
    right.set(xlim=(0,.88),xticks=np.arange(5)/5,xlabel="Relative field error at 10% above onset   ·   smaller is closer")
    right.xaxis.set_major_formatter(PercentFormatter(1.))
    fig.text(.055,.115,"¹ Both distances start at onset. Whiskers allow for marker size. The orientation model's roll remains unstable at its first crossing.",color=grey,fontsize=10)
    fig.text(.055,.067,f"The corrected field uses {end['n']} modes per axis and {end['m']} orientations. A third critical wave remains at {end['ratio']:.2%} of the larger waves.",color=grey,fontsize=10)
    path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,dpi=150)
    plt.close(fig)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--published",type=Path)
    cli.add_argument("--manuscript",type=Path)
    cli.add_argument("--states",type=Path)
    cli.add_argument("--out",type=Path)
    cli.add_argument("--plot",type=Path)
    args=cli.parse_args()
    if args.out:
        if not (args.published and args.manuscript and args.states):
            cli.error("Supply both PDF editions and the corrected fields for regeneration")
        data=report(args.published,args.manuscript,args.states)
        args.out.parent.mkdir(parents=True,exist_ok=True)
        args.out.write_bytes((json.dumps(data,indent=2,allow_nan=False)+"\n").encode())
    elif args.plot:
        data=read("figure38")
    else:
        cli.error("Specify --out or --plot")
    if args.plot:
        plot(data,args.plot)
