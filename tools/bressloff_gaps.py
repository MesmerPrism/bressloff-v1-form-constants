"""Conditional finite-wave bounds on the open reciprocal cell of the corrected field."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull, Delaunay
import bressloff_longwave as w
from bressloff_longwave import s
from bressloff_sector_probe import probe

EDGES=[(8,4,j) for j in range(-4,5)]+[(8,i,4) for i in range(-3,4)]


class Limit(s.Sector):
    """Fixed interior band, including its one-sided limits at the cell boundary."""
    def __init__(self,f,shift):
        h=f.a.h
        self.shift=shift
        self.ix=self.iy=np.arange(-(h.n//2),h.n//2+1)
        self.shape=(h.n,h.n,h.m)
        self.size,self.symbol=f.symbol(self.shape)
        self.mu=f.a.mu
        self.local=h.local
        x,y=shift
        self.diag=np.array([[s.lateral("even",h.m,*s.wave(h.c,i+x,j+y))
                             for j in self.iy] for i in self.ix])


def measure(f,case):
    d,i,j=case
    shift=(i/d,j/d)
    blk=Limit(f,shift)
    rate,err,v=blk.leading()
    r=dict(s.task(f.a.h.n,case),rate=rate,eigen_residual=err,
           **probe(f.a,f.u,shift,blk.ix,blk.iy,v,rate))
    r["sign"]=s.spec.sign(r)
    w.validate(r)
    return r


def run(states,work,cases):
    work.mkdir(parents=True,exist_ok=True)
    f=s.load(states,99)
    f.symbol(f.u.shape)
    del f.slope,f.c
    for case in cases:
        key=s.key(99,case)
        print(key,flush=True)
        r=measure(f,case)
        print(r["rate"],r["sign"],r["finite_difference_residual"],flush=True)
        s.op.st.arc.write(work/(key+".json"),r)


def graph(f):
    """Measure uniform norm bounds for the corrected translation plane."""
    from scipy.fft import fft2
    blk=Limit(f,(0.,0.))
    h=f.a.h
    k=blk.ix
    z=fft2(f.u,axes=(0,1),norm="forward")[np.ix_(k,k)].real
    x,y=s.wave(h.c,*np.meshgrid(k,k,indexing="ij"))
    # In slope-weighted coordinates the scalar product is u^T S v.
    def slope(a):
        return np.stack([blk.multiply(v.reshape(blk.shape)).ravel() for v in a])
    t=np.stack([z*v[:,:,None] for v in (x,y)]).reshape(2,-1)
    t=np.linalg.solve(np.linalg.cholesky(t@slope(t).T),t)
    st=slope(t)
    residual=np.stack([blk.action(v.reshape(blk.shape)).ravel()-v for v in t])
    deriv=w.derivatives(h).reshape(5,-1)
    # Bound operator norms via Frobenius norms over all Cartesian coefficients.
    # The monomial vectors (x,y) and (x^2,xy,y^2) both have norm <= 1.
    ampl=np.sqrt(1/(1-h.bias**2))
    velocity=blk.mu*ampl**2*np.max(np.linalg.norm(deriv[:2],axis=0))
    second=[blk.mu*d*st for d in deriv[2:]]
    errors=[]
    norm2=0.
    feedback=np.zeros((3,2,2))
    forcing=[blk.mu*d*st for d in deriv[:2]]
    for j in range(2):
        vs=[]
        for rhs in forcing[j]:
            v,err,it=w.solve(blk,rhs.reshape(blk.shape))
            print("corrector",j,it,err,flush=True)
            errors.append(err)
            vs.append(v.ravel())
        vs=np.array(vs)
        sv=slope(vs)
        norm2+=np.sum(vs*sv)
        for i in range(2):
            second[i+j]+=blk.mu*deriv[i]*sv
            feedback[i+j]+=forcing[i]@sv.T
    ref=w.read("longwave")["models"][0]
    diff=float(np.max(abs(feedback-ref["feedback"])))
    if diff>1.e-11:
        raise ArithmeticError("Correctors disagree with archived pencil")
    return dict(velocity=float(velocity),quadratic_residual=float(ampl*np.linalg.norm(second)),
                correctors=float(np.sqrt(norm2)),translation_error=float(ampl*np.linalg.norm(residual)),
                solve_error=float(ampl*np.linalg.norm(errors)),pinning=float(np.linalg.norm(st@residual.T,2)),
                curvature=ref["envelope"]["upper_bound"],feedback_error=diff,
                orthogonality_error=float(np.linalg.norm(t@st.T-np.eye(2))))


# All derivatives use Cartesian units of the critical wave number.
# Uniform upper bounds on ||H_j|| for Taylor coefficients j=2,3,4.
# H_0 is assumed <= -gap on the complement of the translation plane.
GAP=.0015
SAFETY=1.e-8
EXTRA=[(24,i,j) for i,j in [(4,-1),(5,1),(7,2),(5,4),(5,-2),(1,-4),(8,4),(4,-4),(2,-5),(7,5),(4,5),(1,5),(10,5),(5,-5),(10,2),(8,-2),(11,4),(7,-4)]]+[(96,i,j) for i,j in [(10,-5),(15,5),(5,-10),(15,10),(5,15),(10,15)]]


def graph_bound(g,lo,hi,gap=GAP):
    a=g["velocity"]
    b,c,d=1.02,1.55,2.1
    margin=gap-hi*a-hi**2*b
    if not (0.<lo<=hi and margin>0):
        raise ValueError("No separation of complementary modes")
    k=g["correctors"]
    # Energy of T+rW through second order. Odd terms vanish by parity.
    leading=g["pinning"]/lo**2+g["curvature"]+k*g["solve_error"]
    remainder=hi**2*(d+2*k*c+k*k*b)
    # Coupling to the complement, divided by r. The exact quadratic term
    # (H2 T + H1 W) is measured before applying the triangle inequality.
    leak=(g["translation_error"]/lo+g["solve_error"]+
          hi*g["quadratic_residual"]+hi**2*(c+b*k))
    cost=leak**2/margin
    return dict(lo=lo,hi=hi,gap=gap,margin=margin,leading=leading,
                remainder=remainder,coupling=cost,upper_over_r2=leading+remainder+cost)


def curvature():
    # Bound -f''(t) by splitting t^2 into bins. For u>=1 the first
    # contribution is nonpositive and the second decreases.
    u=np.arange(10001)/10000
    first=(1-u[:-1])*np.exp(-.5*u[:-1])
    v=np.clip(1/3,u[:-1],u[1:])
    second=9*(9*v-1)*np.exp(-4.5*v)
    scalar=.2*float(np.max(first+second))
    offsets,weights=w.spread()
    moment=.5*(1+abs(weights@np.exp(2j*offsets)))
    # q<1.004, mu<1, slope <= 1/(1-bias^2).
    raw=scalar*moment*1.004**2/(1-.01**2)
    if not (np.all(weights>0) and abs(weights.sum()-1)<1.e-13 and raw<.67):
        raise ArithmeticError("Unexpected kernel quadrature")
    return dict(scalar=scalar,moment=float(moment),bound=float(raw),used=.67)


def partition(pts,values,constant,depth=7):
    """Bound area by classifying entire triangles. Uncertain leaves count against coverage."""
    z=values+constant*.5*np.sum(pts**2,axis=1)
    if len(pts)==3:
        tri=np.array([[0,1,2]])
    elif np.linalg.matrix_rank(np.c_[pts,z,np.ones_like(z)])<4:
        # A lifted affine function has no 3-D hull. All interpolants agree.
        tri=Delaunay(pts).simplices
    else:
        hull=ConvexHull(np.c_[pts,z])
        tri=hull.simplices[hull.equations[:,2]<-1.e-10]
    # Every plane is an interpolant through actual input values.
    p=np.c_[pts,z][tri]
    a,b,c=p[:,:,:2].transpose(1,0,2)
    weights=.5*np.abs(np.linalg.det(np.stack([a-c,b-c],axis=1)))
    total=weights.sum()
    if not abs(total-ConvexHull(pts).volume)<1.e-10:
        raise ArithmeticError("Incomplete triangulation")
    weights/=total
    safe=uncertain=0.
    worst=-np.inf
    location=None
    for level in range(depth+1):
        if not len(p):
            break
        v=p[:,:,2]-.5*constant*np.sum(p[:,:,:2]**2,axis=2)
        edges=p[:,:,:2]-p[:,[1,2,0],:2]
        upper=v.max(1)+constant/6*np.sum(edges**2,axis=2).max(1)
        good=upper < -1.e-13
        bad=v.min(1)>1.e-13
        safe+=weights[good].sum()
        if level==depth:
            bad=~good
        uncertain+=weights[bad].sum()
        # Refine cells containing either a sign boundary or the possible maximum.
        if level==depth:
            idx=int(upper.argmax())
            worst=float(upper[idx])
            location=p[idx,:,:2].mean(0).tolist()
            break
        crossing=~(good|bad)
        keep=crossing|(upper>=v.max()-1.e-14)
        weights=np.tile(np.where(crossing[keep],weights[keep],0.)/4,4)
        a,b,c=p[keep].transpose(1,0,2)
        ab,bc,ca=(a+b)/2,(b+c)/2,(c+a)/2
        p=np.concatenate([np.stack(t,axis=1) for t in
                          [(a,ab,ca),(ab,b,bc),(ca,bc,c),(ab,bc,ca)]])
    if not abs(safe+uncertain-1.)<1.e-9:
        raise ArithmeticError("Lost area")
    return dict(negative=float(safe),unresolved=float(uncertain),triangles=len(tri),
                maximum=worst,near_maximum=location,subdivisions=depth)


FILL=[(24,11,7),(24,4,-7),(6,1,0),(32,6,3),(32,3,-3),(72,24,5),(72,19,-5),(32,4,-2),(32,6,2),(24,2,7),(24,5,7),(16,1,0)]
CASES=EDGES+EXTRA+FILL
BUDGET=dict(velocity=.077,quadratic_residual=.17,correctors=1.75,translation_error=5.e-11,
            solve_error=1.e-12,pinning=1.4e-12,curvature=-.00645)


def vertices(rows):
    # Closed square for the limiting interior operator. The original boundary
    # sectors use additional modes and must never be treated as its limits.
    pts={}
    def add(x,y,rate):
        if max(abs(x),abs(y))>.5 or (x,y) in pts or (-x,-y) in pts:
            raise ValueError("Invalid or duplicated vertex")
        pts[x,y]=pts[-x,-y]=rate+SAFETY
    for r in w.read("sectors")["rows"]+w.read("longwave")["new_cases"]:
        if r["n"]==99 and 2*max(abs(r["i"]),abs(r["j"]))<r["d"]:
            w.validate(r)
            add(r["i"]/r["d"],r["j"]/r["d"],r["rate"])
    model=w.read("longwave")["models"][0]
    for r in [model["peak"],model["reflected"],*model["longer"]]:
        w.validate(r)
        add(*r["shift"],r["rate"])
    for r in rows:
        add(r["i"]/r["d"],r["j"]/r["d"],r["rate"])
    return np.array(list(pts))@np.array([[1.,0.],[-.5,np.sqrt(.75)]]),np.array(list(pts.values()))


def coverage(rows):
    xy,heights=vertices(rows)
    if abs(ConvexHull(xy).volume-np.sqrt(.75))>1.e-10:
        raise ValueError("Missing corners")
    return dict(vertices=len(xy),**partition(xy,heights,curvature()["used"]))


def assemble(rows,measured):
    by_key={(r["d"],r["i"],r["j"]):r for r in rows}
    if set(by_key)!=set(CASES) or len(rows)!=len(CASES):
        raise ValueError("Incomplete or duplicated measurements")
    ordered=[by_key[k] for k in CASES]
    for r in ordered:
        w.validate(r)
        if r["n"]!=99 or r["p"]!=297:
            raise ValueError("Wrong field")
    if (not measured["feedback_error"]<1.e-11 or not measured["orthogonality_error"]<1.e-12
            or not all(measured[k]<=v for k,v in BUDGET.items())):
        raise ArithmeticError("Recheck graph budgets")
    h=s.b.Hexagon("even",11,48)
    if not (h.c["critical_q"]<1.004 and 1.1*h.c["critical_mu"]<1):
        raise ValueError("Unexpected kernel scale")
    bands=[graph_bound(BUDGET,lo,hi) for lo,hi in [(1.6e-5,.001),(.001,.009)]]
    growth=[coverage(ordered[:k]) for k in [len(EDGES),len(EDGES+EXTRA),len(CASES)]]
    return dict(format="bressloff-gaps-v1",model_family="bressloff_orientation_hypercolumn",
        source_key="bressloff-2001",source_url="https://doi.org/10.1098/rstb.2000.0769",
        rights_status="generated summary metrics only",calibration_claim_allowed=False,
        implementation_status="continuous interpolation and corrected translation bounds",
        public_claim_level="conditional numerical diagnostic",n=99,p=297,m=48,aperture_nodes=96,
        kind="even",cell_degrees=120,bias=.01,excess=.10,kernel="finite",
        references=["bressloff-longwave-v1","bressloff-sectors-v1"],
        assumption="Leading rates within allowance from above at all vertices. Complement gap for the separate near-zero estimate.",
        allowance=SAFETY,curvature=curvature(),graph=measured,budgets=BUDGET,bands=bands,
        coverage=growth,edge_limits=len(EDGES),rows=ordered)


def report(work):
    def read(name):
        return json.loads((work/(name+".json")).read_bytes())
    return assemble([read(s.key(99,c)) for c in CASES],read("graph"))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--states",type=Path)
    cli.add_argument("--work",type=Path,required=True)
    cli.add_argument("--group",choices=("all","edges","extra","fill","graph","assemble"),default="all")
    cli.add_argument("--out",type=Path)
    args=cli.parse_args()
    args.work.mkdir(exist_ok=True,parents=True)
    if args.group!="assemble":
        if args.states is None:
            cli.error("Supply --states for a new calculation")
        if args.group in ("all","graph"):
            data=graph(s.load(args.states,99))
            s.op.st.arc.write(args.work/"graph.json",data)
        if args.group!="graph":
            run(args.states,args.work,dict(all=CASES,edges=EDGES,extra=EXTRA,fill=FILL)[args.group])
    elif not args.out:
        cli.error("Supply --out for assembly")
    if args.out:
        s.op.st.arc.write(args.out,report(args.work))
