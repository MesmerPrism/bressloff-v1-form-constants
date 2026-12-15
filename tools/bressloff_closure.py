"""Bound shifted linear growth using interpolation of individual Fourier multipliers."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
import bressloff_gaps as g
from bressloff_gaps import s,w

BASIS=np.array([[1.,0.],[-.5,np.sqrt(.75)]])
STAR=np.array([(i,j) for i in range(-2,3) for j in range(-2,3)
               if i*i-i*j+j*j<=4])@BASIS
OFFSETS,WEIGHTS=w.spread()
PHI=np.pi*np.arange(48)[:,None]/48+OFFSETS
ANG=np.array([np.cos(PHI),np.sin(PHI)]).reshape(2,-1)
Q=s.b.Hexagon("even",11,48).c["critical_q"]


def low(xy):
    result=[]
    for start in range(0,len(xy),24):
        waves=(xy[start:start+24,None]+STAR).reshape(-1,2)
        z=-.5*(Q*(waves@ANG))**2
        k=.2*((np.exp(z)-np.exp(9*z)).reshape(len(waves),48,96)@WEIGHTS)
        result.append(k.reshape(-1,len(STAR)*48))
    return np.concatenate(result)


def curve_ceiling(lo,hi):
    """Upper bound on negative scalar second derivative, lo<=|t|<=hi."""
    u=lo*lo
    # (1-u) exp(-u/2) is nonpositive for u>=1.
    first=np.maximum(1-u,0.)*np.exp(-.5*u)
    v=np.clip(1/3,u,hi*hi)
    return .2*(first+(81*v-9)*np.exp(-4.5*v))


def far_bound():
    # Omitted k have norm >= sqrt(7), shift norm <= sqrt(3)/2.
    # Projection at each quadrature node depends only on radius
    # and angle relative to the aperture center (reflection symmetry).
    r0,r1=1.77,12.
    if not (1.<Q<1.004 and np.sqrt(7)-np.sqrt(.75)>r0):
        raise ValueError("Check geometry")
    m=512
    phi=(np.arange(m)+.5)*np.pi/(2*m)
    direction=np.abs(np.cos(phi[:,None]-OFFSETS))
    a,b=np.cos(OFFSETS),np.sin(OFFSETS)
    coeff=np.stack([a*a,a*b,b*b],axis=1)*WEIGHTS[:,None]
    upper=0.
    for left in np.arange(177,1200,12):
        r=np.arange(left,min(1200,left+12))[:,None,None]/100+.005
        width=.005+r*np.pi/(4*m)
        h=curve_ceiling(np.maximum(r*direction-width,0.),r*direction+width)
        x,y,z=(h@coeff).reshape(-1,3).T
        upper=max(upper,float(np.max((x+z+np.hypot(x-z,2*y))/2)))
    # On a larger radius, only one interval of width 2 asin(1.38/r1)
    # within the aperture can have |t|<1.38. Bound its total weight.
    arc=2*np.arcsin(1.38/r1)
    mass=max(WEIGHTS[(OFFSETS>=x)&(OFFSETS<=x+arc+1.e-12)].sum() for x in OFFSETS)
    tail=.918*mass+curve_ceiling(1.38,1.38)
    return dict(interior=upper,tail=float(tail),bound=float(1.001*1.004**2*max(upper,tail)))


def mesh(xy,z,lift=.32):
    # Triangulation choice affects tightness, not the inequality.
    hull=ConvexHull(np.c_[xy,z+.5*lift*np.sum(xy**2,axis=1)])
    tri=hull.simplices[hull.equations[:,2]<-1.e-10]
    p=xy[tri]
    a=np.abs(np.linalg.det(p[:,1:]-p[:,:1]))/np.sqrt(3)
    if abs(a.sum()-1.)>1.e-10:
        raise ArithmeticError("Invalid area")
    return tri,a


def pieces(xy,z,*,depth=5,lift=.32,inner=0.,far=.16):
    tri,a=mesh(xy,z,lift)
    coeff=low(xy)
    sq=np.sum(xy**2,axis=1)
    ids=np.arange(len(tri))
    weights=np.broadcast_to(np.eye(3),(len(ids),3,3))
    # Each leaf keeps its original parent and three barycentric coordinates.
    estimates=z[tri]
    for level in range(depth+1):
        parent=tri[ids]
        loc=weights@xy[parent]
        sides=loc-loc[:,[1,2,0]]
        diam2=np.sum(sides**2,axis=2).max(1)
        up=estimates.max(1)+.67*diam2/6+1.e-12
        inner_test=np.sum(loc**2,axis=2).max(1)<=inner**2
        ok=(up<0)|inner_test
        done=ok|(level==depth)
        yield loc[done],a[ids[done]]/4**level,up[done],inner_test[done]
        if done.all():
            break
        ids=ids[~done]
        u,v,w0=weights[~done].transpose(1,0,2)
        uv,vw,wu=(u+v)/2,(v+w0)/2,(w0+u)/2
        mid=np.stack((uv,vw,wu),axis=1)
        centers=mid@xy[tri[ids]]
        # Interpolated kernel error in each low mode at the three new midpoints.
        rounded,idx=np.unique(centers.reshape(-1,2),axis=0,return_inverse=True)
        table=low(rounded)
        errors=table[idx.reshape(-1,3)]-mid@coeff[tri[ids]]
        excess=1.001*errors.max(2)
        tail=.5*far*((mid@sq[tri[ids]][:,:,None]).squeeze(-1)-np.sum(centers**2,axis=2))
        midrates=(mid@z[tri[ids]][:,:,None]).squeeze(-1)+np.maximum(np.maximum(excess,tail),0.)
        def divide(x,y,z0,xy,yz,zx):
            return np.concatenate([np.stack(t,axis=1) for t in
                                   [(x,xy,zx),(xy,y,yz),(zx,yz,z0),(xy,yz,zx)]])
        weights=divide(u,v,w0,uv,vw,wu)
        estimates=divide(*estimates[~done].T,*midrates.T)
        ids=np.tile(ids,4)


PAIRS=[[126,62],[64,-62],[60,56],[3,-56],[91,0],[120,31],[89,-31],[245,83],[162,-83],[91,86],[5,-86],[120,86],[34,-86],[455,44],[411,-44],[213,127],[463,-206],[86,-127],[419,-162],[331,-206],[456,-89],[222,83],[139,-83],[42,21],[21,-21],[18,10],[9,-10],[73,29],[44,-29],[79,42],[37,-42],[51,13],[38,-13],[76,17],[59,-17],[70,48],[22,-48],[54,26],[28,-26]]
RADIUS=.0606
ALLOWANCE=1.e-6
VERTEX=5.e-6
FAR=.13


def corner(f,axis):
    """Fixed half step on one coordinate, interior band on the other."""
    h=f.a.h
    blk=object.__new__(s.Sector)
    blk.ix,blk.iy=(s.indices(h.n,.5 if j==axis else 0.) for j in range(2))
    blk.shape=(len(blk.ix),len(blk.iy),h.m)
    blk.size,blk.symbol=f.symbol(blk.shape)
    blk.local=h.local
    blk.mu=f.a.mu
    shift=(.5,.5)
    blk.diag=np.array([[s.lateral("even",h.m,*s.wave(h.c,i+.5,j+.5))
                        for j in blk.iy] for i in blk.ix])
    rate,err,v=blk.leading()
    r=dict(n=h.n,p=f.a.p,axis=axis,shape=list(blk.shape),rate=rate,eigen_residual=err,
           **g.probe(f.a,f.u,shift,blk.ix,blk.iy,v,rate))
    r["sign"]=s.spec.sign(r)
    w.validate(r)
    return r


def transfer(folder):
    from scipy.signal import resample
    f=np.load(folder/"restart-297.npy",allow_pickle=False)
    t=np.load(folder/"restart-396.npy",allow_pickle=False)
    k=np.arange(-99,100)
    def coeff(u,p):
        x=resample(resample(u,p,axis=0),p,axis=1)
        slope=s.b.response(x,.01)[1]
        return np.fft.fft2(slope,norm="forward")[np.ix_(k,k)],slope.min()
    errors=[]
    lower=1.
    for a,b in zip(f.T,t.T,strict=True):
        x,lo=coeff(a,297)
        y,_=coeff(b,990)
        lower=min(lower,float(lo))
        errors.append(float(np.sum(abs(x-y))))
    return dict(minimum=lower,coefficient_sum=max(errors))


def budgets(t):
    if not (t["minimum"]>.61 and 0<=t["coefficient_sum"]<2.e-8):
        raise ValueError("Check extended slope bounds")
    a=2*np.exp(-.045*(990-99))/(1-np.exp(-.045*990))
    alias=100**2*(2*a+a*a)/((1-.01**2)*np.cos(1.4)**2)
    kappa=np.sqrt(1.001/.60)
    slope_cost=2.e-8+alias
    even_gap=.0015-1.2*kappa*slope_cost
    inv=kappa/even_gap
    radius=1.e-9
    contract=inv*634*radius
    image=inv*(1.e-12+1.52e-19+634*radius**2/2)
    slope_cost+=99*np.sqrt(48)*radius*4/(3*np.sqrt(3)*(1-.01**2))
    change=1.2*kappa*slope_cost
    if not (image<radius and contract<1 and change<ALLOWANCE):
        raise ArithmeticError("Transfer exceeds budget")
    return dict(alias=float(alias),kappa=float(kappa),even_gap=float(even_gap),
                inverse=float(inv),radius=radius,contraction=float(contract),image=float(image),
                slope_change=float(slope_cost),change=float(change))


def edges(corners):
    old={s.residue(r["d"],r["i"],r["j"]):r for r in w.read("sectors")["rows"]+
         w.read("longwave")["new_cases"] if r["n"]==99}
    large=old[2,1,1]
    w.validate(large)
    results=[]
    for axis,corner_row in enumerate(corners):
        shape=[99,99,48]
        shape[axis]=100
        if (corner_row["axis"]!=axis or corner_row["shape"]!=shape or
                (corner_row["n"],corner_row["p"])!=(99,297)):
            raise ValueError("Wrong boundary band")
        ends=[old[s.residue(8,4,k) if axis==0 else s.residue(8,k,4)] for k in range(4)]
        ends.append(corner_row)
        for r in ends:
            w.validate(r)
        # Reindexing at a half step and joint inversion give both signs.
        top=max(r["rate"] for r in ends)+VERTEX+ALLOWANCE+.67/8**3
        results.append(dict(axis=axis,rates=[r["rate"] for r in ends],upper=top))
    return dict(axes=results,corner=large["rate"],upper=max(large["rate"]+VERTEX+ALLOWANCE,
                *[r["upper"] for r in results]))


def nodes(rows):
    if len(rows)!=len(PAIRS):
        raise ValueError("Missing or repeated measurements")
    for pair,r in zip(PAIRS,rows,strict=True):
        if [r["i"],r["j"]]!=pair or (r["d"],r["n"],r["p"])!=(1000,99,297):
            raise ValueError("Unmatched measurement")
        w.validate(r)
    xy,z=g.vertices(w.read("gaps")["rows"]+rows)
    return xy,z-g.SAFETY+VERTEX


def outer(xy,z,radius,depth=5):
    positive=area=disk=0.
    upper=-np.inf
    counts=[]
    for p,a,u,inside in pieces(xy,z+ALLOWANCE,depth=depth,inner=radius,far=FAR):
        area+=a.sum()
        disk+=a[inside].sum()
        positive+=a[(~inside)&(u>=0)].sum()
        counts.append(len(a))
        if (~inside).any():
            upper=max(upper,u[~inside].max())
    if abs(area-1.)>1.e-10:
        raise ArithmeticError("Incomplete partition")
    return dict(total=float(area),radius=radius,inner_triangles_area=float(disk),depth=depth,
                upper=float(upper),unresolved=float(positive),leaves=counts)


def assemble(rows,corners,t):
    xy,z=nodes(rows)
    inner=w.read("annulus")
    if not (inner["radius"]>=RADIUS and inner["lower_radius_exclusive"]==0 and
            inner["disk"]["upper_over_r2"]<0 and
            (inner["n"],inner["m"],inner["aperture_nodes"],inner["kind"],inner["excess"])==
            (99,48,96,"even",.10)):
        raise ValueError("Check central disk coverage and field")
    if len(corners)!=2:
        raise ValueError("Need both edge limits")
    tail=far_bound()
    if tail["bound"]>=FAR:
        raise ArithmeticError("Check tail constant")
    return dict(format="bressloff-closure-v1",model_family="bressloff_orientation_hypercolumn",
        source_key="bressloff-2001",source_url="https://doi.org/10.1098/rstb.2000.0769",
        rights_status="generated summary metrics only",calibration_claim_allowed=False,
        implementation_status="piecewise Fourier interpolation on the full phase square",
        public_claim_level="conditional numerical diagnostic",n=99,p=297,m=48,aperture_nodes=96,
        kind="even",cell_degrees=120,bias=.01,excess=.10,kernel="finite",
        references=["bressloff-gaps-v1","bressloff-filter-v1","bressloff-annulus-v1"],
        assumption="Leading rates bounded by vertex estimates plus the allowance. Requires the retained root, gap and numerical budgets.",
        vertex_allowance=VERTEX,transfer_allowance=ALLOWANCE,transfer=t,budgets=budgets(t),
        tail=tail,far=FAR,vertices=len(xy),outer=outer(xy,z,RADIUS),edges=edges(corners),
        rows=rows,corners=corners)


def report(work):
    def read(name):
        return json.loads((work/(name+".json")).read_bytes())
    return assemble([read(s.key(99,(1000,*pair))) for pair in PAIRS],
                    [read(f"corner-{axis}") for axis in (0,1)],read("transfer"))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--states",type=Path)
    cli.add_argument("--work",type=Path,required=True)
    cli.add_argument("--out",type=Path)
    cli.add_argument("--group",choices=["all","edges","shifts","assemble"],default="all")
    args=cli.parse_args()
    args.work.mkdir(exist_ok=True,parents=True)
    if args.group!="assemble":
        if args.states is None:
            cli.error("Supply --states to recompute the measurements")
        if args.group in ("all","edges"):
            s.op.st.arc.write(args.work/"transfer.json",transfer(args.states))
            f=s.load(args.states,99)
            for axis in (0,1):
                s.op.st.arc.write(args.work/f"corner-{axis}.json",corner(f,axis))
            del f
        if args.group in ("all","shifts"):
            g.run(args.states,args.work,[(1000,*pair) for pair in PAIRS])
    elif not args.out:
        cli.error("--out is needed to assemble the report")
    if args.out:
        s.op.st.arc.write(args.out,report(args.work))
