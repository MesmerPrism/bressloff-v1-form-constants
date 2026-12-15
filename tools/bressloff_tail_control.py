"""Field-based high/low Schur control for the Figure 38 linearization.

The calculation is intentionally a finite-field diagnostic.  It controls the
mixed Fourier blocks of the sampled Jacobian, while making no claim about the
continuous spatial or angular limits.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.fft import fft2, ifft2
from scipy.signal import resample
from scipy.special import roots_legendre

import bressloff_bandwidth as bw
import bressloff_joint as joint
from bressloff_sectors import Field, Sector
from bressloff_emergence import wave


SHIFT=(0.009003755154396532, 0.004017676080134898)
LOW_CUTOFF=99


def mode_masks(n, cutoff):
    if n < 1 or cutoff < 0 or cutoff >= n // 2 + 1:
        raise ValueError("cutoff must fit the centered Fourier band")
    k=np.arange(-(n//2), n//2 + 1)
    low=(np.abs(k)[:,None] <= cutoff) & (np.abs(k)[None,:] <= cutoff)
    return low, ~low


def schur_bound(*, low_gap, coupling, low_margin):
    if min(low_gap, coupling, low_margin) < 0:
        raise ValueError("gaps and norms must be nonnegative")
    remainder=coupling*coupling/low_gap if low_gap else float("inf")
    corrected=low_margin-remainder
    return dict(high_gap=float(low_gap), coupling=float(coupling),
                remainder=float(remainder), low_margin=float(low_margin),
                corrected_margin=float(corrected), certified=bool(corrected>0))


def continuous_high_bound(radius, schedule_error):
    if radius <= 8 or schedule_error < 0:
        raise ValueError("invalid high-frequency radius or quadrature error")
    angular=float(joint.tail_multiplier(radius))
    return dict(radius=float(radius),angular_bound=angular,
                schedule_error=float(schedule_error),finite_bound=angular+schedule_error)


def _radius(q, i, j, sx, sy):
    return float(q*np.hypot(i+sx-.5*(j+sy), np.sqrt(.75)*(j+sy)))


def minimum_high_radius(cutoff, sx, sy, q, n=None):
    if cutoff < 0:
        raise ValueError("negative cutoff")
    # A positive quadratic form is minimized outside the square on its
    # boundary. Enumerating the boundary and its nearest integer projections
    # is therefore also a certificate for the infinite lattice minimum.
    candidates=[]
    b=cutoff+1
    for i in (-b,b):
        j0=.5*(i+sx)-sy
        candidates.extend((i,int(np.floor(j0)),i,int(np.ceil(j0))))
    for j in (-b,b):
        i0=.5*(j+sy)-sx
        candidates.extend((int(np.floor(i0)),j,int(np.ceil(i0)),j))
    pairs=list(zip(candidates[::2],candidates[1::2]))
    global_radius=min(_radius(q,i,j,sx,sy) for i,j in pairs)
    finite_radius=global_radius
    if n is not None:
        ix=range(-(n//2),n//2+1)
        finite=[_radius(q,i,j,sx,sy) for i in ix for j in ix
                if abs(i)>cutoff or abs(j)>cutoff]
        if not finite:
            raise ValueError("finite band has no high modes")
        finite_radius=min(finite)
    return dict(cutoff=cutoff,global_integer_radius=float(global_radius),
                finite_radius=float(finite_radius),n=n)


def _fourier_action(v, slope, local, diag, mu):
    physical=ifft2(v, axes=(0,1), norm="forward")
    weighted=fft2(slope*physical, axes=(0,1), norm="forward")
    return mu*(weighted@local + weighted*diag)


def _dense_operator(slope, local, diag, mu):
    n,m=slope.shape[:2]
    m=slope.shape[2]
    size=n*n*m
    out=np.empty((size,size),dtype=complex)
    for col in range(size):
        v=np.zeros((n,n,m))
        v.reshape(-1)[col]=1.
        out[:,col]=_fourier_action(v,slope,local,diag,mu).reshape(-1)
    return out


def _dense_multiplication(slope):
    n,m=slope.shape[0],slope.shape[2]
    size=n*n*m
    out=np.empty((size,size),dtype=complex)
    for col in range(size):
        v=np.zeros((n,n,m))
        v.reshape(-1)[col]=1.
        out[:,col]=fft2(slope*ifft2(v,axes=(0,1),norm="forward"),
                        axes=(0,1),norm="forward").reshape(-1)
    return out


def synthetic_field(n, m, rng):
    """Small periodic field for an independent operator-assembly regression."""
    x=2*np.pi*np.arange(n)/n
    base=1.+.04*np.cos(x[:,None,None])+.03*np.cos(x[None,:,None])
    slope=np.broadcast_to(base,(n,n,m)).copy()
    local=rng.standard_normal((m,m))
    local=(local+local.T)/20.
    local+=np.eye(m)*.65
    diag=np.full((n,n,m),-.08)
    mu=.9
    return dict(slope=slope,local=local,diag=diag,mu=mu)


def small_grid_validation(field, cutoff):
    slope,local,diag,mu=(field[k] for k in ("slope","local","diag","mu"))
    n,m=slope.shape[:2]
    m=slope.shape[2]
    low,high=mode_masks(n,cutoff)
    mode=np.repeat(low[:,:,None],m,axis=2).reshape(-1)
    hmode=np.repeat(high[:,:,None],m,axis=2).reshape(-1)
    matrix=_dense_operator(slope,local,diag,mu)
    # Independent assembly: apply the physical multiplier column by column,
    # then compare with the same blocks obtained from the matrix-free action.
    hh=matrix[np.ix_(hmode,hmode)]
    hl=matrix[np.ix_(hmode,mode)]
    lh=matrix[np.ix_(mode,hmode)]
    probe=np.arange(matrix.shape[0],dtype=float)+1.
    probe/=np.linalg.norm(probe)
    expected=matrix@probe
    actual=np.empty_like(expected)
    actual[:]=_fourier_action(probe.reshape(n,n,m),slope,local,diag,mu).reshape(-1)
    return dict(n=n,m=m,cutoff=cutoff,high_dimension=int(hmode.sum()),
                translation_modes="not measured",
                high_symmetric_margin=float(-np.linalg.eigvalsh((hh+hh.T)/2)[-1]),
                coupling=float(max(np.linalg.norm(hl,2),np.linalg.norm(lh,2))),
                low_symmetric_margin=float(-np.linalg.eigvalsh((matrix[np.ix_(mode,mode)]+matrix[np.ix_(mode,mode)].T)/2)[-1]),
                matrix_free_error=float(np.linalg.norm(actual-expected)),
                block_shapes={"HH":list(hh.shape),"HL":list(hl.shape),"LH":list(lh.shape)})


def selfadjoint_small_grid(field, cutoff, shift=(0.,0.)):
    """Independently assemble C=M^-1-mu D and check its off-block bound."""
    slope,local,diag,mu=(field[k] for k in ("slope","local","diag","mu"))
    n,m=slope.shape[0],slope.shape[2]
    low,high=mode_masks(n,cutoff)
    lmask=np.repeat(low[:,:,None],m,axis=2).reshape(-1)
    hmask=np.repeat(high[:,:,None],m,axis=2).reshape(-1)
    inv=_dense_multiplication(1./slope)
    d=np.zeros_like(inv)
    for col in range(inv.shape[1]):
        v=np.zeros((n,n,m)); v.reshape(-1)[col]=1.
        d[:,col]=(v@local+v*diag).reshape(-1)
    c=inv-mu*d
    hl=c[np.ix_(hmask,lmask)]
    lh=c[np.ix_(lmask,hmask)]
    smin,smax=float(slope.min()),float(slope.max())
    midpoint=(1./smin-1./smax)/2.
    return dict(n=n,m=m,cutoff=cutoff,shift=list(shift),selfadjoint=bool(
        np.max(np.abs(c-c.conj().T))<1.e-11),
        off_block_norm=float(max(np.linalg.norm(hl,2),np.linalg.norm(lh,2))),
        midpoint_bound=float(midpoint),inverse_range=[1./smax,1./smin],
        high_dimension=int(hmask.sum()),translation_modes="not measured")


def _controls(field, source, cutoff):
    """Selfadjoint Schur control for C=M^-1-mu D."""
    n,m=field.a.h.n,field.a.h.m
    reference=wider_reference(n)
    if reference["field"]["sha256"] != digest(Path(source)):
        raise ValueError("Field hash does not match wider report")
    radius=minimum_high_radius(cutoff,*SHIFT,field.a.h.c["critical_q"],n)
    tail=continuous_high_bound(radius["global_integer_radius"],
                               reference["field"]["schedule"]["bound"])
    h=bw.b.Hexagon("even",n,m)
    dnorm=float(np.linalg.norm(h.local,2)+tail["finite_bound"])
    smin,smax=float(field.slope.min()),float(field.slope.max())
    high_gap=1./smax-field.a.mu*dnorm
    coupling=(1./smin-1./smax)/2.
    out=schur_bound(low_gap=max(0.,high_gap),coupling=coupling,low_margin=0.)
    out.update(n=n,m=m,p=field.a.p,cutoff=cutoff,shift=list(SHIFT),
               high_norm=float(field.a.mu*smax*dnorm),
               slope_min=smin,slope_max=smax,
               inverse_midpoint_bound=coupling,high_radius=radius,
               angular_tail=tail,high_modes=int((n*n-(2*cutoff+1)**2)*m),
               low_modes=int((2*cutoff+1)**2*m),
               orientation_block_norm=dnorm,field_rms=float(np.sqrt(np.mean(field.u**2))),
               low_margin_status="not certified; low block inverse/gap remains open",
               form="selfadjoint C=M^-1-mu*D; cross block is P_H M^-1 P_L",
               translation_modes="not asserted at nonzero shift")
    return out


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def wider_reference(n):
    report=Path(__file__).resolve().parents[1]/"reports"/"bressloff-wider.json"
    data=json.loads(report.read_bytes())
    rows=[row for row in data["rows"] if row["field"]["n"]==n]
    if len(rows)!=1:
        raise ValueError(f"Missing unique wider reference for {n}")
    row=rows[0]
    if row["rate"]["aperture_nodes"]!=row["field"]["schedule"]["nodes"]:
        raise ValueError("Wider report aperture provenance is inconsistent")
    return row


def small_grid_field_validation(field):
    """Direct dense-vs-matrix-free check on a resampled archived field."""
    n=11
    slope=resample(resample(field.slope,n,axis=0),n,axis=1).real
    h=bw.b.Hexagon("even",n,field.a.h.m)
    ix=np.arange(-(n//2),n//2+1)
    pts,weights=roots_legendre(96)
    phi=np.pi*(np.arange(h.m)[:,None]/h.m+pts/3)
    co,si=np.cos(phi),np.sin(phi)
    diag=np.empty((n,n,h.m))
    for a,i in enumerate(ix):
        for b,j in enumerate(ix):
            x,y=wave(h.c,i+SHIFT[0],j+SHIFT[1])
            z=np.sqrt(.5)*(x*co+y*si)
            diag[a,b]=.1*((np.exp(-z*z)-np.exp(-9*z*z))@weights)
    result=small_grid_validation(dict(slope=slope,local=h.local,diag=diag,mu=field.a.mu),3)
    result["selfadjoint_blocks"]=selfadjoint_small_grid(
        dict(slope=slope,local=h.local,diag=diag,mu=field.a.mu),3,SHIFT)
    result["source_field_n"]=field.a.h.n
    result["resampling"]="Fourier resample of archived response slope to 11x11"
    return result


def measure(states, n, cutoff=LOW_CUTOFF):
    source=Path(states)/f"corrected-{n}.npy"
    if not source.exists():
        raise FileNotFoundError(source)
    u=np.load(source,allow_pickle=False)
    h=bw.b.Hexagon("even",n,48)
    a=bw.op.Padded(h,3*n)
    field=Field(a,u)
    reference=wider_reference(n)
    row=_controls(field,source,cutoff)
    row.update(source=str(source.name),sha256=digest(source),q=h.c["critical_q"],mu=a.mu,
               bias=h.bias,orientation_count=h.m,kind=h.c["kind"],kernel="finite",
               excess=.10,translation_modes="not measured",translation_note="nonzero fixed Bloch shift",
               wider_report_sha256=reference["field"]["sha256"],
               aperture_nodes=reference["rate"]["aperture_nodes"],
               aperture_schedule=reference["field"]["schedule"],
               operator_claim="sampled finite-field Schur energy bound")
    return row


def report(states, cutoff=LOW_CUTOFF):
    rows=[measure(states,n,cutoff) for n in (243,279)]
    source=Path(states)/"corrected-243.npy"
    u=np.load(source,allow_pickle=False)
    h=bw.b.Hexagon("even",243,48)
    field=Field(bw.op.Padded(h,729),u)
    small=small_grid_field_validation(field)
    del field,u
    return dict(format="bressloff-tail-control-v1",model_family="bressloff_orientation_hypercolumn",
        source_key="bressloff-2001",source_url="https://doi.org/10.1098/rstb.2000.0769",
        rights_status="generated summary metrics only",calibration_claim_allowed=False,
        public_claim_level="conditional numerical diagnostic",
        implementation_status="selfadjoint response-variable Schur control with continuous angular tail",
        references=["bressloff-wider-v1","bressloff-continuum-v1","bressloff-annulus-v1"],
        kind="even",kernel="finite",bias=.01,excess=.1,cell_degrees=120,m=48,
        aperture_nodes=[row["aperture_nodes"] for row in rows],
        angular_rule="continuous tail_multiplier plus wider-report schedule error",
        q=rows[-1]["q"],mu=rows[-1]["mu"],
        rate_benchmark=.001,shift=list(SHIFT),low_cutoff=cutoff,
        translation_claim="translation modes not measured; calculation uses a fixed nonzero shift",
        continuum_limit="not tested: finite spatial cutoff, fixed direction, finite angular rule",
        independent_small_grid=small,rows=rows)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--states",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--cutoff",type=int,default=LOW_CUTOFF)
    args=cli.parse_args()
    result=report(args.states,args.cutoff)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
