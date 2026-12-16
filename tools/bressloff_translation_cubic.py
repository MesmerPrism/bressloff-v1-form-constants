"""N21/M96 all-angle cubic translation certificate."""
import argparse, hashlib, json, math, os
from pathlib import Path
for _n in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[_n]='1'
import numpy as np
from scipy.sparse.linalg import LinearOperator, cg, eigsh
import bressloff_translation_refinement as ref
from bressloff_angular_rate import SHIFT

N, M = ref.N, ref.M
FLOATING_MARGIN = ref.FLOATING_MARGIN
ANNULI = ref.ANNULI
WEAK_RADIUS = float(np.linalg.norm(SHIFT))

def _paused(pause):
    return pause.exists() or (pause.parent.parent/'Figure38-122'/'PAUSE').exists()

def merge_intervals(intervals): return ref.merge_intervals(intervals)
def geometric_intervals(a,b,n): return ref.geometric_intervals(a,b,n)
def gaussian_derivative(x, order, weight=1.0):
    x=np.asarray(x,float)
    if order==0: return np.exp(-x*x/2)-weight*np.exp(-4.5*x*x)
    # probabilists' Hermite recurrence for d^n exp(-a*x^2/2)
    def one(rate):
        p=np.ones_like(x); q=-rate*x
        if order==1: return q*np.exp(-rate*x*x/2)
        for k in range(1,order): p,q=q, -rate*x*q-rate*k*p
        return q*np.exp(-rate*x*x/2)
    return one(1.0)-weight*one(9.0)

def _diag_tensor(order):
    u,du,w=ref._geometry(N,M,(0.,0.))
    f=gaussian_derivative(u,order,1.0) if order else gaussian_derivative(u,0,1.0)
    out=np.empty((2,)*order+(N,N,M))
    for ix in np.ndindex((2,)*order):
        prod=f
        for i in ix: prod=prod*du[i]
        out[ix]=0.1*np.sum(w[None,None,None,:]*prod,axis=3)
    return out.reshape((2,)*order+(N*N,M))

def cubic_tensor_norm(t):
    t=np.asarray(t,float)
    return float(np.sqrt(sum(np.linalg.norm(t[ix],2)**2 for ix in np.ndindex(t.shape[:-2]))))

def e2_tensor_norm(t): return cubic_tensor_norm(t)

def ordered_cubic_term(basis, h3_u, h2_jk_u, w_i, h1_k_wj):
    x=w_i.T@h2_jk_u
    return basis.T@h3_u/6.0-(x+x.T)/2.0+w_i.T@h1_k_wj

def remainder_bounds(b,l2,l3,l4,w,v):
    return (b*b*(l2*w*w/2+l3*w/3+l4*v*v/24)+b**3*l3*w*w/6,
            b*b*(l2*w/2+l3*v/6))

def _hd(op, diagonal, vector):
    z=vector.reshape(op.size,op.m)
    return (-ref.MU*op.S(op.S(z)*diagonal)).ravel()

def _project(b,x): return x-b@(b.T@x)

def _all_diagonal_derivatives():
    return [_diag_tensor(k) for k in (1,2,3)]

def off_axis_checks(op, basis, d3):
    """Difference H2 at actual displaced shifts instead of perturbing with H3."""
    checks = []
    step = 2.e-5
    for theta, phi in ((.37, -.81), (.98, 1.77)):
        d = np.array([np.cos(theta), np.sin(theta)])
        e = np.array([np.cos(phi), np.sin(phi)])
        def second(offset):
            _, h2 = ref.diagonal_derivatives(tuple(offset * e))
            return np.einsum("...ij,i,j->...", h2, d, d)
        empirical = (second(step) - second(-step)) / (2 * step)
        analytic = np.einsum("ijklm,i,j,k->lm", d3, d, d, e)
        z = basis[:, 0]
        fd = _hd(op, empirical, z)
        expected = _hd(op, analytic, z)
        error = float(np.linalg.norm(fd - expected) / np.linalg.norm(expected))
        if not np.isfinite(error) or error >= 1.e-6:
            raise ArithmeticError("H3 disagrees with displaced H2")
        checks.append(dict(theta=theta, phi=phi, step=step, relative_error=error))
    return checks

def _tensor_blocks(op, basis, W, d1, d2, d3):
    # Full ordered tensors; no parity or symmetry cancellation is used.
    t3=np.zeros((2,2,2,2,2)); e2=np.zeros((2,2,op.size*op.m,2))
    for i,j,k in np.ndindex(2,2,2):
        h3=np.column_stack([_hd(op,d3[i,j,k],basis[:,q]) for q in range(2)])
        h2jk=np.column_stack([_hd(op,d2[j,k],basis[:,q]) for q in range(2)])
        h1k=np.column_stack([_hd(op, d1[k], W[j,:,q]) for q in range(2)])
        t3[i,j,k]=ordered_cubic_term(basis,h3,h2jk,W[i],h1k)
    for i,j in np.ndindex(2,2):
        h2=np.column_stack([_hd(op,d2[i,j],basis[:,q]) for q in range(2)])
        h1w=np.column_stack([_hd(op,d1[i],W[j,:,q]) for q in range(2)])
        e2[i,j]=_project(basis,h2/2-h1w)
    return t3,e2

def annulus_lower_coefficient(a,b,a0_min,linear_norm,curvature_min,curvature_norm,e0,e1,e2,l1,l2,l3,l4,w,g,tau=0.,t3_norm=0.):
    v=float(np.sqrt(1+(b*w)**2))
    comp=float(g-tau-b*l1-.5*b*b*l2-b**3*l3/6 )
    e_rem,b_rem=remainder_bounds(b,l2,l3,l4,w,v)
    e_over=float(e0/a+e1+b*e2+b_rem+tau*v/a)
    cubic_loss=b*t3_norm
    loss=float(cubic_loss+e_rem+tau*v*v/a**2)
    schur=None if comp<=0 else float(e_over*e_over/comp)
    coeff=None if comp<=0 else float((min(0.,a0_min)-FLOATING_MARGIN)/a**2-linear_norm/a+curvature_min-loss-schur)
    return {'a':float(a),'b':float(b),'v_b':v,'complement_lower':comp,'E_over_r_upper':e_over,
            'E2_norm':float(e2),'fourth_remainder':float(e_rem),
            'curvature_loss':loss,'schur_penalty_normalized':schur,'floating_margin':FLOATING_MARGIN,
            'normalized_lower_coefficient':coeff,'implied_minimum':None if coeff is None else coeff*a*a,
            'curvature_norm':float(curvature_norm),'cubic_T3_norm':float(t3_norm),'positive':bool(coeff is not None and coeff>0)}

def analyze(field,evidence,work,pause):
    if _paused(pause): raise RuntimeError('PAUSE marker present')
    op=ref.FourierOperator(ref.validate_field(field),(0.,0.)); size=op.size*op.m
    seed=np.linspace(1.,2.,size); seed/=np.linalg.norm(seed)
    lop=LinearOperator((size,size),matvec=lambda x:op.H(x.reshape(op.size,op.m)).ravel(),dtype=float)
    vals,vecs=eigsh(lop,k=4,which='SA',v0=seed,ncv=48,tol=ref.EIGEN_TOL,maxiter=1200)
    order=np.argsort(vals); vals=vals[order]; basis=vecs[:,order[:2]]
    if _paused(pause): raise RuntimeError('PAUSE marker present')
    h0=np.column_stack([op.H(basis[:,q].reshape(op.size,op.m)).ravel() for q in range(2)]); a0=basis.T@h0
    d1,d2,d3=_all_diagonal_derivatives()
    differences = off_axis_checks(op, basis, d3)
    first=np.empty((2,size,2))
    for i in range(2):
        for q in range(2): first[i,:,q]=_hd(op,d1[i],basis[:,q])
    def comp(x): return _project(basis,op.H(_project(basis,x).reshape(op.size,op.m)).ravel())
    clop=LinearOperator((size,size),matvec=comp,dtype=float); solved=np.empty((2,size,2)); residuals=[]
    for i,j in np.ndindex(2,2):
        rhs=_project(basis,first[i,:,j]); sol,info=cg(clop,rhs,rtol=1e-10,atol=0.,maxiter=800)
        if info: raise ArithmeticError('complement solve failed')
        solved[i,:,j]=sol; residuals.append(float(np.linalg.norm(comp(sol)-rhs)/max(np.linalg.norm(rhs),1e-300)))
    W=np.asarray([_project(basis,solved[i]) for i in range(2)])
    if _paused(pause): raise RuntimeError('PAUSE marker present')
    hw=np.asarray([np.column_stack([op.H(W[i,:,q].reshape(op.size,op.m)).ravel() for q in range(2)]) for i in range(2)])
    e0=float(np.linalg.norm(_project(basis,h0),2)); e1=float(np.sqrt(sum(np.linalg.norm(_project(basis,first[i]-hw[i]),2)**2 for i in range(2))))
    linear=np.asarray([basis.T@first[i]-W[i].T@h0-h0.T@W[i] for i in range(2)])
    K=np.empty((2,2,2,2))
    for i,j in np.ndindex(2,2):
        direct=basis.T@np.column_stack([_hd(op,d2[i,j],basis[:,q]) for q in range(2)])
        K[i,j]=.5*direct-W[i].T@first[j]-first[j].T@W[i]+W[i].T@hw[j]
    A=.5*(K[0,0]+K[1,1]); B=.5*(K[0,0]-K[1,1]); C=.5*(K[0,1]+K[1,0]); angular=ref._circle(A,B,C)
    t3,e2=_tensor_blocks(op,basis,W,d1,d2,d3); t3n=cubic_tensor_norm(t3); e2n=e2_tensor_norm(e2)
    h=ref.MU*op.upper**2; l1=float(h*np.max(np.linalg.norm(d1,axis=0))); l2=float(h*np.max(np.linalg.norm(d2,axis=(0,1))))
    l3=float(h*ref.third_directional_diagonal_bound()); fourth_scalar_sup=3.0
    l4=float(h*0.2*(1.0+81.0)*fourth_scalar_sup*(ref.Q*math.sqrt(1.5))**4)
    high=ref.high_bound(op); tau=ref.wider_tail_tau(high['slope_range'][1]); g=evidence['full_complement_lower']-e0; w=float(np.sqrt(sum(np.linalg.norm(W[i],2)**2 for i in range(2)))); old_l3=l3
    sym_a0=(a0+a0.T)/2; projected=float(np.linalg.eigvalsh(sym_a0)[0])
    if float(np.linalg.eigvalsh(sym_a0)[-1]) >= g: raise ArithmeticError('Weyl ordering failed')
    curvature_norm=float(np.hypot(np.linalg.norm(B,2),np.linalg.norm(C,2))); rows=[]
    linorm=float(np.sqrt(sum(np.linalg.norm(x,2)**2 for x in linear)))
    for a,b in ANNULI:
        new=annulus_lower_coefficient(a,b,projected,linorm,angular['enclosed_lower'],curvature_norm,e0,e1,e2n,l1,l2,l3,l4,w,g,tau,t3n)
        old=ref.annulus_lower_coefficient(a,b,projected,linorm,angular['enclosed_lower'],curvature_norm,e0,e1,l1,l2,old_l3,w,g,tau)
        new['old_normalized_lower_coefficient']=old['normalized_lower_coefficient'] if new['complement_lower']>0 else None; rows.append(new)
    grid=[]
    for a,b in geometric_intervals(5e-4,WEAK_RADIUS,20):
        new=annulus_lower_coefficient(a,b,projected,linorm,angular['enclosed_lower'],curvature_norm,e0,e1,e2n,l1,l2,l3,l4,w,g,tau,t3n)
        old=ref.annulus_lower_coefficient(a,b,projected,linorm,angular['enclosed_lower'],curvature_norm,e0,e1,l1,l2,old_l3,w,g,tau)
        new['old_normalized_lower_coefficient']=old['normalized_lower_coefficient'] if new['complement_lower']>0 else None; grid.append(new)
        if new['complement_lower'] <= 0.0: break
    if _paused(pause): raise RuntimeError('PAUSE marker present')
    pos=[r for r in rows+grid if r['positive']]; connected=merge_intervals((r['a'],r['b']) for r in pos)
    direct=[]
    limiting = max((r['b'] for r in pos), default=ANNULI[0][1])
    for radius in sorted(set(ANNULI[0] + (limiting, WEAK_RADIUS))):
        shifted=ref.FourierOperator(field,(radius,0.0)); ss=shifted.size*shifted.m
        slop=LinearOperator((ss,ss),matvec=lambda x,q=shifted:q.H(x.reshape(q.size,q.m)).ravel(),dtype=float)
        v0=np.linspace(1.0,2.0,ss); v0/=np.linalg.norm(v0)
        actual,vectors=eigsh(slop,k=4,which='SA',v0=v0,ncv=48,tol=ref.EIGEN_TOL,maxiter=1200)
        residual=[float(np.linalg.norm(slop@vectors[:,j]-actual[j]*vectors[:,j])) for j in range(4)]
        direct.append({'radius':float(radius),'angle':0.0,'eigenvalues_first_four':actual.tolist(),'eigsh_residuals':residual,'max_eigsh_residual':max(residual)})
    work.mkdir(parents=True,exist_ok=True); (work/'status.txt').write_text('finished; cubic all-angle N21/M96\n',encoding='utf-8')
    return {'off_axis_checks':differences,'ordinary_eigenvalues_first_four':vals.tolist(),'ordinary_low_projected_block':a0.tolist(),'basis_defect':e0,'projected_low_block_min':projected,'weyl_ordering_satisfied':True,'initial_weyl_rhs':g,'complement_solve_max_relative_residual':max(residuals),'angular_metadata':{'shift':list(SHIFT),'weak_radius':WEAK_RADIUS,'circle_enclosure':angular,'k':angular['enclosed_lower']},'multiplier_bounds':{'h':h,'l1':l1,'l2':l2,'l3':l3,'l4':l4,'fourth_scalar_sup':fourth_scalar_sup},'tensor_bounds':{'T3_norm_uniform':t3n,'E2_norm_uniform':e2n},'annulus_rows':rows,'geometric_grid_rows':grid,'direct_endpoint_checks':direct,'evidence':evidence,'conditional_positive_radii':{'status':'positive conditional annulus' if pos else 'obstructed','connected_union':connected,'qualifying_union':connected if len(connected)!=1 else [connected[0][0],connected[0][1]],'qualifying_ranges':[[r['a'],r['b']] for r in pos]}}

def main():
    p=argparse.ArgumentParser(); p.add_argument('--field',type=Path,required=True); p.add_argument('--spectrum',type=Path,required=True); p.add_argument('--gap',type=Path,required=True); p.add_argument('--window',type=Path,required=True); p.add_argument('--work',type=Path,required=True); p.add_argument('--out',type=Path,required=True); p.add_argument('--pause',type=Path,required=True); a=p.parse_args()
    if _paused(a.pause): raise RuntimeError('PAUSE marker present')
    field=ref.validate_field(np.load(a.field,allow_pickle=False)); ref.check_field_evidence(a.field,a.gap,a.window); ev=ref.evidence_certificate(a.spectrum,a.gap,a.window)
    result={'format':'bressloff-translation-cubic-v1','model_family':'bressloff_orientation_hypercolumn','source_key':'bressloff-2001','implementation_status':'independent N21/M96 all-angle cubic translation extension','public_claim_level':'conditional finite sampled sign; no stability claim','rights_status':'generated summary metrics only','calibration_claim_allowed':False,'stability_claim_allowed':False,'n':N,'m':M,'input':{'shape':list(field.shape),'sha256':ref.sha256(a.field)},'evidence_paths':ref.PRIOR_REPORTS,'method':'fresh U,W projected solves; full T3 and E2 tensors; uniform l2 operator-norm bounds; fourth-order native Gaussian remainder; true complementary gap minus e0 and tail; 5e-12 margin; circle enclosure; independent endpoint eigsh spot checks with residuals, excluded from coverage','control':analyze(field,ev,a.work,a.pause),'false_claims':['No exact neutrality, continuum, global, calibration, or stability claim.','Positive intervals are conditional finite-grid certificates, not empirical coverage beyond the stated remainder bounds.','Direct eigsh endpoint checks are spot checks only and do not establish all-angle coverage.'],'reproducible_cli':'$env:OPENBLAS_NUM_THREADS=\'1\'; $env:OMP_NUM_THREADS=\'1\'; $env:MKL_NUM_THREADS=\'1\'; $env:PYTHONPATH=\'tools\'; python tools/bressloff_translation_cubic.py --field Figure38-120/schur_refinement/corrected-n21-5n.npy --spectrum reports/bressloff-schur-refinement.json --gap reports/bressloff-schur-gap.json --window reports/bressloff-window-refinement.json --work Figure38-123/translation_cubic --out reports/bressloff-translation-cubic.json --pause Figure38-123/PAUSE'}
    a.out.parent.mkdir(parents=True,exist_ok=True); a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
if __name__=='__main__': main()
