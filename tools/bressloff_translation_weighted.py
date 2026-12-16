"""Independent weighted-Schur N21/M96 translation-annulus study."""
import argparse, hashlib, json, math, os, sys
from pathlib import Path
for _n in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_n] = "1"
import numpy as np
from scipy.sparse.linalg import LinearOperator, cg, eigsh

HERE = Path(__file__).resolve().parent
N, M = 21, 96
FLOATING_MARGIN = 5e-12
WEAK_RADIUS = None
ANNULI = ((1e-4, 5e-4), (7e-5, 4.5e-4), (8e-5, 4.5e-4), (1e-4, 4e-4))


def load_ref_tools(path):
    path = Path(path).resolve()
    sys.path.insert(0, str(path))
    import bressloff_translation_refinement as ref
    global WEAK_RADIUS
    from bressloff_angular_rate import SHIFT
    WEAK_RADIUS = float(np.linalg.norm(SHIFT))
    return ref


def merge_intervals(intervals):
    result = []
    for a, b in sorted((float(a), float(b)) for a, b in intervals if a < b):
        if result and a <= result[-1][1]: result[-1][1] = max(result[-1][1], b)
        else: result.append([a, b])
    return result


def geometric_intervals(a, b, count):
    edges = np.geomspace(a, b, int(count) + 1)
    return [(float(x), float(y)) for x, y in zip(edges[:-1], edges[1:])]


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""): h.update(block)
    return h.hexdigest()


def gaussian_derivative(x, order, weight=1.0):
    x = np.asarray(x, float)
    def one(rate):
        if order == 0: return np.exp(-rate*x*x/2)
        p, q = np.ones_like(x), -rate*x
        if order == 1: return q*np.exp(-rate*x*x/2)
        for k in range(1, order): p, q = q, -rate*x*q-rate*k*p
        return q*np.exp(-rate*x*x/2)
    return one(1.0) - weight*one(9.0)


def diag_tensor(ref, order):
    u, du, weights = ref._geometry(N, M, (0., 0.))
    f = gaussian_derivative(u, order)
    out = np.empty((2,)*order + (N*N, M))
    for indices in np.ndindex((2,)*order):
        value = f
        for i in indices: value = value * du[i]
        out[indices] = .1*np.sum(weights[None,None,None,:]*value, axis=3).reshape(N*N, M)
    return out


def tensor_norm(tensor):
    return float(np.sqrt(sum(np.linalg.norm(tensor[ix], 2)**2 for ix in np.ndindex(tensor.shape[:-2]))))


def ordered_t3(u, wi, wj, h3, h2jk, h1k, i=0, j=0):
    del i, j
    # h2jk is H2_jk U; X = W_i' H2_jk U.
    x = wi.T @ h2jk
    # h3 is H3_ijk U and h1k is H1_k W_j.
    return u.T @ h3 / 6.0 - (x + x.T) / 2.0 + wi.T @ h1k


def row_coefficients(a, b, *, projected, linear_norm, k, e0, e1, w, tau,
                     l1, l2, l3, l4, t3, e2, e3, weighted_e2, g,
                     weyl_ordering):
    """Return both branches from the same trial cost, or null coefficients."""
    v = math.sqrt(1.0 + (b*w)**2)
    delta = tau + b*l1 + b*b*l2/2.0 + b**3*l3/6.0
    trial_loss = (tau*v*v/a**2 + b*t3
                  + b*b*(l2*w*w/2.0 + l3*w/3.0 + l4*v*v/24.0)
                  + b**3*l3*w*w/6.0)
    base = (min(0.0, projected) - FLOATING_MARGIN)/a**2 - linear_norm/a + k - trial_loss
    old_e = e0/a + e1 + b*e2 + b*b*(l2*w/2.0 + l3*v/6.0) + tau*v/a
    remainder = e0/a + e1 + b*b*e3 + b**3*(l3*w/6.0 + l4*v/24.0) + tau*v/a
    valid = bool(weyl_ordering and g > 0.0 and g-delta > 0.0)
    result = {"a": float(a), "b": float(b), "v_b": v, "g": float(g),
              "k": float(k), "projected": float(projected), "linear_norm": float(linear_norm),
              "e0": float(e0), "e1": float(e1), "w": float(w), "tau": float(tau),
              "l1": float(l1), "l2": float(l2), "l3": float(l3), "l4": float(l4),
              "t3": float(t3), "e2": float(e2), "e3": float(e3),
              "weighted_e2": float(weighted_e2), "Delta": float(delta),
              "trial_loss": float(trial_loss), "base": float(base),
              "weyl_ordering": bool(weyl_ordering), "positive_complement": bool(g-delta > 0.0),
              "old_E_over_r_upper": float(old_e), "weighted_remainder_over_sqrt_g": float(remainder/math.sqrt(g)) if g > 0 else None,
              "complement_lower": float(g-delta)}
    if not valid:
        result.update({"status": "failed", "old_normalized_lower_coefficient": None,
                       "normalized_lower_coefficient": None, "positive": None})
        return result
    old_penalty = old_e**2/(g-delta)
    weighted_e = b*weighted_e2 + remainder/math.sqrt(g)
    new_penalty = weighted_e**2/(1.0-delta/g)
    old_coeff, new_coeff = base-old_penalty, base-new_penalty
    result.update({"status": "valid", "old_schur_penalty": float(old_penalty),
                   "weighted_E_over_r_upper": float(weighted_e), "weighted_schur_penalty": float(new_penalty),
                   "old_normalized_lower_coefficient": float(old_coeff),
                   "normalized_lower_coefficient": float(new_coeff), "positive": bool(new_coeff > 0.0)})
    return result


def _project(basis, value): return value - basis @ (basis.T @ value)


def _hd(ref, op, diagonal, vector):
    z = vector.reshape(op.size, op.m)
    return (-ref.MU*op.S(op.S(z)*diagonal)).ravel()


def _paused(pause):
    return Path(pause).exists() or Path(pause).parent.parent.joinpath("Figure38-122", "PAUSE").exists()


def _check_finite_difference(ref, op, basis, d2, d3):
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
        fd = _hd(ref, op, empirical, z)
        expected = _hd(ref, op, analytic, z)
        error = float(np.linalg.norm(fd - expected) / np.linalg.norm(expected))
        if not np.isfinite(error) or error >= 1.e-6:
            raise ArithmeticError("H3 disagrees with displaced H2")
        checks.append(dict(theta=theta, phi=phi, step=step, relative_error=error))
    return max(r["relative_error"] for r in checks)

def _finish_status(work, n, m):
    work.mkdir(parents=True, exist_ok=True)
    (work / "status.txt").write_text(f"finished; weighted Schur N{n}/M{m}\n", encoding="utf-8")


def analyze(ref, field, evidence, work, pause):
    if _paused(pause): raise RuntimeError("PAUSE marker present")
    op = ref.FourierOperator(ref.validate_field(field), (0., 0.)); size = op.size*op.m
    seed = np.linspace(1., 2., size); seed /= np.linalg.norm(seed)
    lop = LinearOperator((size,size), matvec=lambda x: op.H(x.reshape(op.size,op.m)).ravel(), dtype=float)
    vals, vecs = eigsh(lop, k=4, which="SA", v0=seed, ncv=48, tol=ref.EIGEN_TOL, maxiter=1200)
    order = np.argsort(vals); vals, basis = vals[order], vecs[:, order[:2]]
    h0 = np.column_stack([op.H(basis[:,q].reshape(op.size,op.m)).ravel() for q in range(2)])
    a0 = basis.T @ h0
    d1, d2, d3, d4 = [diag_tensor(ref, k) for k in (1,2,3,4)]
    first = np.empty((2,size,2))
    for i,q in np.ndindex(2,2): first[i,:,q] = _hd(ref, op, d1[i], basis[:,q])
    def comp(x): return _project(basis, op.H(_project(basis,x).reshape(op.size,op.m)).ravel())
    clop = LinearOperator((size,size), matvec=comp, dtype=float)
    solved = np.empty((2,size,2)); residuals = []; solve_infos = []
    for i,j in np.ndindex(2,2):
        rhs = _project(basis, first[i,:,j]); sol, info = cg(clop, rhs, rtol=1e-12, atol=0., maxiter=800)
        solve_infos.append(int(info))
        if info: raise ArithmeticError(f"complement solve failed: {info}")
        solved[i,:,j] = sol; residuals.append(float(np.linalg.norm(comp(sol)-rhs)/max(np.linalg.norm(rhs),1e-300)))
    W = np.asarray([_project(basis, solved[i]) for i in range(2)])
    if _paused(pause): raise RuntimeError("PAUSE marker present")
    hw = np.asarray([np.column_stack([op.H(W[i,:,q].reshape(op.size,op.m)).ravel() for q in range(2)]) for i in range(2)])
    e0 = float(np.linalg.norm(_project(basis,h0),2))
    e1 = float(np.sqrt(sum(np.linalg.norm(_project(basis,first[i]-hw[i]),2)**2 for i in range(2))))
    linear = np.asarray([basis.T@first[i]-W[i].T@h0-h0.T@W[i] for i in range(2)])
    K = np.empty((2,2,2,2))
    for i,j in np.ndindex(2,2):
        direct = basis.T @ np.column_stack([_hd(ref,op,d2[i,j],basis[:,q]) for q in range(2)])
        K[i,j] = .5*direct-W[i].T@first[j]-first[j].T@W[i]+W[i].T@hw[j]
    A=.5*(K[0,0]+K[1,1]); B=.5*(K[0,0]-K[1,1]); C=.5*(K[0,1]+K[1,0]); angular=ref._circle(A,B,C)
    t3 = np.empty((2,2,2,2,2)); e2 = np.empty((2,2,size,2)); e3 = np.empty((2,2,2,size,2))
    for i,j,k in np.ndindex(2,2,2):
        h3 = np.column_stack([_hd(ref,op,d3[i,j,k],basis[:,q]) for q in range(2)])
        h2jk = np.column_stack([_hd(ref,op,d2[j,k],basis[:,q]) for q in range(2)])
        h1k = np.column_stack([_hd(ref,op,d1[k],W[j,:,q]) for q in range(2)])
        t3[i,j,k] = ordered_t3(basis, W[i], W[j], h3, h2jk, h1k)
        h2ijw = np.column_stack([_hd(ref,op,d2[i,j],W[k,:,q]) for q in range(2)])
        e3[i,j,k] = _project(basis, h3/6.0-h2ijw/2.0)
    for i,j in np.ndindex(2,2):
        h2 = np.column_stack([_hd(ref,op,d2[i,j],basis[:,q]) for q in range(2)])
        h1w = np.column_stack([_hd(ref,op,d1[i],W[j,:,q]) for q in range(2)])
        e2[i,j] = _project(basis, h2/2.0-h1w)
    t3n, e2n, e3n = tensor_norm(t3), tensor_norm(e2), tensor_norm(e3)
    h = ref.MU*op.upper**2; l1=float(h*np.max(np.linalg.norm(d1,axis=0))); l2=float(h*np.max(np.linalg.norm(d2,axis=(0,1))))
    l3=float(h*ref.third_directional_diagonal_bound()); l4=float(h*.2*82*3*(ref.Q*math.sqrt(1.5))**4)
    high=ref.high_bound(op); tau=ref.wider_tail_tau(high['slope_range'][1]); g=evidence['full_complement_lower']-e0
    w=float(np.sqrt(sum(np.linalg.norm(W[i],2)**2 for i in range(2))))
    weighted_terms=[]; solve_errors=[]; weighted_infos=[]
    for i,j in np.ndindex(2,2):
        rhs=e2[i,j]
        columns=[]
        for q in range(2):
            column, info = cg(clop,rhs[:,q],rtol=1e-12,atol=0.,maxiter=800)
            weighted_infos.append(int(info))
            if info: raise ArithmeticError(f"weighted E2 solve failed: {info}")
            columns.append(column)
        x=np.column_stack(columns)
        resid=np.column_stack([comp(x[:,q])-rhs[:,q] for q in range(2)])
        solve_errors.append(float(np.linalg.norm(resid,2)/max(np.linalg.norm(rhs,2),1e-300)))
        weighted_terms.append(math.sqrt(max(0.,np.linalg.norm(rhs.T@x,2)+np.linalg.norm(rhs,2)*np.linalg.norm(resid,2)/max(g,1e-300))))
    weighted_e2=float(np.sqrt(sum(x*x for x in weighted_terms)))
    projected=float(np.linalg.eigvalsh((a0+a0.T)/2)[0]); projected_max=float(np.linalg.eigvalsh((a0+a0.T)/2)[-1])
    linorm=float(np.sqrt(sum(np.linalg.norm(x,2)**2 for x in linear)))
    weyl_ordering=bool(projected_max < g)
    def make_row(a, b):
        return row_coefficients(a, b, projected=projected, linear_norm=linorm,
                                k=angular['enclosed_lower'], e0=e0, e1=e1, w=w,
                                tau=tau, l1=l1, l2=l2, l3=l3, l4=l4,
                                t3=t3n, e2=e2n, e3=e3n, weighted_e2=weighted_e2,
                                g=g, weyl_ordering=weyl_ordering)
    rows=[]
    for a,b in ANNULI + ((5e-4,WEAK_RADIUS),):
        rows.append(make_row(a,b))
    grid=[]
    for a,b in geometric_intervals(5e-4,WEAK_RADIUS,20):
        grid.append(make_row(a,b))
    direct=[]; angles=[0., angular['weak_doubled_angle']/2.]
    for radius in (ANNULI[0][0],ANNULI[0][1],WEAK_RADIUS):
        for angle in angles:
            if _paused(pause): raise RuntimeError("PAUSE marker present")
            shifted=ref.FourierOperator(field,(radius*math.cos(angle),radius*math.sin(angle))); ss=shifted.size*shifted.m
            slop=LinearOperator((ss,ss),matvec=lambda x,q=shifted:q.H(x.reshape(q.size,q.m)).ravel(),dtype=float)
            actual,vectors=eigsh(slop,k=4,which='SA',v0=basis[:,0],ncv=48,tol=ref.EIGEN_TOL,maxiter=1200)
            residual=[float(np.linalg.norm(slop@vectors[:,q]-actual[q]*vectors[:,q])) for q in range(4)]
            direct.append({'radius':radius,'angle':angle,'eigenvalues_first_four':actual.tolist(),'eigsh_residuals':residual,'max_eigsh_residual':max(residual)})
    pos=[r for r in rows + grid if r['positive'] is True]; connected=merge_intervals((r['a'],r['b']) for r in pos)
    _finish_status(work, op.n, op.m)
    return {'ordinary_eigenvalues_first_four':vals.tolist(),'ordinary_low_projected_block':a0.tolist(),'basis_defect':e0,'projected_low_block_min':projected,'projected_low_block_max':projected_max,'initial_weyl_rhs':g,'weyl_ordering_satisfied':weyl_ordering,'complement_solve_max_relative_residual':max(residuals),'primary_solve_info':solve_infos,'weighted_E2_solve_max_relative_residual':max(solve_errors),'weighted_E2_solve_info':weighted_infos,'finite_difference_off_axis_H3_relative_residual':_check_finite_difference(ref,op,basis,d2,d3),'multiplier_bounds':{'h':h,'l1':l1,'l2':l2,'l3':l3,'l4':l4},'tensor_bounds':{'T3_norm_uniform':t3n,'E2_norm_uniform':e2n,'E3_norm_uniform':e3n,'weighted_E2':weighted_e2},'annulus_rows':rows,'geometric_grid_rows':grid,'direct_endpoint_checks':direct,'evidence':evidence,'conditional_positive_radii':{'status':'positive conditional annulus' if pos else 'obstructed','connected_union':connected,'qualifying_ranges':[[r['a'],r['b']] for r in pos]}}


def main():
    p=argparse.ArgumentParser(); p.add_argument('--repo-tools',type=Path,required=True); p.add_argument('--field',type=Path,required=True); p.add_argument('--spectrum',type=Path,required=True); p.add_argument('--gap',type=Path,required=True); p.add_argument('--window',type=Path,required=True); p.add_argument('--work',type=Path,required=True); p.add_argument('--out',type=Path,required=True); p.add_argument('--pause',type=Path,required=True); a=p.parse_args()
    if _paused(a.pause): raise RuntimeError('PAUSE marker present')
    ref=load_ref_tools(a.repo_tools); field=ref.validate_field(np.load(a.field,allow_pickle=False)); ref.check_field_evidence(a.field,a.gap,a.window); evidence=ref.evidence_certificate(a.spectrum,a.gap,a.window)
    result={'format':'bressloff-translation-weighted-v1','model_family':'bressloff_orientation_hypercolumn','source_key':'bressloff-2001','implementation_status':'independent N21/M96 weighted Schur translation-annulus study','public_claim_level':'conditional finite sampled sign; no stability claim','rights_status':'generated summary metrics only','calibration_claim_allowed':False,'stability_claim_allowed':False,'n':N,'m':M,'weak_radius':WEAK_RADIUS,'input':{'shape':list(field.shape),'sha256':ref.sha256(a.field)},'evidence_paths':ref.PRIOR_REPORTS,'method':'same V=U-rW and unchanged A0; full ordered T3, projected E2/E3; analytic Hn at zero; ordered spectral tensor norms; CG weighted E2 with residual/g; Delta=tau+b*l1+b^2*l2/2+b^3*l3/6; same trial loss for old and weighted branches; 5e-12 margin; circle and endpoint eigsh checks','control':analyze(ref,field,evidence,a.work,a.pause),'false_claims':['No exact neutrality, continuum, global, calibration, or stability claim.','Positive intervals are conditional finite-grid certificates only; failed complements and failed intervals remain unqualified.','Endpoint eigsh checks are spot checks and do not establish all-angle coverage.'],'reproducible_cli':'$env:OPENBLAS_NUM_THREADS="1"; $env:OMP_NUM_THREADS="1"; $env:MKL_NUM_THREADS="1"; python tools/bressloff_translation_weighted.py --repo-tools tools --field Figure38-120/schur_refinement/corrected-n21-5n.npy --spectrum reports/bressloff-schur-refinement.json --gap reports/bressloff-schur-gap.json --window reports/bressloff-window-refinement.json --work Figure38-123/translation_weighted --out reports/bressloff-translation-weighted.json --pause Figure38-123/PAUSE'}
    a.out.parent.mkdir(parents=True,exist_ok=True); a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
if __name__=='__main__': main()
