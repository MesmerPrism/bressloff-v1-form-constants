"""Corrected signed near-roll fields and advance-supplied coefficient checks."""
import argparse, importlib, json, os, sys
from pathlib import Path
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"
import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres

CONTROLS = (0.001, 0.0005, 0.00025, 0.000125)
X_COEFF = -90.57849694
E_COEFF = 6.442379342

def load(root):
    root = str(Path(root).resolve())
    if root not in sys.path: sys.path.insert(0, root)
    return (importlib.import_module("bressloff_hexagon"),
            importlib.import_module("bressloff_continuation"),
            importlib.import_module("bressloff_connection"),
            importlib.import_module("bressloff_oversample"))

def check_pause(paths):
    for p in paths:
        if Path(p).exists(): raise RuntimeError("pause sentinel present: " + str(p))

def amps(h, u):
    return h.waves.real @ np.asarray(u).ravel() / u.size

def half_shift(u):
    # Coordinate two has odd Fourier modes sign-flipped by this translation.
    k = np.rint(np.fft.fftfreq(u.shape[1]) * u.shape[1]).astype(int)
    z = np.fft.fft(u, axis=1)
    z[:, k % 2 != 0] *= -1
    return np.fft.ifft(z, axis=1).real

def residuals(h, u, e, pad):
    a = pad.Padded(h, 3*h.n, e)
    r3 = float(np.max(np.abs(a.rhs(u))))
    independent = []
    for mult in (5, 7):
        independent.append(float(np.max(np.abs(pad.Padded(h, mult*h.n, e).rhs(u)))) )
    return r3, independent

def strict_constrained(h, p, target, pad, pause):
    """Two extra fixed-Y Newton corrections, with tighter inner GMRES."""
    check_pause(pause)
    u, e = pad.b.even(p.u), float(p.e)
    row = np.array([0., .5, .5]) @ h.waves.real
    weight = .01 / np.linalg.norm(row)
    row *= weight
    last_step = 0.
    for _ in range(2):
        check_pause(pause)
        a = pad.Padded(h, 3*h.n, e)
        f, slope = pad.b.response(a.lift(u), h.bias)
        col = h.c["critical_mu"] * a.native(f).ravel()
        rhs = np.r_[(1.+e)*col-u.ravel(), weight*u.size*target-row@u.ravel()]
        scale = .01 / np.linalg.norm(col)
        def action(v):
            du = pad.b.even(v[:-1].reshape(u.shape))
            z = v[:-1] - a.mu*a.native(slope*a.lift(du)).ravel() - col*(scale*v[-1])
            return np.r_[z, row@du.ravel()]
        op = LinearOperator((u.size+1,)*2, matvec=action, dtype=float)
        delta, code = gmres(op, rhs, rtol=1.e-12, atol=1.e-16,
                            restart=160, maxiter=12)
        if code:
            raise ArithmeticError(f"strict constrained GMRES failed: {code}")
        if not np.all(np.isfinite(delta)):
            raise ArithmeticError("strict constrained correction is non-finite")
        last_step = max(last_step, float(np.max(np.abs(delta))))
        u = pad.b.even(u + delta[:-1].reshape(u.shape))
        e += scale*delta[-1]
        if not np.all(np.isfinite(u)) or not np.isfinite(e):
            raise ArithmeticError("strict constrained state is non-finite")
    a = amps(h, u)
    actual_y = float((a[1]+a[2])/2.)
    if abs(actual_y-target) > 2.e-13:
        raise ArithmeticError(f"strict fixed-Y gauge failed: {actual_y} vs {target}")
    return type(p)(u, float(a[0]), actual_y, e), last_step

def row(h, cont, co, pad, pause, supplied):
    check_pause(pause)
    path, root = cont.from_roll(h)
    e0, x0 = float(root["excess"]), float(root["x"])
    seed = path[-1]
    rows = []
    strict_rows = []
    for magnitude in CONTROLS:
        for sign in (1, -1):
            check_pause(pause)
            target = sign*magnitude
            guess = seed if sign > 0 else type(seed)(half_shift(seed.u), seed.x, -seed.y, seed.e)
            # The approved constrained solve evaluates the equations on 3N.
            solved = co.constrained(h, guess, np.array([0., 1.]), target)
            a = amps(h, solved.u)
            x, y, z = map(float, a[:3])
            r3, ri = residuals(h, solved.u, solved.e, pad)
            shifted = half_shift(solved.u)
            shifted_r3, shifted_ri = residuals(h, shifted, solved.e, pad)
            xp = x0 + X_COEFF*target*target
            ep = e0 + E_COEFF*target*target
            rows.append({"Y_target": target, "X": x, "Y_actual": (y+z)/2,
                         "A2": y, "A3": z, "excess": float(solved.e),
                         "predicted_X": xp, "predicted_excess": ep,
                         "X_prediction_error": x-xp,
                         "excess_prediction_error": float(solved.e)-ep,
                         "Y_error": (y+z)/2-target, "A2_minus_A3": y-z,
                         "residual_3N": r3, "residual_5N": ri[0],
                         "residual_7N": ri[1], "half_shift_residual_3N": shifted_r3,
                         "half_shift_residual_5N": shifted_ri[0],
                         "half_shift_residual_7N": shifted_ri[1],
                         "half_shift_Y": float((amps(h, shifted)[1]+amps(h, shifted)[2])/2),
                         "paired_product": float(y*z),
                         "triad_product": float(x*y*z),
                         "overlap_anchor": float(np.dot(solved.u.ravel(), seed.u.ravel()) /
                                                   (np.linalg.norm(solved.u)*np.linalg.norm(seed.u))),
                         "sign": sign})
            strict, strict_step = strict_constrained(h, solved, target, pad, pause)
            sa = amps(h, strict.u)
            sx, sy, sz = map(float, sa[:3])
            sr3, sri = residuals(h, strict.u, strict.e, pad)
            sshift = half_shift(strict.u)
            ssr3, ssri = residuals(h, sshift, strict.e, pad)
            strict_rows.append({"Y_target": target, "X": sx, "Y_actual": (sy+sz)/2,
                "A2": sy, "A3": sz, "excess": float(strict.e),
                "predicted_X": xp, "predicted_excess": ep,
                "X_prediction_error": sx-xp, "excess_prediction_error": float(strict.e)-ep,
                "Y_error": (sy+sz)/2-target, "A2_minus_A3": sy-sz,
                "residual_3N": sr3, "residual_5N": sri[0], "residual_7N": sri[1],
                "half_shift_residual_3N": ssr3, "half_shift_residual_5N": ssri[0],
                "half_shift_residual_7N": ssri[1],
                "half_shift_Y": float((amps(h, sshift)[1]+amps(h, sshift)[2])/2),
                "paired_product": float(sy*sz),
                "triad_product": float(sx*sy*sz),
                "overlap_anchor": float(np.dot(strict.u.ravel(), seed.u.ravel()) /
                                          (np.linalg.norm(strict.u)*np.linalg.norm(seed.u))),
                "sign": sign, "strict_linearized_step_max": strict_step,
                "delta_X_vs_original": sx-x, "delta_excess_vs_original": float(strict.e)-float(solved.e),
                "delta_Y_vs_original": (sy+sz)/2-(y+z)/2})
    return e0, x0, rows, strict_rows

def convergence(rows, e0, x0):
    by = {abs(r["Y_target"]): r for r in rows if r["sign"] == 1}
    scales=[]
    for y in sorted(by, reverse=True):
        r=by[y]
        scales.append({"abs_Y": y, "X_quadratic_coefficient": (r["X"]-x0)/(y*y),
                       "excess_quadratic_coefficient": (r["excess"]-e0)/(y*y),
                       "X_error_over_Y4": r["X_prediction_error"]/(y**4),
                       "excess_error_over_Y4": r["excess_prediction_error"]/(y**4),
                       "residual_noise_scale": max(r["residual_5N"], r["residual_7N"])})
    error_ratios=[]
    for a,b in zip(scales, scales[1:]):
        dx=abs(a["X_quadratic_coefficient"]-b["X_quadratic_coefficient"])
        de=abs(a["excess_quadratic_coefficient"]-b["excess_quadratic_coefficient"])
        error_ratios.append({"from_abs_Y":a["abs_Y"], "to_abs_Y":b["abs_Y"],
            "X_prediction_error_ratio": abs(a["X_error_over_Y4"]*a["abs_Y"]**4) /
                max(abs(b["X_error_over_Y4"]*b["abs_Y"]**4), 1.e-300),
            "excess_prediction_error_ratio": abs(a["excess_error_over_Y4"]*a["abs_Y"]**4) /
                max(abs(b["excess_error_over_Y4"]*b["abs_Y"]**4), 1.e-300)})
    # Weighted constant estimates deliberately suppress the smallest, noisy samples.
    ys=np.array([s["abs_Y"] for s in scales]); w=ys**4
    xfit=float(np.sum(w*np.array([s["X_quadratic_coefficient"] for s in scales]))/sum(w))
    efit=float(np.sum(w*np.array([s["excess_quadratic_coefficient"] for s in scales]))/sum(w))
    return {"ratio_scope":"positive signed controls only; ratios are direct prediction-error ratios, not inferred observation orders",
            "successive_halving":scales,"observed_error_ratios":error_ratios,
            "noise_downweighted_limits":{"X":xfit,"excess":efit,"weights":"abs_Y^4",
            "interpretation":"The two smallest controls have the least weight because residual-level numerical noise is comparable to their fourth-order differences; convergence is not assumed."}}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--source-root", type=Path, required=True); ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pause", action="append", default=[]); args=ap.parse_args()
    check_pause(args.pause); hexagon,cont,co,pad=load(args.source_root)
    rows=[]
    for n in (19,25):
        check_pause(args.pause); h=hexagon.Hexagon("even",n,48,kernel="finite",bias=.01)
        e0,x0,rr,srr=row(h,cont,co,pad,args.pause,{"X":X_COEFF,"excess":E_COEFF})
        rows.append({"grid":f"N{n} M48","n":n,"m":48,"e0":e0,"X0":x0,
                     "rounded_analytic_coefficients":{"X_Y2":X_COEFF,"excess_Y2":E_COEFF,
                     "status":"rounded analytic predictions supplied in advance; not fits",
                     "companion_report":"BRESSLOFF_ROLL_CURVATURE.md"},
                     "controls":rr,"strict_controls":srr,
                     "independent_residual_maxima":{"original_5N":max(x["residual_5N"] for x in rr),
                       "original_7N":max(x["residual_7N"] for x in rr),
                       "strict_5N":max(x["residual_5N"] for x in srr),
                       "strict_7N":max(x["residual_7N"] for x in srr)},
                     "convergence":convergence(rr,e0,x0),
                     "strict_convergence":convergence(srr,e0,x0)})
    report={"format":"bressloff-roll-prediction-v1","model_family":"bressloff_orientation_hypercolumn",
      "source_key":"bressloff-2001","implementation_status":"bounded corrected signed near-roll stationary-field diagnostic",
      "public_claim_level":"finite-grid local prediction check","rights_status":"generated summary metrics only",
      "stability_claim_allowed":False,"calibration_claim_allowed":False,"n": [19,25],"m":48,"bias":.01,
      "equations":"X=X0-90.57849694*Y^2+O(Y^4); excess=e0+6.442379342*Y^2+O(Y^4)",
      "method":"original co.constrained 3N table plus two extra fixed-Y 3N Newton corrections at rtol 1e-12; independent 5N/7N residuals; half-period sign check",
      "rows":rows,"limits":["Rounded parent coefficients are advance-supplied analytic predictions, never fitted.",
      "Strict coordinate differences are reported separately from field residuals; a small residual does not imply a small coordinate error.",
      "Small-control order estimates lose accuracy when residual noise competes with fourth-order changes; strict refinement must not be interpreted as convergence by itself.",
      "Finite N19/N25 M48 samples do not establish continuum convergence, stability, or calibration."],
      "reproducible_cli":"python tools/bressloff_roll_prediction.py --source-root tools --out reports/bressloff-roll-prediction.json --pause Figure38-123/PAUSE --pause Figure38-124/PAUSE --pause Figure38-125/PAUSE"}
    args.out.parent.mkdir(parents=True,exist_ok=True); args.out.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
if __name__=="__main__": main()
