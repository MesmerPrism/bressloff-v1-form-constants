"""Response and aperture integration errors for one fixed Bloch vector per grid."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.fft import fft2, rfft2, irfft2
from scipy.signal import fftconvolve

from bressloff_angular_defect import digest, physical_local
from bressloff_angular_rate import Q, MU, BIAS, SHIFT, ORDERS

ROOT = Path(__file__).resolve().parents[1]
S_MAX = 1/(1-BIAS**2)


def slope_coefficients(plane, factor):
    """Signed response-slope coefficients at every retained index difference."""
    n = len(plane)
    if n%2 == 0 or factor < 2 or plane.shape != (n, n) or not np.isrealobj(plane):
        raise ValueError("expected an odd real square and at least 2N samples")
    p = factor*n
    freq = np.rint(np.fft.fftfreq(n)*n).astype(int)
    padded = np.zeros((p, p//2+1), complex)
    padded[freq, :n//2+1] = rfft2(plane, norm="forward")
    x = irfft2(padded, s=(p, p), norm="forward", overwrite_x=True)
    del padded
    np.tanh(x, out=x)
    slope = (1-x*x)/(1-BIAS*x)**2
    del x
    right = rfft2(slope, norm="forward")[np.arange(1-n,n), :n]
    return np.concatenate((right[::-1,:0:-1].conj(), right), axis=1)


def multiply(coeff, vector):
    n = len(vector)
    if coeff.shape != (2*n-1,2*n-1):
        raise ValueError("missing difference modes")
    return fftconvolve(coeff, vector, mode="valid")


def alias_tail(n, p, width, bound):
    """Union bound for aliased Fourier mass outside the difference square."""
    if p <= 2*(n-1) or width <= 0 or bound <= 0:
        raise ValueError("invalid strip or alias geometry")
    return float(4*bound*np.exp(-width*(p-n+1))/(-np.expm1(-width)*np.tanh(width/2)))


def strip(plane):
    n = len(plane)
    indices = np.abs(np.rint(np.fft.fftfreq(n)*n)).astype(int)
    shells = indices[:,None] + indices[None,:]
    masses = np.bincount(shells.ravel(), weights=np.abs(fft2(plane,norm="forward")).ravel())
    widths = np.arange(1,151)*.0002
    bounds = np.sinh(widths[:,None]*np.arange(n)) @ masses
    valid = np.flatnonzero(bounds < 1.4)
    if len(valid) == 0:
        raise ValueError("no admissible analytic strip")
    i = valid[-1]
    return float(masses.sum()), float(widths[i]), float(bounds[i])


def aperture_bound(radius, order):
    """A Bernstein ellipse bound at each actual shifted radius, plus window tail."""
    radius = np.asarray(radius, dtype=float)
    if np.any(radius < 0) or order <= 0:
        raise ValueError("invalid aperture radius or order")
    h = np.minimum(.35, 2*order/(np.pi**2*np.maximum(1.,radius)**2))
    t = radius*np.sinh(np.pi*np.sinh(h)/3)
    log_error = np.log(1.6) + 4.5*t*t - np.log(-np.expm1(-h)) - 2*order*h
    return np.exp(np.minimum(log_error, np.log(.2))) + .2*np.exp(-50)


def transfer_radius(metric_residual, floor, slope_error, action_error, norm_sq):
    """Convert D-grid relative residual to the continuous integration metric."""
    if not (0 <= slope_error < floor and slope_error < norm_sq and
            metric_residual >= 0 and action_error >= 0):
        raise ValueError("invalid metric transfer")
    change = np.sqrt((floor+slope_error)/(floor-slope_error))
    return float(change*metric_residual + np.sqrt(S_MAX/(norm_sq-slope_error))*action_error)


def assess(field, vector, metric_residual, *, order=None):
    n, _, m = field.shape
    order = ORDERS.get(n) if order is None else order
    if (vector.shape != (n,n,m) or field.shape != vector.shape or m not in (96,120)
            or not isinstance(order,(int,np.integer)) or order < 1 or not np.isrealobj(field)):
        raise ValueError("expected matched M96 or M120 inputs and a positive aperture order")
    if not np.isfinite(field).all() or not np.isclose(np.linalg.norm(vector), 1., atol=1e-12,rtol=0.):
        raise ValueError("invalid field or vector")
    k = np.arange(-(n//2), n//2+1)
    i, j = k[:,None]+SHIFT[0], k[None,:]+SHIFT[1]
    radius = Q*np.sqrt(i*i-i*j+j*j)
    aperture = aperture_bound(radius, order)
    norm_sq, ap_sq, defect_sq = 0., 0., 0.
    l1_max = alias = imaginary = operator = 0.
    min_width = 1.
    for angle in range(m):
        u, v = field[...,angle], vector[...,angle]
        l1, width, im = strip(u)
        l1_max = max(l1_max,l1)
        min_width = min(min_width,width)
        imaginary = max(imaginary,im)
        alias = max(alias,alias_tail(n,10*n,width,S_MAX/np.cos(im)**2))
        baseline = slope_coefficients(u,3)
        difference = slope_coefficients(u,10) - baseline
        operator = max(operator,float(np.sum(abs(difference))))
        weighted = multiply(baseline,v)
        norm_sq += float(np.vdot(v,weighted).real)
        ap_sq += float(np.linalg.norm(aperture*weighted)**2)
        defect_sq += float(np.linalg.norm(multiply(difference,v))**2)
    floor = float(S_MAX/np.cosh(l1_max + np.arctanh(abs(BIAS)))**2)
    delta = operator+alias
    k_norm = float(np.linalg.norm(physical_local(m),2)+.2)
    action = MU*(np.sqrt(ap_sq) + k_norm*(np.sqrt(defect_sq)+alias))
    extra = transfer_radius(0.,floor,delta,action,norm_sq)
    return dict(n=n, m=m, aperture_nodes=int(order), min_strip_width=min_width,
                max_imaginary_bound=imaginary, max_field_l1=l1_max, slope_floor=floor,
                slope_ceiling=S_MAX, metric_norm_sq=norm_sq, alias_10n=alias,
                slope_operator_difference_3n_10n=operator,
                slope_vector_difference_3n_10n=float(np.sqrt(defect_sq)),
                aperture_operator_bound=float(aperture.max()),
                aperture_vector_bound=float(np.sqrt(ap_sq)), connectivity_norm_bound=k_norm,
                integration_radius_only=extra, original_metric_residual=metric_residual,
                transferred_radius=transfer_radius(metric_residual,floor,delta,action,norm_sq))


def run(folder):
    rows = []
    for n, suffix in [(243,""),(279,"-fine")]:
        prior = json.loads((ROOT/"reports"/f"bressloff-angular-krylov{suffix}.json").read_bytes())
        pair = prior["eigenpair"]
        field_path, vector_path = folder/f"m96-{n}.npy",folder/f"krylov-{n}.npy"
        if (digest(field_path) != prior["input"]["sha256"] or digest(vector_path) != pair["vector_sha256"]
                or prior["shift"] != list(SHIFT) or prior["aperture_nodes"] != ORDERS[n]
                or prior["q"] != Q or prior["mu"] != MU or prior["bias"] != BIAS):
            raise ValueError("input mismatch")
        result = assess(np.load(field_path,allow_pickle=False),np.load(vector_path,allow_pickle=False),
                        pair["independent_check"]["metric_residual"])
        result.update(vector_sha256=pair["vector_sha256"], field_sha256=prior["input"]["sha256"],
                      rate=pair["shifted_rate"])
        rows.append(result)
        print(n,result["integration_radius_only"],result["transferred_radius"],flush=True)
    return dict(format="bressloff-mode-transfer-v1", model_family="bressloff_orientation_hypercolumn",
                source_key="bressloff-2001", implementation_status="fixed-band integration error estimates",
                public_claim_level="conditional numerical diagnostic", rights_status="generated summary metrics only",
                calibration_claim_allowed=False, stability_claim_allowed=False,
                q=Q, mu=MU, bias=BIAS, shift=list(SHIFT), rows=rows,
                scope="Original 1.15 vectors on frozen M96 fields with exact spatial response and aperture integrals in the same finite band.",
                limits=["Assumes floating point values in the inequalities, without directed rounding.",
                        "No equilibrium transfer, change of retained modes, angular limit or spectral dominance claim."])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--fields",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    args = cli.parse_args()
    report = run(args.fields)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
