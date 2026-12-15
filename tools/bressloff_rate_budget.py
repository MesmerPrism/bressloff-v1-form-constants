"""Spectral error budget for a fixed field and direction on two Fourier grids."""
import argparse
import json
from pathlib import Path

import numpy as np

from bressloff_angular_defect import digest
from bressloff_angular_rate import Q, MU, BIAS, SHIFT
from bressloff_mode_transfer import transfer_radius, ROOT
from bressloff_spatial_rates import interval, radius, BENCHMARK


def read(stem):
    return json.loads((ROOT/"reports"/f"bressloff-{stem}.json").read_bytes())


def differences(x, y, rx, ry):
    if min(rx,ry) < 0 or abs(y) <= ry or not np.isfinite([x,y,rx,ry]).all():
        raise ValueError("relative comparison requires a resolved denominator")
    lo, hi = interval(x,y,rx,ry)
    category = "above" if lo > BENCHMARK else "below" if hi <= BENCHMARK else "unresolved"
    return dict(relative=abs(x-y)/abs(y),relative_interval=[lo,hi],classification=category)


def propagate(prior, old, new, residual):
    if old.shape != new.shape or any(abs(np.linalg.norm(v)-1) > 1e-12
                                    or not np.isfinite(v).all() for v in (old,new)):
        raise ValueError("unit vectors on the same grid required")
    gap = float(np.linalg.norm(new - np.copysign(1.,np.vdot(old,new).real)*old))
    eps = prior["slope_operator_difference_3n_10n"] + prior["alias_10n"]
    da = prior["aperture_vector_bound"] + gap*prior["aperture_operator_bound"]*prior["slope_ceiling"]
    ds = prior["slope_vector_difference_3n_10n"] + prior["alias_10n"] + gap*eps
    action = MU*(da+prior["connectivity_norm_bound"]*ds)
    lower_norm = np.sqrt(prior["metric_norm_sq"]) - np.sqrt(prior["slope_ceiling"])*gap
    if lower_norm <= 0:
        raise ValueError("warm and refined vectors too far apart")
    args = (prior["slope_floor"], eps, action, lower_norm**2)
    return dict(sign_aligned_change=gap, slope_norm_sq_lower=float(lower_norm**2-eps),
                integration_allowance=transfer_radius(0.,*args),
                total_radius=transfer_radius(residual,*args))


def schur_bound(energy, high, gamma, remainder):
    """High-completion cost for approximate high residual bins plus l2 remainder."""
    if np.any(gamma<=0) or gamma.shape != high.shape or remainder < 0:
        raise ValueError("expected matched positive high margins")
    weighted = (np.linalg.norm(high/np.sqrt(gamma))+remainder/np.sqrt(gamma.min()))**2
    scalar = (np.linalg.norm(high)+remainder)**2/gamma.min()
    return dict(lower=float(energy-weighted),upper=float(energy),
                penalty=float(weighted),scalar_penalty=float(scalar))


def compressed_margin(vector, rate, slope_floor, norm_sq, residual):
    """Bound the Schur form on the low projection of z=S v, divided by <v,S v>."""
    n = len(vector)
    k = np.arange(-(n//2), n//2+1)
    high = (abs(k[:,None])>99) | (abs(k[None,:])>99)
    i,j = k[:,None]+SHIFT[0], k[None,:]+SHIFT[1]
    r = Q*np.sqrt(i*i+j*j-i*j)[high]
    if r.min() <= 8 or rate >= 0:
        raise ValueError("tail geometry or candidate sign changed")
    tau = .2*np.sqrt(2/np.pi)/np.sqrt(r*r-64) + .3*np.exp(-32)
    gamma = 1-BIAS**2 - MU*(1.00000001 + tau)
    major = abs(rate)*np.linalg.norm(vector[high],axis=1)/np.sqrt(norm_sq)
    out = schur_bound(-rate,major,gamma,residual/np.sqrt(slope_floor))
    out["lower"] -= residual
    out["upper"] += residual
    out["min_high_margin"] = float(gamma.min())
    out["max_high_margin"] = float(gamma.max())
    out["cutoff"] = 99
    return out


def evaluate(folder, polished_dir, n):
    prior, = [r for r in read("mode-transfer")["rows"] if r["n"]==n]
    first = folder / f"krylov-{n}.npy"
    updated = polished_dir / f"tight-{n}.npy"
    saved = json.loads((polished_dir / f"polish-{n}.json").read_bytes())
    pair = saved["eigenpair"]
    if (saved["status"] != "converged" or saved["identity_shift"] != 2 or saved["n"] != n
            or saved["input"]["sha256"] != prior["field_sha256"]
            or digest(first) != prior["vector_sha256"] or digest(first) != saved["warm_start"]["sha256"]
            or digest(updated) != pair["vector_sha256"]):
        raise ValueError("unmatched or unresolved inputs")
    metric = pair["independent_check"]["metric_residual"]
    rate = pair["shifted_rate"]
    if (abs(pair["eigenvalue_two_I_plus_J"][0]-2-rate)>1e-14 or not 0 <= metric < abs(rate)
            or abs(pair["eigen_residual"]-pair["independent_check"]["physical_residual"])>1e-12):
        raise ValueError("failed shift or physical checks")
    old, new = (np.load(p,allow_pickle=False) for p in (first,updated))
    budget = propagate(prior,old,new,metric)
    schur = compressed_margin(new,rate,prior["slope_floor"],budget["slope_norm_sq_lower"],budget["total_radius"])
    comparison, = (r["rate"] for r in read("wider")["rows"] if r["rate"]["n"]==n)
    if comparison["shift"]!=list(SHIFT) or comparison["mu"]!=MU or comparison["q"]!=Q:
        raise ValueError("48-channel reference mismatch")
    ref = radius(comparison["eigen_residual"],**comparison["slopes"])
    return dict(n=n,field_sha256=prior["field_sha256"],vector_sha256=pair["vector_sha256"],
                rate=rate,metric_residual=metric,transfer=budget,schur=schur,
                from_48_sampled=differences(comparison["rate"],rate,ref,metric))


def run(folder, polished):
    a,b = [evaluate(folder,polished,n) for n in (243,279)]
    x,y = a["rate"],b["rate"]
    return dict(format="bressloff-rate-budget-v1",model_family="bressloff_orientation_hypercolumn",
                source_key="bressloff-2001",implementation_status="frequency-weighted Schur test and conditional rate intervals",
                public_claim_level="finite-band conditional diagnostic",rights_status="generated summary metrics only",
                calibration_claim_allowed=False, stability_claim_allowed=False, q=Q, mu=MU, bias=BIAS,
                shift=list(SHIFT),benchmark=BENCHMARK,rows=[a,b],
                sampled=differences(x,y,a["metric_residual"],b["metric_residual"]),
                continuous_integrals=differences(x,y,a["transfer"]["total_radius"],b["transfer"]["total_radius"]),
                scope="One low projection per spatial grid, 96 orientations, frozen fields and one oblique shift.",
                limits=["Each residual controls distance to some eigenvalue, without ordering or uniqueness.",
                        "No root correction, full low-space margin, angular limit or spatial continuum proof.",
                        "Floating point evaluations without directed rounding."])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--fields",type=Path,required=True)
    cli.add_argument("--polished",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    args = cli.parse_args()
    result = run(args.fields,args.polished)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
