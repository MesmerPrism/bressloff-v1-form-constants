"""Check the WIDER field and weak-wave criteria on saved orientation fields."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
from scipy.fft import fft2
from scipy.signal import resample

from bressloff_angular_defect import digest, load_fields
from bressloff_emergence import symbol
from bressloff_endpoint import LIMITS, coefficient


ROOT = Path(__file__).resolve().parents[1]


def axis(m, q):
    """Same real critical angular eigenfunction and sign convention as star()."""
    _, basis = np.linalg.eigh(symbol("even", m, q, 0., "finite"))
    v = basis[:, -1]
    return v * np.sqrt(m) * np.sign(v @ np.cos(2*np.pi*np.arange(m)/m))


def measure(u, v):
    weak = coefficient(u)
    z = weak @ v / len(v)
    return dict(projection=float(z.real), imaginary=float(z.imag),
                wave_rms=float(np.linalg.norm(weak)/np.sqrt(len(v))))


def spatial_energy(a, b):
    """Parseval split of the discrepancy, with no interpolation in physical space."""
    n, k, m = a.shape[0], b.shape[0], a.shape[-1]
    if n > k or n % 2 == 0 or k % 2 == 0 or a.shape != (n,n,m) or b.shape != (k,k,m):
        raise ValueError("Expected matched odd spatial grids, coarse first")
    f = np.rint(np.fft.fftfreq(k)*k).astype(int)
    keep = (abs(f[:,None]) <= n//2) & (abs(f[None,:]) <= n//2)
    rows, cols = np.nonzero(keep)
    low = high = 0.
    for start in range(0,m,4):
        ca = fft2(a[...,start:start+4], axes=(0,1), norm="forward")
        cb = fft2(b[...,start:start+4], axes=(0,1), norm="forward")
        low += float(np.sum(abs(cb[rows,cols]-ca[f[rows],f[cols]])**2))
        high += float(np.sum(abs(cb[~keep])**2))
    energy = float(np.sum(b*b))
    if not energy > 0:
        raise ValueError("Invalid reference norm")
    return dict(shared_rms=float(np.sqrt(low/m)), outside_rms=float(np.sqrt(high/m)),
                relative=float(np.sqrt((low+high)*k*k/energy)),
                outside_share_of_squared_error=high/(high+low) if high+low else 0.)


def compare(a, b, q):
    energy = spatial_energy(a,b)
    v = axis(b.shape[-1],q)
    src, dst = measure(a,v), measure(b,v)
    if not abs(dst["projection"]) > 1e-14:
        raise ValueError("Reference projection too small")
    changes = dict(field=energy["relative"],
                   wave=float(np.linalg.norm(coefficient(a)-coefficient(b))/np.linalg.norm(coefficient(b))),
                   projection=abs(src["projection"]/dst["projection"]-1))
    return dict(**changes, within=all(changes[key] <= lim for key,lim in LIMITS.items()),
                source=src, target=dst, spatial=energy)


def report(archive, folder):
    pair = json.loads((ROOT/"reports/bressloff-angular-pair.json").read_bytes())
    q = pair["shared_q"]
    with tempfile.TemporaryDirectory() as work:
        earlier = load_fields(archive,Path(work))
        grids, angular, hashes = {}, {}, {}
        for n in (243,279):
            path = folder / f"m96-{n}.npy"
            u = np.load(path,allow_pickle=False,mmap_mode="r")
            if u.shape != (n,n,96) or not np.isfinite(u).all() or u.dtype != np.float64:
                raise ValueError("Unexpected field")
            a, meta = earlier[n]
            old_x = measure(a,axis(48,q))["projection"]
            if abs(old_x-meta["field"]["x"]) > 1e-12:
                raise ValueError("WIDER reference normalization mismatch")
            lifted = resample(a,96,axis=2)
            mismatch = float(np.sqrt(np.mean((u-lifted)**2)))
            expected = (pair["n243_alternative"]["mismatch_relative_to_interpolated"]
                        if n == 243 else pair["n279_final_evidence"]["correction_norm"])
            if abs(mismatch-expected["rms"]) > 1e-12:
                raise ValueError("Correction differs from the earlier replay")
            angular[str(n)] = compare(lifted,u,q)
            hashes[str(n)] = digest(path)
            grids[n] = u
            del lifted
        change = compare(grids[243],grids[279],q)
        lo, hi = pair["criterion_0_1_percent"]["bound_percent"]
        if not lo <= 100*change["field"] <= hi:
            raise ValueError("Measured relative RMS is inconsistent with the triangle bounds")
    return dict(format="bressloff-angular-waves-v1", model_family="bressloff_orientation_hypercolumn",
                source_key="bressloff-2001", source_url="https://doi.org/10.1098/rstb.2000.0769",
                implementation_status="Parseval and weak-wave checks using saved finite fields",
                public_claim_level="finite field comparison only", rights_status="generated summary metrics only",
                calibration_claim_allowed=False, stability_claim_allowed=False, q=q, mu=pair["shared_mu"],
                excess=.10, bias=.01, kernel="finite", orientations=96, source_sha256=hashes,
                relative_limits=LIMITS, spatial_243_to_279=change, angular_lift_to_corrected=angular,
                prior_field_bounds_percent=[lo,hi], denominator="finer corrected field or its corresponding observable",
                limits="No inference of an infinite-grid error or of a growth rate.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive",required=True,type=Path)
    cli.add_argument("--fields",required=True,type=Path)
    cli.add_argument("--out",required=True,type=Path)
    args = cli.parse_args()
    result = report(args.archive,args.fields)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_bytes((json.dumps(result,indent=2,allow_nan=False)+"\n").encode())
