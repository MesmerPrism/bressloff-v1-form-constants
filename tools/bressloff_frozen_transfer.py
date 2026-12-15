"""Separate changes in the response space, stationary field and test vector."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.fft import fft2, ifft2
from bressloff_angular_rate import (BIAS, MU, Q, SHIFT, ORDERS, digest,
                                    make_diagonal, physical_local, response, spatial_lift)

ROOT = Path(__file__).resolve().parents[1]
N0, N1, M = 243, 279, 96


def embed(v, n):
    """From centered Fourier coefficients to native FFT ordering, preserving signs."""
    k = v.shape[0]
    if k % 2 == 0 or n % 2 == 0 or n < k or v.shape[:2] != (k, k):
        raise ValueError("odd square Fourier bands required")
    f = np.arange(-(k//2), k//2+1) % n
    result = np.zeros((n, n) + v.shape[2:], dtype=v.dtype)
    result[np.ix_(f, f)] = v
    return result


def measure(u, v, diag, local):
    """Compute full and restricted quotients on the same response grid."""
    n, _, m = diag.shape
    p = 3*n
    if (u.shape[1:] != (u.shape[0], m) or v.shape[2] != m or
            not np.isfinite(u).all() or not np.isfinite(v).all()):
        raise ValueError("invalid input")
    k = np.rint(np.fft.fftfreq(n)*n).astype(int)
    low = np.maximum(abs(k[:, None]), abs(k[None, :])) <= v.shape[0]//2
    z = np.empty((n,n,m), complex)
    for j in range(m):
        slope = response(spatial_lift(u[..., j], p), BIAS)[1]
        physical = ifft2(embed(v[..., j], p), norm="forward")
        z[..., j] = fft2(slope*physical, norm="forward")[np.ix_(k%p,k%p)]
    den = np.vdot(embed(v, n), z)
    if not np.isfinite(den) or den.real <= 0 or abs(den.imag) > 1e-12*den.real:
        raise ArithmeticError("invalid response metric")
    angular = np.sum((z.conj()*(z@local)).real, axis=2)
    lateral = np.sum(abs(z)**2 * diag, axis=2)

    def parts(mask):
        a,b = (float(MU*np.sum(term[mask])/den.real) for term in (angular, lateral))
        return dict(local=a, lateral=b, quotient=(a-1)+b, denominator=float(den.real))
    return parts(low), parts(slice(None))


def run(fields, vector_path):
    reference = json.loads((ROOT/"reports/bressloff-angular-polish.json").read_bytes())["runs"]
    inputs, fields_by_n, vectors = {}, {}, {}
    for n in (N0, N1):
        field = fields/f"m96-{n}.npy"
        vector = vector_path if n == N0 else vector_path.with_name("tight-279.npy")
        for path, target, key in [(field,fields_by_n,"field_sha256"), (vector,vectors,"vector_sha256")]:
            inputs[path.name] = digest(path)
            if inputs[path.name] != reference[str(n)][key]:
                raise ValueError(f"{path.name} does not match the polished solve")
            target[n] = np.load(path,allow_pickle=False)
            if target[n].shape != (n,n,M) or target[n].dtype != np.float64:
                raise ValueError("unexpected data layout")
    diag = make_diagonal(N1, M, Q, SHIFT, ORDERS[N1])
    local = physical_local(M)
    a,b = measure(fields_by_n[N0], vectors[N0], diag, local)
    _,c = measure(fields_by_n[N1], vectors[N0], diag, local)
    _,d = measure(fields_by_n[N1], vectors[N1], diag, local)
    for n, result in ((N0,a),(N1,d)):
        if abs(result["quotient"]-reference[str(n)]["rate"]) > 1.e-10:
            raise ArithmeticError("failed same-band reference check")
    return dict(format="bressloff-frozen-transfer-v1", model_family="bressloff_orientation_hypercolumn",
                source_key="bressloff-2001", rights_status="generated summary metrics only",
                implementation_status="comparison on a shared response grid",
                public_claim_level="finite-band conditional diagnostic",
                calibration_claim_allowed=False, stability_claim_allowed=False, eigenpair_claim_allowed=False,
                q=Q, mu=MU, bias=BIAS, shift=list(SHIFT), orientations=M, inputs=inputs,
                response_grid=3*N1, aperture_nodes=ORDERS[N1],
                rows=dict(a_original_n243_restricted=a, b_lifted_n243_all_n279=b,
                          c_corrected_n279_all_n279=c, d_corrected_n279_own_vector=d),
                differences_b_minus_a={key:b[key]-a[key] for key in ("local","lateral","quotient")},
                limits=["Only one trial direction at each step.", "The lifted N243 field is held fixed.",
                        "No continuum limit or stability claim."],
                reproducible_cli="python tools/bressloff_frozen_transfer.py --fields Figure38-115 --vector Figure38-116/angular_polish/tight-243.npy --out replay/frozen-transfer.json")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--fields", type=Path, required=True)
    cli.add_argument("--vector", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    result = run(args.fields, args.vector)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
