"""Check the constant harmonic in the 2001 second-order eigenvalue expansion."""

import argparse
import json
import os
from pathlib import Path

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(var, "1")

import numpy as np
from scipy.special import ive


def kernels(q, broad, spread_degrees, order):
    """Analytic coefficients for the repository's unscaled diagnostic kernels."""
    m = np.arange(order + 1)
    local = np.exp(-2*(m*np.deg2rad(20))**2) - np.exp(-2*(m*np.deg2rad(60))**2)
    n = np.arange(2*order + 1)
    a, b = q**2 / 4, (q*broad)**2 / 4
    lateral = .5*(-1.)**n * (ive(n, a) - ive(n, b)) * np.sinc(n*spread_degrees/90)
    return local, lateral


def signed_spectrum(local, lateral, beta):
    """Construct Eq. 26 on all signed harmonics and split by reflection."""
    order = len(local) - 1
    modes = np.arange(-order, order + 1)
    full = np.diag(local[abs(modes)]) + beta * lateral[abs(np.subtract.outer(modes, modes))]
    identity = np.eye(len(modes))
    right, left = identity[:, order+1:], identity[:, :order][:, ::-1]
    bases = {"even": np.column_stack((identity[:, order], (right + left)/np.sqrt(2))),
             "odd": (right - left)/np.sqrt(2)}
    return {parity: float(np.linalg.eigvalsh(basis.T @ full @ basis)[-1])
            for parity, basis in bases.items()}


STEPS = (.01, .005)


def compare(local, lateral):
    """Return beta² coefficients, independent of the growth-rate prefactor."""
    if local[1] <= np.delete(local, 1).max():
        raise ValueError("the p=1 harmonic must be an isolated local maximum")
    zero = signed_spectrum(local, lateral, 0)
    curvature = []
    for h in STEPS:
        pos = signed_spectrum(local, lateral, h)
        neg = signed_spectrum(local, lateral, -h)
        curvature.append({k: ((pos[k] - zero[k]) + (neg[k] - zero[k])) / (2*h*h)
                          for k in zero})
    result = {}
    m = np.arange(2, len(local))
    for parity, sign in (("even", 1), ("odd", -1)):
        other = np.sum((lateral[m-1] + sign*lateral[m+1])**2 / (local[1] - local[m]))
        constant = (1 + sign) * lateral[1]**2 / (local[1] - local[0])
        coarse, fine = (sample[parity] for sample in curvature)
        result[parity] = {
            "constant_term": float(constant),
            "literal_eq29": float(other + 2*constant),
            "normalized": float(other + constant),
            "signed_centered": [coarse, fine],
            "signed_limit": (4*fine - coarse)/3,
        }
    return result


def study():
    order, q = 10, 1.
    cases = []
    for broad in (3., 1.5):
        for spread in (0., 60.):
            local, lateral = kernels(q, broad, spread, order)
            cases.append({"wide_sigma": broad, "spread_degrees": spread,
                          "W1": float(local[1]), "L1": float(lateral[1]),
                          "branches": compare(local, lateral)})
    return {
        "format": "bressloff-concordance-v1",
        "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001",
        "implementation_status": "independent_second_order_convention_check",
        "public_claim_level": "diagnostic",
        "rights_status": "generated_numerical_data_only",
        "calibration_claim_allowed": False,
        "source": "https://doi.org/10.1098/rstb.2000.0769",
        "quantity": "coefficient of beta squared in (lambda + alpha)/(sigma1 mu)",
        "harmonic_cutoff": order, "q": q, "beta_steps": STEPS,
        "local_sigma_degrees": [20., 60.], "narrow_sigma": 1.,
        "local_inhibition": 1., "lateral_inhibition": 1., "cases": cases,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(study(), indent=2, allow_nan=False) + "\n",
                        encoding="utf-8", newline="\n")
