"""Joint orientation and position of rolls, and a real-space cubic projection."""
import argparse
import json
import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def signed_power(xy, axis, k):
    """Translation-invariant product of opposite sidebands of the director."""
    phase = xy @ k
    alpha = np.arctan2(k[1], k[0])
    director = np.exp(2j*(axis-alpha))
    carrier = np.exp(1j*phase)
    z = np.mean(director*carrier)*np.mean(director*carrier.conj())
    return dict(signed_power=float(z.real), magnitude=float(abs(z)))


def rolls():
    import fitz
    from bressloff_holdout import stroke_panels
    from stability_targets import SOURCE

    reference = json.loads((ROOT/"reports/bressloff-holdout.json").read_bytes())
    modes = {p["cortical_figure"]: p["modes"][0] for p in reference["panels"]}
    results = []
    with fitz.open(SOURCE) as doc:
        for retinal, pages in [(False, (16, 17)), (True, (20, 21))]:
            panels = [pair for page in pages for pair in stroke_panels(doc[page], retinal)]
            for i, (xy, angle) in enumerate(panels[1:8:2]):
                figure = 21+i
                mode = modes[f"{figure}b"]
                k = np.array([mode["kx"], mode["ky"]])/2
                axis = angle-xy[:, 1] if retinal else angle
                row = dict(panel=f"{figure+10*retinal}b", count=len(angle),
                           **signed_power(xy, axis, k))
                if i >= 2:
                    row["mirrored_normal"] = signed_power(xy, axis, k*[-1, 1])
                if retinal:
                    row["without_transport"] = signed_power(xy, angle, k)
                    row["annuli"] = []
                    radii = np.exp(xy[:, 0])
                    for lo, hi in [(.15, .4), (.4, .65), (.65, .9)]:
                        keep = (radii >= lo) & (radii < hi)
                        row["annuli"].append(dict(inner=lo, outer=hi, count=int(sum(keep)),
                                                  **signed_power(xy[keep], axis[keep], k)))
                results.append(row)
    return results


def even_profile(n, q, ratio):
    """Direct angular collocation with Gaussian ray transform and uniform spread."""
    phi = np.pi*np.arange(n)/n
    delta = (phi[:, None]-phi+np.pi/2) % np.pi - np.pi/2

    def density(deg):
        s = np.radians(deg)
        return np.exp(-.5*(delta/s)**2)/(np.sqrt(2*np.pi)*s)

    kernel = (density(20)-density(60))/n
    fundamental = np.cos(2*phi)
    beta = ratio*(kernel[0] @ fundamental)
    nodes, weights = np.polynomial.legendre.leggauss(48)
    x = .5*(q*np.cos(phi[:, None]-nodes*np.pi/3))**2
    lateral = (np.exp(-x)-np.exp(-9*x)) @ weights/4
    matrix = kernel + np.diag(beta*lateral)
    u = np.linalg.eigh(matrix)[1][:, -1]
    scale = 2*np.mean(u*fundamental)
    if abs(scale) < 1e-6:
        raise ValueError("Leading mode lacks even fundamental")
    return u/scale


def projection(u, amplitude):
    """Probe the nonlinear field in two independent spatial phases."""
    if len(u) % 3:
        raise ValueError("120 degree shift needs a multiple of three bins")
    phase = np.cos(2*np.pi*np.arange(12)/12)
    a = u[:, None, None]*phase[None, :, None]
    b = np.roll(u, 2*len(u)//3)[:, None, None]*phase[None, None, :]
    field = 2*amplitude*a
    h = amplitude/4

    def residual(x):
        return x-np.tanh(x)

    own = np.mean(a*residual(field))/amplitude**3
    # Subtract the test mode's response in isolation before dividing by its amplitude.
    cross = np.mean(b*(residual(field+2*h*b)-residual(2*h*b)))/(amplitude**2*h)
    return float(own), float(cross-own)


def cubic(u):
    coarse = projection(u, .004)
    fine = projection(u, .002)
    own, gap = [(4*b-a)/3 for a, b in zip(coarse, fine)]
    return dict(gamma0=own, gap=gap, raw_gaps=[coarse[1], fine[1]])


def exchange(own, gap, eta):
    """Maximum transverse growth from the two coupled real test amplitudes."""
    if gap <= 0:
        return None

    def growth(lam):
        r = np.sqrt(lam/own)
        diagonal = lam-(own+gap)*r*r
        block = np.array([[diagonal, eta*r], [eta*r, diagonal]])
        return float(np.linalg.eigvalsh(block)[-1])

    printed = (eta/gap)**2
    threshold = own*printed
    return dict(eta=eta, printed=printed, threshold=threshold, growth_printed=growth(printed),
                growth_around_threshold=[growth(threshold*x) for x in (.99, 1., 1.01)])


def figure38():
    rows = []
    for n in (48, 96, 192):
        for ratio in (.01, .4):
            u = even_profile(n, 1., ratio)
            rows.append(dict(bins=n, q=1., beta_over_w1=ratio,
                             third=float(2*np.mean(u*np.cos(6*np.pi*np.arange(n)/n))),
                             **cubic(u)))
    controls = []
    for value in (1., .8):
        coeff = cubic(np.full(96, value))
        controls.append(dict(constant=value, **coeff,
                             exchange=exchange(coeff["gamma0"], coeff["gap"], .01)))
    return dict(collocation=rows, controls=controls)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = dict(format="bressloff-audit-v1", model_family="bressloff_orientation_hypercolumn",
                  source_key="bressloff-2001", implementation_status="roll and cubic checks",
                  public_claim_level="diagnostic", rights_status="summary metrics only",
                  calibration_claim_allowed=False, figure34b=rolls(), figure38=figure38())
    data = json.dumps(report, indent=2, allow_nan=False)
    if args.out:
        args.out.write_bytes((data+"\n").encode())
    else:
        print(data)


if __name__ == "__main__":
    main()
