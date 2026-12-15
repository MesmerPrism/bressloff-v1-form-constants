"""Compare spontaneous tripled fields with a translated stationary two-wave cell."""
import argparse
import json
from pathlib import Path

import bressloff_emergence as em  # Set BLAS thread limits before importing NumPy.
from bressloff_twomode import Sheet
from bressloff_relaxation import amplitudes, compare
import numpy as np
from scipy.fft import rfft2, irfft2


def align(c, u):
    a = em.projection(em.spectrum(u[None], c), list(em.star(c)))[0]
    # Rotations by 120 degrees cycle the ordered, signed star.
    turn = (int(abs(a).argmin())+1) % 3
    pair = a[[turn, (turn+1) % 3]]
    if min(abs(pair)) <= 1e-12:
        raise ValueError("Two phases are required")
    return turn, np.angle(pair)


def sample(cell, c, turn, phase):
    """Evaluate the stationary Fourier interpolant at all target sites."""
    n = cell.shape[0]
    p = c["n"] // c["cells"]
    k = np.fft.fftfreq(n)*n
    hat = np.fft.fft2(cell, axes=(0, 1))/n**2
    for axis, offset in enumerate(phase):
        x = 2*np.pi*np.arange(p)/p + offset
        mat = np.exp(1j*np.outer(x, k))
        mat[:, n//2] = mat[:, n//2].real  # split the even-grid Nyquist pair
        hat = np.moveaxis(np.tensordot(mat, hat, axes=(1, axis)), 0, axis)
    i, j = np.indices((c["n"], c["n"]))
    coords = (i, j, -i-j)
    field = hat.real[coords[turn] % p, coords[(turn+1) % 3] % p]
    return np.roll(field, turn*2*c["m"]//3, axis=2)


def relative(error, reference):
    return float(np.linalg.norm(error)/np.linalg.norm(reference))


def distance(u, target):
    gain = float(np.sum(u*target)/np.sum(target**2))
    p = u.shape[0]//3
    cells = u.reshape(3, p, 3, p, -1)
    mean = cells.mean(axis=(0, 2), keepdims=True)
    return dict(relative_l2=relative(u-target, u), gain=gain,
                gain_adjusted_l2=relative(u-gain*target, u),
                off_cell_l2=relative(cells-mean, cells),
                max_abs=float(abs(u-target).max()))


def residual(u, kernel, mu):
    local, diag = kernel
    y = np.tanh(u)
    response = irfft2(rfft2(y, axes=(0, 1))*diag, s=u.shape[:2], axes=(0, 1))
    return relative(mu*(response+y@local)-u, u)


def trial(kind, ref):
    c = em.setup(kind, 120, cells=3)
    seeds = [11, 23]
    checks = (1800, 3000, 6000, 9000, 12000)
    if (ref["domain"] != c or ref["dt"] != 1 or ref["excess"] != em.EPS
            or [r["seed"] for r in ref["runs"]] != seeds):
        raise ValueError("Unexpected relaxation settings")
    kernel = em.build(c)
    mu = c["critical_mu"]*(1+em.EPS)
    cells, solutions = [], []
    for n in (16, 20):
        sheet = Sheet(kind, n, c["m"], em.EPS)
        cell, history = sheet.solve()
        cells.append(cell)
        solutions.append(dict(n=n, max_abs_rhs=history[-1],
                              amplitudes=abs(sheet.amplitudes(cell)).tolist()))
    u = em.initial(c, seeds)
    rows = [dict(seed=s, trace=[]) for s in seeds]
    for t in range(1, checks[-1]+1):
        u = em.step(u, kernel, mu, 1., 0.)
        if t not in checks:
            continue
        for state, row, archive in zip(u, rows, ref["runs"]):
            amp = amplitudes(c, state)
            saved = archive["trace"][len(row["trace"])]
            if t != saved["time"] or not np.allclose(amp, saved["amplitudes"], rtol=1e-7, atol=1e-12):
                raise ValueError(f"Relaxation mismatch at {t}")
            if t == checks[-1]:
                compare(c, state, archive)
            turn, phase = align(c, state)
            coarse, target = [sample(cell, c, turn, phase) for cell in cells]
            row["trace"].append(dict(time=t, rotation_deg=120*turn, phases_rad=phase.tolist(),
                                     amplitudes=amp, reference_delta=relative(coarse-target, target),
                                     field_rhs=residual(state, kernel, mu),
                                     target_rhs=residual(target, kernel, mu),
                                     **distance(state, target)))
        print(kind, t, [row["trace"][-1]["relative_l2"] for row in rows], flush=True)
    return dict(domain=c, solutions=solutions, runs=rows)


def report(reference):
    if reference["format"] != "bressloff-relaxation-v1":
        raise ValueError("Expected relaxation report")
    refs = {t["domain"]["kind"]: t for t in reference["trials"] if t["domain"]["angle"] == 120}
    return dict(format="bressloff-match-v1", model_family="bressloff_orientation_hypercolumn",
                source_key="bressloff-2001", implementation_status="stationary full field comparison",
                public_claim_level="diagnostic", rights_status="generated summary metrics only",
                calibration_claim_allowed=False, reference=reference["format"], excess=em.EPS,
                dt=1., stationary_n=20, trials=[trial(k, refs[k]) for k in ("odd", "even")])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--reference", type=Path, default=Path(__file__).resolve().parents[1]
                     / "reports" / "bressloff-relaxation.json")
    args = cli.parse_args()
    data = report(json.loads(args.reference.read_bytes()))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes((json.dumps(data, indent=2, allow_nan=False)+"\n").encode())
