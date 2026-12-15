"""Resolve the long-period odd seed 11 trajectory on the full tripled domain."""
import argparse
import json
from pathlib import Path

from bressloff_competition import domain, em, match, peaks
from bressloff_oblique import coupling
import numpy as np
from scipy.fft import fft, ifft, fft2, ifft2
from scipy.signal import resample
from scipy.sparse.linalg import LinearOperator, eigsh, gmres


TIMES = (1800, 6000, 12000, 24000, 36000, 48000, 60000, 72000)


def verify(run, trace, preview):
    """Compare every stored checkpoint, including orientation information at 36000."""
    if (run["seed"] != 11 or [s["time"] for s in run["trace"]] != list(TIMES[:5])
            or len(trace) < 5 or preview["xy_i8"] != run["field"]["xy_i8"]
            or not np.isclose(preview["scale"], run["field"]["scale"], atol=1.e-12, rtol=1.e-8)):
        raise ValueError("Missing or different endpoint")
    for new, old in zip(trace[:5], run["trace"], strict=True):
        if (new["time"] != old["time"]
                or not np.isclose(new["field_rhs"], old["field_rhs"], atol=1.e-12, rtol=1.e-6)
                or len(new["peaks"]) != 6 or len(old["peaks"]) != 6):
            raise ValueError("Different checkpoint")
        for a, b in zip(new["peaks"], old["peaks"], strict=True):
            if a["mode"] != b["mode"] or not abs(a["share"]-b["share"]) <= 1.e-8:
                raise ValueError("Different mode or power")


def translate(u, shift):
    """Evaluate the odd-grid interpolant at coordinates offset in domain radians."""
    n = u.shape[0]
    if n % 2 == 0:
        raise ValueError("Expected odd grid")
    k = np.fft.fftfreq(n)*n
    phase = k[:, None]*shift[0]+k[None, :]*shift[1]
    z = fft2(u, axes=(0, 1))*np.exp(1j*phase)[..., None]
    return ifft2(z, axes=(0, 1)).real


def project(u):
    return .5*(u+np.roll(u[::-1, ::-1], (1, 1), axis=(0, 1)))


def center(c, u):
    # Make the two axial coefficients real. Different whole-cell shifts
    # can change the phases of the (4,1) and (1,4) waves.
    a = em.projection(em.spectrum(u[None], c), list(em.star(c)))[0, :2]
    if min(abs(a)) < 1.e-10:
        raise ValueError("Missing phase anchors")
    phase = -.5*np.angle(a*a)/3
    v = translate(u, phase)
    p = c["n"]//3
    offsets = [(i, j) for i in (0, p, -p) for j in (0, p, -p)]

    def error(offset):
        w = np.roll(v, offset, axis=(0, 1))
        return np.linalg.norm(w-project(w))
    offset = min(offsets, key=lambda x: round(error(x), 12))
    return np.roll(v, offset, axis=(0, 1)), phase-2*np.pi*np.array(offset)/c["n"]


def solve(c, start):
    """Newton in the inversion-even subspace, checked against the unrestricted RHS."""
    apply = coupling(c)
    u = project(start)
    history = []
    for _ in range(16):
        rhs = apply(np.tanh(u))-u
        history.append(float(abs(rhs).max()))
        if history[-1] < 5.e-13:
            return u, history
        slope = 1/np.cosh(u)**2

        def action(v):
            return v-project(apply(slope*project(v.reshape(u.shape)))).ravel()

        op = LinearOperator((u.size, u.size), matvec=action, dtype=float)
        d, code = gmres(op, project(rhs).ravel(), rtol=1.e-8, atol=1.e-13,
                        restart=110, maxiter=16)
        if code:
            raise ArithmeticError(f"Unresolved Newton step {code} at {history}")
        u += project(d.reshape(u.shape))
    raise ArithmeticError(f"No convergence {history}")


def spectrum(c, u):
    """Unrestricted real Jacobian in its symmetric representation."""
    apply = coupling(c)
    root = 1/np.cosh(u)

    def action(v):
        return (root*apply(root*v.reshape(u.shape))).ravel()-v

    columns = []
    for axis in (0, 1):
        freq = np.fft.fftfreq(c["n"])*c["n"]
        k = freq[:, None, None] if axis == 0 else freq[None, :, None]
        du = ifft(fft(u, axis=axis)*(1j*k), axis=axis).real
        columns.append((root*du).ravel())
    tr = np.linalg.qr(np.stack(columns, axis=1))[0]
    op = LinearOperator((u.size, u.size), matvec=action, dtype=float)
    values, vectors = eigsh(op, k=6, ncv=48, which="LA", tol=1.e-10,
                             v0=np.random.default_rng(42).standard_normal(u.size))
    shares = ((tr.T@vectors)**2).sum(axis=0)
    error = max(np.linalg.norm(action(v)-a*v) for a, v in zip(values, vectors.T))
    if not (error < 1.e-9 and sum(shares > .99) == 2 and sum(shares < .01) == 4):
        raise ArithmeticError(f"Unresolved spectrum {error}, {values}, {shares}")
    index = np.flatnonzero(shares < .01)[-1]
    rates = dict(translations=values[shares > .99].tolist(), leading=float(values[index]),
                 max_residual=float(error), rates=values[::-1].tolist(),
                 translation_shares=shares[::-1].tolist())
    return rates, vectors[:, index].reshape(u.shape)/root


def probe(c, u, direction, rate):
    du = direction*(1.e-5/abs(direction).max())
    pair = np.stack([u+du, u-du])
    kernel = em.build(c)
    steps = 64
    for _ in range(steps):
        pair = em.step(pair, kernel, c["critical_mu"]*(1+em.EPS), 1., 0.)
    observed = float(np.log(np.linalg.norm(pair[0]-pair[1])/(2*np.linalg.norm(du)))/steps)
    if not abs(observed-rate) < 1.e-8:
        raise ArithmeticError("Perturbation disagrees with the shape eigenvalue")
    return dict(observed=observed, predicted=rate, absolute_error=abs(observed-rate),
                steps=steps, dt=1., amplitude=1.e-5)


def trial(c, start):
    u, hist = solve(c, start)
    waves = peaks(c, u)
    if {tuple(w["mode"]) for w in waves[:3]} != {(3, 0), (0, 3), (3, 3)}:
        raise ArithmeticError("Lost three main waves")
    rates, direction = spectrum(c, u)
    check = probe(c, u, direction, rates["leading"])
    print(c["n"], hist[-1], rates["leading"], rates["translations"], flush=True)
    return u, dict(domain=c, peaks=waves, residuals=hist, stability=rates, probe=check,
                   start_relative_l2=match.relative(start-u, start))


def stationary(c, endpoint):
    start, shift = center(c, endpoint)
    u, base = trial(c, start)
    base.update(field=em.preview(u), center_rad=shift.tolist(),
                projection_relative_l2=match.relative(project(start)-start, start))
    d = em.setup("odd", 120, n=17, cells=3, scale=c["scale"])
    v = resample(resample(u, d["n"], axis=0), d["n"], axis=1)
    fine, refined = trial(d, v)
    refined.update(field=em.preview(fine))
    controls = []
    for offset in ((1, 0), (0, 1), (1, 1)):
        # A half grid step also preserves inversion (about an inter-site center).
        # On the odd grid this is equivalent to pi up to an integer grid shift.
        _, row = trial(c, translate(start, np.pi*np.array(offset)))
        controls.append(dict(row, half_steps=list(offset)))
    return u, [base, refined], controls


def integrate(c):
    kernel = em.build(c)
    mu = c["critical_mu"]*(1+em.EPS)
    u = em.initial(c, [11])
    states = {}
    for t in range(1, TIMES[-1]+1):
        u = em.step(u, kernel, mu, 1., 0.)
        if t in TIMES:
            print("time", t, flush=True)
            states[t] = u[0].copy()
    return states


def report(archive, states=None):
    c = domain("odd", 13, 1.05)
    mu = c["critical_mu"]*(1+em.EPS)
    row, = [r for r in archive["trials"] if r["kind"] == "odd" and r["period_factor"] == 1.05]
    if (archive["format"] != "bressloff-competition-v1" or c != row["domain"]
            or archive["dt"] != 1. or archive["excess"] != em.EPS or row["mu"] != mu):
        raise ValueError("Reference settings differ")
    run, = [r for r in row["runs"] if r["seed"] == 11]
    if states is None:
        states = integrate(c)
    kernel = em.build(c)
    trace = [dict(time=t, field_rhs=match.residual(states[t], kernel, mu),
                  peaks=peaks(c, states[t])) for t in TIMES]
    verify(run, trace, em.preview(states[36000]))
    target, trials, controls = stationary(c, states[36000])
    for item in trace:
        u = states[item["time"]]
        _, shift = center(c, u)
        ref = translate(target, -shift)
        distance = match.distance(u, ref)
        item.update(relative_l2=distance["relative_l2"], off_cell_l2=distance["off_cell_l2"],
                    target_rhs=match.residual(ref, kernel, mu), center_rad=shift.tolist())
    return dict(format="bressloff-third-v1", model_family="bressloff_orientation_hypercolumn",
                source_key="bressloff-2001", implementation_status="long-period stationary shape and dynamics",
                public_claim_level="conditional numerical diagnostic", calibration_claim_allowed=False,
                rights_status="generated fields and metrics only", reference=archive["format"],
                matched_checkpoints=5, domain=c, seed=11, period_factor=1.05, mu=mu, excess=em.EPS,
                dt=1., trace=trace, trials=trials, phase_controls=controls,
                field=em.preview(states[TIMES[-1]]), target=em.preview(ref))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--reference", type=Path, default=Path(__file__).resolve().parents[1]
                     / "reports" / "bressloff-competition.json")
    args = cli.parse_args()
    data = report(json.loads(args.reference.read_bytes()))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes((json.dumps(data, indent=2, allow_nan=False)+"\n").encode())
