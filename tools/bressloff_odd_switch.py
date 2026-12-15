"""Resolve the negative-roll odd crossing and attempt a symmetry-breaking switch."""
import argparse
import json
import os
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
from scipy.fft import fft2, ifft2
from scipy.optimize import minimize
from scipy.sparse.linalg import LinearOperator, gmres

import bressloff_connection as cn
import bressloff_roll_bridge as rb
import bressloff_triad as triad
from bressloff_oversample import Padded, b, independent_rhs
import bressloff_sectors as sectors
from bressloff_beyond import Solver


def has_sign_change(left, right):
    return bool(np.isfinite(left) and np.isfinite(right) and left*right < 0.)


def linear_zero(x0, f0, x1, f1):
    if not has_sign_change(f0, f1) or x0 == x1:
        raise ValueError("requires a distinct sign-changing bracket")
    return float(x0-f0*(x1-x0)/(f1-f0))


def quotient(vector, translations):
    v = np.asarray(vector, dtype=float)
    t = np.asarray(translations, dtype=float)
    if t.ndim != 2 or t.shape[0] != v.size:
        raise ValueError("translation basis shape mismatch")
    gram = t.T @ t
    return v-t @ np.linalg.solve(gram, t.T@v)


def independent_rows(translations):
    t = np.asarray(translations, dtype=float)
    i = int(np.argmax(abs(t[:, 0])))
    j = int(np.argmax(abs(t[:, 0]*t[i, 1]-t[:, 1]*t[i, 0])))
    if i == j or abs(t[i, 0]*t[j, 1]-t[i, 1]*t[j, 0]) < 1.e-12:
        raise ValueError("translation gauges are rank deficient")
    keep = np.ones(t.shape[0], dtype=bool)
    keep[[i, j]] = False
    return keep, (i, j)


def branch_status(converged):
    return "nontrivial_stationary_candidate" if converged else "unresolved_switch"


def candidate_status(metrics):
    required = ("unbordered_residual_3n", "unbordered_residual_5n",
                "independent_residual", "gauge_residual_inf",
                "product_modulus", "invariant_phase", "distance_to_translated_base")
    if not all(key in metrics for key in required):
        return "unresolved_switch"
    good = (metrics["unbordered_residual_3n"] < 2.e-12 and
            metrics["unbordered_residual_5n"] < 2.e-12 and
            metrics["independent_residual"] < 2.e-12 and
            metrics["gauge_residual_inf"] < 2.e-11 and
            metrics["product_modulus"] > 1.e-12 and
            abs(metrics["invariant_phase"]) > 1.e-6 and
            metrics["distance_to_translated_base"] > 1.e-6)
    return "nontrivial_stationary_candidate" if good else "unresolved_switch"


def physical_adjoint(a, slope, z):
    """Adjoint of the retained physical Jacobian (the maps are not symmetric)."""
    return a.mu * a.project(slope * a.kernel(a.lift(z))) - z


def physical_jacobian(a, slope, v):
    return a.derivative(v, slope)


def augmented_adjoint(a, slope, col, translations, direction, vector):
    """Adjoint of the square (field, gain, two border multipliers) action."""
    t = np.asarray(translations)
    z = np.asarray(vector[:-3]).reshape(direction.shape)
    field = physical_adjoint(a, slope, z).ravel()
    field += t[:, 0]*vector[-3] + t[:, 1]*vector[-2] + direction.ravel()*vector[-1]
    return np.r_[field, np.dot(col.ravel(), z.ravel()),
                 np.dot(t[:, 0], z.ravel()), np.dot(t[:, 1], z.ravel())]


def _reciprocal_wave_vectors(h):
    vectors = []
    for wave in h.waves:
        spatial = wave.reshape(h.mode.shape)[:, :, 0]
        spectrum = fft2(spatial, norm="forward")
        i, j = np.unravel_index(np.argmax(abs(spectrum)), spectrum.shape)
        vectors.append([np.fft.fftfreq(h.n)[i]*h.n,
                        np.fft.fftfreq(h.n)[j]*h.n])
    vectors = np.asarray(vectors, dtype=float)
    if vectors.shape != (3, 2) or not np.allclose(vectors.sum(axis=0), 0.):
        raise ArithmeticError("wave basis does not contain a reciprocal triad")
    return vectors


def fourier_shift(u, shift):
    """Shift a retained physical field by a continuous radian-period shift."""
    u = np.asarray(u, dtype=float)
    n = u.shape[0]
    k = np.fft.fftfreq(n)*n
    phase = np.exp(1j*(k[:, None]*shift[0] + k[None, :]*shift[1]))
    return ifft2(fft2(u, axes=(0, 1), norm="forward")*phase[:, :, None],
                 axes=(0, 1), norm="forward").real


def translation_distance(candidate, reference, samples=13, h=None):
    """Continuously align translations using triad phases and field least squares."""
    u = np.asarray(candidate, dtype=float)
    v = np.asarray(reference, dtype=float)
    if u.shape != v.shape or u.ndim != 3:
        raise ValueError("matching physical fields required")
    if h is None:
        # Preserve the helper's older two-argument API: field least squares is
        # still continuous, but the faster triad phase seed is unavailable.
        initial = np.zeros(2)
    else:
        ca, ra = complex_amplitudes(h, u), complex_amplitudes(h, v)
        if np.min(abs(ra)) <= 1.e-12 or np.min(abs(ca)) <= 1.e-12:
            raise ArithmeticError("translation phase gauge has a vanishing wave")
        waves = _reciprocal_wave_vectors(h)
        phase_delta = np.angle(ca/ra)
        initial = np.linalg.lstsq(waves, phase_delta, rcond=None)[0]
    period = 2*np.pi
    initial = (initial+np.pi) % period-np.pi
    def objective(shift):
        return float(np.sum((u-fourier_shift(v, shift))**2))
    fit = minimize(objective, initial, method="Nelder-Mead",
                   options={"maxiter": max(80, 8*samples), "xatol": 1.e-11,
                            "fatol": 1.e-20})
    return float(b.relative(u, fourier_shift(v, fit.x)))


def _translations(u):
    n = u.shape[0]
    k = np.fft.fftfreq(n)*n
    uh = fft2(u, axes=(0, 1), norm="forward")
    dx = ifft2(1j*k[:, None, None]*uh, axes=(0, 1), norm="forward").real.ravel()
    dy = ifft2(1j*k[None, :, None]*uh, axes=(0, 1), norm="forward").real.ravel()
    t, _ = np.linalg.qr(np.column_stack((dx, dy)))
    return t[:, :2]


def complex_amplitudes(h, u):
    return h.waves.conj() @ u.ravel()/u.size


def _odd_pair(h, u, e):
    a = Padded(h, 3*h.n, e)
    block = triad.Odd(sectors.Field(a, u), (0., 0.))
    first, second = block.pair()
    rows = []
    for rate, err, vector in (first, second):
        delta, observed, defect = triad.probe(a, u, rate, vector)
        amps = _amplitudes_real(h, u)
        rows.append({"rate": float(rate), "observed_rate": float(observed),
                     "finite_difference_residual": float(defect),
                     "eigen_residual": float(err),
                     "phase_share": float(triad.phase_share(h, amps, delta)),
                     "physical_norm": float(np.linalg.norm(delta)),
                     "vector": vector})
    return rows


def _amplitudes_real(h, u):
    return h.waves.real @ u.ravel()/u.size


def stationary_row(h, point, label):
    u, e = point.u, point.e
    a = Padded(h, 3*h.n, e)
    refined = Padded(h, 5*h.n, e)
    amps = complex_amplitudes(h, u)
    product = np.prod(amps)
    odd = _odd_pair(h, u, e)
    return {
        "label": label, "n": h.n, "excess": float(e),
        "amplitudes_real": _amplitudes_real(h, u).tolist(),
        "amplitudes_complex": [[float(z.real), float(z.imag)] for z in amps],
        "triad_product": [float(product.real), float(product.imag)],
        "product_phase": float(np.angle(product)),
        "stationary_residual_3n": float(abs(a.rhs(u)).max()),
        "stationary_residual_5n": float(abs(refined.rhs(u)).max()),
        "integration_dimensions": {"retained_n": h.n, "angular_modes": h.m,
                                   "response_3n": 3*h.n, "response_5n": 5*h.n},
        "odd": [{k: v for k, v in r.items() if k != "vector"} for r in odd],
        "inversion_odd_distance": float(b.relative(u, b.even(u))),
        "field": u,
        "odd_vectors": [r["vector"] for r in odd],
    }


def _continuation(h, targets):
    path, _ = rb._anchor(h)
    for y in targets:
        path.append(cn.through(h, path[-2], path[-1], np.array([0., 1.]), y))
    return path


def resolve_crossing(n, iterations=5):
    h = b.Hexagon("even", n, 48)
    path = _continuation(h, (.004, .008, .01, .0128))
    left, right = path[-2], path[-1]
    left_row = stationary_row(h, left, "bracket_left")
    right_row = stationary_row(h, right, "bracket_right")
    history = []
    if not has_sign_change(left_row["odd"][0]["rate"], right_row["odd"][0]["rate"]):
        raise ArithmeticError(f"no odd sign change at N={n}")
    for _ in range(iterations):
        y = .5*(left.y+right.y)
        mid = cn.through(h, left, right, np.array([0., 1.]), y)
        row = stationary_row(h, mid, "crossing_refinement")
        history.append(row)
        if has_sign_change(left_row["odd"][0]["rate"], row["odd"][0]["rate"]):
            right, right_row = mid, row
        else:
            left, left_row = mid, row
    estimate = linear_zero(left.y, left_row["odd"][0]["rate"],
                           right.y, right_row["odd"][0]["rate"])
    point = cn.through(h, left, right, np.array([0., 1.]), estimate)
    estimate_row = stationary_row(h, point, "linear_zero_correction")
    rows = [left_row, right_row, *history, estimate_row]
    for row in rows:
        row.pop("field", None)
        row.pop("odd_vectors", None)
    return {"n": n, "bracket": [left.y, right.y], "linear_zero": estimate,
            "rows": rows, "point": point, "h": h}


def switch(h, base, alpha, mode=0, iterations=20):
    """Full physical square bordered Newton with prescribed odd amplitude."""
    u0, e0 = base.u.copy(), float(base.e)
    odd = _odd_pair(h, u0, e0)[mode]
    d = quotient(rb.physical_perturbation(odd["vector"]).ravel(), _translations(u0))
    d /= np.linalg.norm(d)
    t = _translations(u0)
    _, dropped = independent_rows(t)
    u, e, history, gmres_codes = u0 + alpha*d.reshape(u0.shape), e0, [], []
    for _ in range(iterations):
        a = Padded(h, 3*h.n, e)
        response, slope = b.response(a.lift(u), h.bias)
        f = a.rhs(u)
        col = h.c["critical_mu"]*a.native(response)
        gauges = np.r_[t.T@(u-u0).ravel(), d@(u-u0).ravel()-alpha]
        history.append(float(abs(f).max()))
        if history[-1] < 2.e-12 and abs(gauges).max() < 2.e-11:
            break
        def action(v):
            du = v[:-3].reshape(u.shape)
            de, lx, ly = v[-3:]
            top = (a.derivative(du, slope)+col*de).ravel()
            return np.r_[top+t[:, 0]*lx+t[:, 1]*ly, t.T@du.ravel(), d@du.ravel()]
        op = LinearOperator((u.size+3, u.size+3), matvec=action, dtype=float)
        pre_field = Solver(h).preconditioner(a.mu, slope)
        pre = LinearOperator((u.size+3, u.size+3),
                             matvec=lambda v: np.r_[-pre_field@v[:-3], v[-3:]], dtype=float)
        step, code = gmres(op, np.r_[-f.ravel(), -gauges], M=pre,
                           rtol=2.e-9, atol=2.e-12, restart=100, maxiter=12)
        gmres_codes.append(int(code))
        if code:
            break
        old = max(history[-1], float(abs(gauges).max()))
        accepted = False
        for scale in (1., .5, .25, .125):
            tu, te = u+scale*step[:-3].reshape(u.shape), e+scale*step[-3]
            tf = Padded(h, 3*h.n, te).rhs(tu)
            tg = np.r_[t.T@(tu-u0).ravel(), d@(tu-u0).ravel()-alpha]
            if max(float(abs(tf).max()), float(abs(tg).max())) < old:
                u, e, accepted = tu, te, True
                break
        if not accepted:
            break
    a, refined = Padded(h, 3*h.n, e), Padded(h, 5*h.n, e)
    gauges = np.r_[t.T@(u-u0).ravel(), d@(u-u0).ravel()-alpha]
    final_residual = float(abs(a.rhs(u)).max())
    odd_distance = float(b.relative(u, b.even(u)))
    return {"alpha": float(alpha), "excess": float(e), "iterations": len(history),
            "residual_history": history, "unbordered_residual_3n": final_residual,
            "unbordered_residual_5n": float(abs(refined.rhs(u)).max()),
            "independent_residual": float(abs(independent_rhs(a, u)).max()),
            "gauge_residual_inf": float(abs(gauges).max()),
            "inversion_odd_distance": odd_distance,
            "relative_inversion_odd_distance": odd_distance/float(np.linalg.norm(u)),
            "distance_to_translated_base": translation_distance(u, u0, h=h),
            "product_phase": float(np.angle(np.prod(complex_amplitudes(h, u)))),
            "product_modulus": float(abs(np.prod(complex_amplitudes(h, u)))),
            "invariant_phase": float(np.angle(np.prod(complex_amplitudes(h, u)))),
            "integration_dimensions": {"retained_n": h.n, "angular_modes": h.m,
                                       "response_3n": 3*h.n, "response_5n": 5*h.n},
            "gmres_codes": gmres_codes,
            "gain_column_preconditioner": "physical field-block preconditioner with bordered GMRES",
            "dropped_translation_rows": [],
            "translation_gauge_rank": 2,
            "status": candidate_status({
                "unbordered_residual_3n": final_residual,
                "unbordered_residual_5n": float(abs(refined.rhs(u)).max()),
                "independent_residual": float(abs(independent_rhs(a, u)).max()),
                "gauge_residual_inf": float(abs(gauges).max()),
                "product_modulus": float(abs(np.prod(complex_amplitudes(h, u)))),
                "invariant_phase": float(np.angle(np.prod(complex_amplitudes(h, u)))),
                "distance_to_translated_base": translation_distance(u, u0, h=h)}),
            "field": u}


def assemble(crossings, switches):
    public_crossings = [{k: v for k, v in c.items() if k not in ("point", "h")} for c in crossings]
    public_switches = []
    for s in switches:
        public_switches.append({k: v for k, v in s.items() if k != "field"})
    return {
        "format": "bressloff-odd-switch-v1",
        "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001",
        "source_url": "https://doi.org/10.1098/rstb.2000.0769",
        "implementation_status": "multi-resolution odd crossing and full physical bordered switch attempt",
        "public_claim_level": "sampled finite-grid crossing and bounded switch diagnostic",
        "rights_status": "generated summary metrics only",
        "calibration_claim_allowed": False,
        "kernel": "finite", "bias": .01, "orientations": 48,
        "crossings": public_crossings,
        "switches": public_switches,
        "limits": ["No global branch-existence or exclusion theorem",
                   "Switch attempts use finite signed odd amplitudes and bounded bordered-GMRES budgets",
                   "Unbordered residual and translation-distance checks are required for a candidate"],
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--phase", choices=("full", "crossings", "switch"), default="full")
    cli.add_argument("--checkpoint", type=Path)
    args = cli.parse_args()
    checkpoint = args.checkpoint or (args.work/"odd-crossing-n19.npz")
    if args.phase == "switch":
        with np.load(checkpoint, allow_pickle=False) as data:
            u, e = data["u"], float(data["e"])
            crossings_public = json.loads(str(data["crossings_json"]))
        h = b.Hexagon("even", 19, 48)
        amps = _amplitudes_real(h, u)
        base = cn.arc.Point(u, float(amps[0]), float((amps[1]+amps[2])/2), e)
        switches = [switch(h, base, alpha) for alpha in (-.02, .02)]
        result = {"format": "bressloff-odd-switch-v1", "model_family": "bressloff_orientation_hypercolumn",
                  "source_key": "bressloff-2001", "source_url": "https://doi.org/10.1098/rstb.2000.0769",
                  "implementation_status": "multi-resolution odd crossing and full physical bordered switch attempt",
                  "public_claim_level": "sampled finite-grid crossing and bounded switch diagnostic",
                  "rights_status": "generated summary metrics only", "calibration_claim_allowed": False,
                  "kernel": "finite", "bias": .01, "orientations": 48,
                  "crossings": crossings_public, "switches": [{k: v for k, v in s.items() if k != "field"} for s in switches],
                             "limits": ["No global branch-existence or exclusion theorem", "Finite signed odd amplitudes and bounded bordered-GMRES budgets",
                             "Unbordered residual and translation-distance checks are required"]}
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
        return
    crossings = [resolve_crossing(n) for n in (19, 25, 31)]
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    public = [{k: v for k, v in c.items() if k not in ("point", "h")} for c in crossings]
    np.savez_compressed(checkpoint, u=crossings[0]["point"].u, e=crossings[0]["point"].e,
                        crossings_json=json.dumps(public))
    if args.phase == "crossings":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(assemble(crossings, []), indent=2, allow_nan=False)+"\n")
        return
    switches = []
    c = crossings[0]
    base = c["point"]
    for alpha in (-.01, -.005, .005, .01):
        row = switch(c["h"], base, alpha)
        row["n"] = c["n"]
        switches.append(row)
    # Independent higher-grid checks at the same signed finite amplitude.
    for c in crossings[1:]:
        for alpha in (-.005, .005):
            row = switch(c["h"], c["point"], alpha)
            row["n"] = c["n"]
            switches.append(row)
    result = assemble(crossings, switches)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
