"""Densify the Figure 38 triad bridge and probe inversion-odd escape routes.

This is deliberately a bounded diagnostic.  It continues the existing N=19
inversion-even stationary path through the open ratio intervals, measures the
two odd rates with an independent physical-space check, and tries unrestricted
Newton restarts from the leading odd direction.  A failed restart is recorded
as unresolved, never as evidence of non-existence.
"""
import argparse
import json
import os
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
from scipy.fft import fft2, ifft2
from scipy.sparse.linalg import LinearOperator, gmres

import bressloff_connection as cn
import bressloff_triad as triad
from bressloff_oversample import b
from bressloff_oversample import Padded
import bressloff_sectors as sectors
from bressloff_beyond import Solver


RATIOS = cn.RATIOS


def triad_product(amplitudes):
    """The translation-invariant product A1*A2*A3."""
    a = np.asarray(amplitudes)
    if a.shape != (3,):
        raise ValueError("three triad amplitudes required")
    return np.prod(a)


def product_class(product, tol=1.e-12):
    product = complex(product)
    if not np.isfinite(product.real) or not np.isfinite(product.imag):
        raise ValueError("non-finite product")
    if abs(product) <= tol:
        return "zero"
    if abs(product.imag) > 1.e-9 * max(1., abs(product.real)):
        return "complex"
    return "positive" if product.real > 0 else "negative"


def reciprocal_wave_vectors(h):
    """Return the retained reciprocal indices represented by ``h.waves``."""
    n = h.mode.shape[0]
    vectors = []
    for wave in np.asarray(h.waves):
        spatial = wave.reshape(h.mode.shape)[:, :, 0]
        spectrum = fft2(spatial, norm="forward")
        index = np.unravel_index(np.argmax(abs(spectrum)), spectrum.shape)
        vectors.append([np.fft.fftfreq(n)[index[0]] * n,
                        np.fft.fftfreq(n)[index[1]] * n])
    vectors = np.asarray(vectors, dtype=float)
    if vectors.shape != (3, 2) or not np.allclose(vectors.sum(axis=0), 0.):
        raise ArithmeticError("wave basis does not contain a reciprocal triad")
    return vectors


def complex_amplitudes(h, u):
    """Project a physical field onto the complex retained wave patterns."""
    field = np.asarray(u, dtype=float)
    if field.shape != h.mode.shape:
        raise ValueError("field shape does not match wave basis")
    return np.asarray(h.waves.conj() @ field.ravel() / field.size, dtype=complex)


def fix_translation(phases, wave_vectors=None):
    """Set the second and third wave phases to zero and return the residue."""
    p = np.asarray(phases, dtype=float)
    if p.shape != (3,) or not np.isfinite(p).all():
        raise ValueError("three finite phases required")
    waves = (np.array([[1., 0.], [0., 1.], [-1., -1.]])
             if wave_vectors is None else np.asarray(wave_vectors, dtype=float))
    if waves.shape != (3, 2) or not np.allclose(waves.sum(axis=0), 0.):
        raise ValueError("three reciprocal wave vectors required")
    shift = np.linalg.solve(waves[1:], -p[1:])
    fixed = p + waves @ shift
    fixed -= 2*np.pi*np.rint(fixed/(2*np.pi))
    residual = float(max(abs(fixed[1:])) )
    return fixed, residual


def fourier_shift(u, shift):
    """Shift a periodic physical field by exact retained-grid Fourier phases."""
    u = np.asarray(u, dtype=float)
    if u.ndim != 3 or len(shift) != 2 or not np.isfinite(shift).all():
        raise ValueError("expected a finite square physical field and two shifts")
    n = u.shape[0]
    k = np.fft.fftfreq(n)*n
    phase = np.exp(1j*(k[:, None]*shift[0] + k[None, :]*shift[1]))
    return ifft2(fft2(u, axes=(0, 1), norm="forward")*phase[:, :, None],
                 axes=(0, 1), norm="forward").real


def phase_shift(phases, wave_vectors=None):
    """Return the exact two-coordinate shift used by fix_translation."""
    p = np.asarray(phases, dtype=float)
    waves = (np.array([[1., 0.], [0., 1.], [-1., -1.]])
             if wave_vectors is None else np.asarray(wave_vectors, dtype=float))
    if waves.shape != (3, 2) or not np.allclose(waves.sum(axis=0), 0.):
        raise ValueError("three reciprocal wave vectors required")
    return np.linalg.solve(waves[1:], -p[1:])


def dense_ratios(knots, points=1):
    if points < 1 or any(not np.isfinite(x) for x in knots):
        raise ValueError("invalid ratio mesh")
    out = [float(knots[0])]
    for left, right in zip(knots, knots[1:]):
        out.extend(np.linspace(left, right, points+2)[1:-1].tolist())
        out.append(float(right))
    return out


def status_for_restart(returned):
    return "returned_to_phase_fixed_branch" if returned else "unresolved_restart"


def classify_restart(converged, distance, tolerance=1.e-4):
    if not converged:
        return "unresolved_restart"
    return ("local_return_modulo_translation" if distance < tolerance
            else "converged_separated_candidate_unverified")


def translation_tangents(u):
    """Physical-space generators for the two periodic translations."""
    u = np.asarray(u, dtype=float)
    if u.ndim != 3 or u.shape[0] != u.shape[1] or u.shape[0] % 2 == 0:
        raise ValueError("expected an odd square physical field")
    n = u.shape[0]
    k = np.fft.fftfreq(n)*n
    z = fft2(u, axes=(0, 1), norm="forward")
    tx = ifft2(1j*k[:, None, None]*z, axes=(0, 1), norm="forward").real
    ty = ifft2(1j*k[None, :, None]*z, axes=(0, 1), norm="forward").real
    return tx, ty


def physical_jacobian(a, u, slope, v):
    """Apply the current physical-space Jacobian J = d(rhs)/d(u)."""
    return a.derivative(v, slope)


def _phase_rows(tangents):
    rows = [np.asarray(t, dtype=float).ravel() for t in tangents]
    norms = [np.linalg.norm(row) for row in rows]
    if any(not np.isfinite(norm) or norm == 0. for norm in norms):
        raise ArithmeticError("zero translation tangent")
    rows = [row/norm for row, norm in zip(rows, norms)]
    gram = np.array([[np.dot(a, b_) for b_ in rows] for a in rows])
    if np.linalg.cond(gram) > 1.e10:
        raise ArithmeticError("translation tangents are not independent")
    return rows, gram


def phase_project(u, reference, tangents):
    rows, gram = _phase_rows(tangents)
    coeff = np.linalg.solve(gram, np.array([np.dot(row, (u-reference).ravel()) for row in rows]))
    return u - sum(c*t for c, t in zip(coeff, tangents))


def bordered_newton_step(a, u, slope, rhs, tangents, preconditioner=None):
    """Solve J delta = -rhs with two orthogonality constraints C delta = 0."""
    rows, gram = _phase_rows(tangents)
    size = u.size
    tangent_matrix = np.column_stack([np.asarray(t, dtype=float).ravel()
                                      for t in tangents])

    def action(v):
        field = v[:size].reshape(u.shape)
        top = physical_jacobian(a, u, slope, field).ravel() + tangent_matrix @ v[size:]
        return np.r_[top,
                     [np.dot(row, field.ravel()) for row in rows]]

    def pre(v):
        field = v[:size]
        if preconditioner is not None:
            # Solver.preconditioner approximates (I - K)^-1, while J = K - I.
            field = -(preconditioner @ field)
        return np.r_[field, v[size:]]

    op = LinearOperator((size+2, size+2), matvec=action, dtype=float)
    inv = LinearOperator((size+2, size+2), matvec=pre, dtype=float) if preconditioner is not None else None
    augmented = np.r_[-rhs.ravel(), [0., 0.]]
    result, code = gmres(op, augmented, M=inv, rtol=2.e-8, atol=1.e-13,
                         restart=100, maxiter=8)
    return result[:size].reshape(u.shape), float(np.linalg.norm(result[size:])), int(code)


def _point(h, u, e):
    x, y, z = h.waves.real @ u.ravel() / u.size
    return cn.arc.Point(u, float(x), float((y+z)/2), float(e))


def _odd_measure(h, u, e):
    a = Padded(h, 3*h.n, e)
    block = triad.Odd(sectors.Field(a, u), (0., 0.))
    (rate, err, v), (second, err2, w) = block.pair()
    amps = complex_amplitudes(h, u)
    delta, observed, defect = triad.probe(a, u, rate, v)
    _, observed2, defect2 = triad.probe(a, u, second, w)
    phases = np.angle(np.asarray(amps, dtype=complex))
    fixed, phase_residual = fix_translation(phases, reciprocal_wave_vectors(h))
    product = triad_product(amps)
    return {
        "odd_rate": float(rate), "odd_second_rate": float(second),
        "odd_eigen_residual": float(err), "odd_second_eigen_residual": float(err2),
        "odd_fd_residual": float(defect), "odd_second_fd_residual": float(defect2),
        "odd_observed_rate": float(observed), "odd_second_observed_rate": float(observed2),
        "phase_share": triad.phase_share(h, amps, delta),
        "phase_fixed_rad": fixed.tolist(), "phase_fix_residual": phase_residual,
        "triad_product": float(np.real(product)),
        "triad_product_complex": [float(np.real(product)), float(np.imag(product))],
        "triad_phase_invariant_rad": float(np.angle(product)),
        "product_class": product_class(product),
        "amplitudes": [float(np.real(x)) for x in amps],
        "amplitudes_complex": [[float(np.real(x)), float(np.imag(x))] for x in amps],
        "ratio": float(np.real(2*amps[0]/(amps[1]+amps[2]))),
    }


def _unrestricted_restart(h, u, e, vector, sign, return_state=False):
    """Full physical-space Newton solve with bordered translation fixing."""
    a = Padded(h, 3*h.n, e)
    direction = np.fft.ifft2(np.fft.ifftshift(1j*vector, axes=(0, 1)), axes=(0, 1), norm="forward").real
    scale = 2.e-3 / max(float(abs(direction).max()), 1.e-30)
    tangents = translation_tangents(u)
    candidate = phase_project(u + sign*scale*direction, u, tangents)
    calc = Solver(h)
    history = []
    for _ in range(12):
        rhs = a.rhs(candidate)
        residual = float(abs(rhs).max())
        history.append(residual)
        if residual < 2.e-12:
            distance = b.relative(candidate, u)
            return (True, distance, history, candidate) if return_state else (True, distance, history)
        _, slope = b.response(a.lift(candidate), h.bias)
        pre = calc.preconditioner(a.mu, slope)
        delta, phase_residual, code = bordered_newton_step(a, candidate, slope, rhs, tangents, pre)
        if code:
                return (False, None, history, candidate) if return_state else (False, None, history)
        current = residual
        accepted = False
        for damping in (1., .5, .25, .125):
            trial = phase_project(candidate + damping*delta, u, tangents)
            trial_residual = float(abs(a.rhs(trial)).max())
            if trial_residual < current:
                candidate = trial
                accepted = True
                break
        if not accepted:
            return (False, None, history, candidate) if return_state else (False, None, history)
    return (False, None, history, candidate) if return_state else (False, None, history)


def _fixed_gain_even(h, seed, e, limit=14):
    """Independent fixed-gain Newton correction restricted to inversion-even fields."""
    a = Padded(h, 3*h.n, e)
    calc = Solver(h)
    candidate = b.even(seed)
    for _ in range(limit):
        rhs = a.rhs(candidate)
        if float(abs(rhs).max()) < 2.e-12:
            return candidate
        _, slope = b.response(a.lift(candidate), h.bias)
        pre = calc.preconditioner(a.mu, slope)
        def action(v):
            field = b.even(v.reshape(candidate.shape))
            return physical_jacobian(a, candidate, slope, field).ravel()
        op = LinearOperator((candidate.size, candidate.size), matvec=action, dtype=float)
        delta, code = gmres(op, -rhs.ravel(), M=LinearOperator(
            (candidate.size, candidate.size), matvec=lambda v: -(pre @ v), dtype=float),
            rtol=2.e-8, atol=1.e-13, restart=100, maxiter=8)
        if code:
            raise ArithmeticError(f"Unresolved fixed-gain even correction {code}")
        candidate = b.even(candidate + delta.reshape(candidate.shape))
    raise ArithmeticError("Fixed-gain even correction did not converge")


def _fixed_gain_constrained(h, seed, e, reference, limit=12):
    """Independent fixed-gain full correction with phase constraints."""
    a = Padded(h, 3*h.n, e)
    tangents = translation_tangents(reference)
    candidate = phase_project(seed, reference, tangents)
    calc = Solver(h)
    for _ in range(limit):
        rhs = a.rhs(candidate)
        if float(abs(rhs).max()) < 5.e-13:
            return candidate
        _, slope = b.response(a.lift(candidate), h.bias)
        pre = calc.preconditioner(a.mu, slope)
        delta, _, code = bordered_newton_step(a, candidate, slope, rhs, tangents, pre)
        if code:
            raise ArithmeticError(f"Unresolved fixed-gain constrained correction {code}")
        current = float(abs(rhs).max())
        accepted = False
        for damping in (1., .5, .25, .125):
            trial = phase_project(candidate + damping*delta, reference, tangents)
            if float(abs(a.rhs(trial)).max()) < current:
                candidate, accepted = trial, True
                break
        if not accepted:
            raise ArithmeticError("Fixed-gain constrained line search failed")
    raise ArithmeticError("Fixed-gain constrained correction did not converge")


def _residuals(h, u, e):
    native = h.c["critical_mu"]*(1+e)*h.apply(b.response(u, h.bias)[0])-u
    padded = Padded(h, 3*h.n, e).rhs(u)
    return float(abs(native).max()), float(abs(padded).max())


def resolve_candidate(h, base, candidate, e):
    """Resolve one separated restart against even and phase-constrained roots."""
    wave_vectors = reciprocal_wave_vectors(h)
    amps = complex_amplitudes(h, candidate)
    base_amps = complex_amplitudes(h, base)
    shift = phase_shift(np.angle(amps), wave_vectors)
    base_shift = phase_shift(np.angle(base_amps), wave_vectors)
    gauged = fourier_shift(candidate, shift)
    gauged_base = fourier_shift(base, base_shift)
    gauged_amps = complex_amplitudes(h, gauged)
    gauged_base_amps = complex_amplitudes(h, gauged_base)
    even_seed = b.even(gauged)
    even_root = _fixed_gain_even(h, even_seed, e)
    constrained_root = _fixed_gain_constrained(h, gauged, e, gauged_base)
    nres, pres = _residuals(h, gauged, e)
    en, ep = _residuals(h, even_root, e)
    cn, cp = _residuals(h, constrained_root, e)
    inversion_distance = float(b.relative(gauged, b.even(gauged)))
    h25 = b.Hexagon("even", 25, 48)
    base25 = b.interpolate(gauged_base, h25.mode.shape)
    candidate25 = b.interpolate(gauged, h25.mode.shape)
    even25 = _fixed_gain_even(h25, b.even(candidate25), e)
    e25n, e25p = _residuals(h25, even25, e)
    try:
        constrained25 = _fixed_gain_constrained(h25, candidate25, e, base25)
        c25n, c25p = _residuals(h25, constrained25, e)
        constrained25_status = "converged"
        c25base = float(b.relative(constrained25, base25))
        c25candidate = float(b.relative(constrained25, candidate25))
        c25error = None
    except ArithmeticError as error:
        constrained25_status = "unresolved_fixed_gain_corrector"
        c25n, c25p = _residuals(h25, candidate25, e)
        c25base = float(b.relative(candidate25, base25))
        c25candidate = 0.0
        c25error = str(error)
    return {
        "excess": float(e),
        "gain_mu": float(h.c["critical_mu"]*(1+e)),
        "critical_shift_rad": shift.tolist(),
        "critical_phases_before_rad": np.angle(amps).tolist(),
        "critical_phases_after_rad": np.angle(gauged_amps).tolist(),
        "base_critical_phases_before_rad": np.angle(base_amps).tolist(),
        "base_critical_phases_after_rad": np.angle(gauged_base_amps).tolist(),
        "phase_fix_residual": float(max(abs(fix_translation(np.angle(amps), wave_vectors)[0][1:]))),
        "base_phase_fix_residual": float(max(abs(fix_translation(np.angle(base_amps), wave_vectors)[0][1:]))),
        "inversion_distance": inversion_distance,
        "candidate_interpretation": (
            "adjacent_inversion_even_return_at_examined_gain"
            if inversion_distance < 1.e-8 else "noneven_candidate_unresolved"),
        "aligned_distance_to_base": float(b.relative(gauged, gauged_base)),
        "aligned_odd_part_norm_over_field_norm": float(
            np.linalg.norm(gauged-b.even(gauged)) / max(np.linalg.norm(gauged), 1.e-30)),
        "triad_product": float(np.real(np.prod(gauged_amps))),
        "triad_product_complex": [float(np.real(np.prod(gauged_amps))),
                                   float(np.imag(np.prod(gauged_amps)))],
        "triad_phase_invariant_rad": float(np.angle(np.prod(gauged_amps))),
        "base_triad_phase_invariant_rad": float(np.angle(np.prod(gauged_base_amps))),
        "product_class": product_class(np.prod(gauged_amps)),
        "amplitudes": [float(np.real(x)) for x in gauged_amps],
        "amplitudes_complex": [[float(np.real(x)), float(np.imag(x))] for x in gauged_amps],
        "amplitude_yz_difference": float(abs(gauged_amps[1]-gauged_amps[2])),
        "ratio": float(np.real(2*gauged_amps[0]/(gauged_amps[1]+gauged_amps[2]))),
        "native_residual": nres, "oversampled_residual": pres,
        "even_root_native_residual": en, "even_root_oversampled_residual": ep,
        "even_root_distance_to_base": float(b.relative(even_root, base)),
        "constrained_root_native_residual": cn,
        "constrained_root_oversampled_residual": cp,
        "constrained_root_distance_to_base": float(b.relative(constrained_root, gauged_base)),
        "constrained_root_distance_to_candidate": float(b.relative(constrained_root, gauged)),
        "n25_resolution": {
            "response_grid": 75,
            "even_root_native_residual": e25n,
            "even_root_oversampled_residual": e25p,
            "even_root_distance_to_base": float(b.relative(even25, base25)),
            "constrained_root_status": constrained25_status,
            "constrained_root_error": c25error,
            "constrained_root_native_residual": c25n,
            "constrained_root_oversampled_residual": c25p,
            "constrained_root_distance_to_base": c25base,
            "constrained_root_distance_to_candidate": c25candidate,
        },
    }


def refine_n25(states, ratios=(.5, .679739, 1.2)):
    """Correct three saved N=19 representatives after spectral refinement to N=25."""
    h19 = b.Hexagon("even", 19, 48)
    h25 = b.Hexagon("even", 25, 48)
    path = cn.load_near(states, 19)
    out = []
    calc = Solver(h25)
    for ratio in ratios:
        index = int(np.argmin([abs(r-ratio) for r in RATIOS]))
        u19, e = path[22+index]
        u25 = b.interpolate(u19, h25.mode.shape)
        root = calc.correct(u25, e)
        a = Padded(h25, 75, e)
        row = _odd_measure(h25, root.u, e)
        row.update(n=25, response_grid=75, ratio_target=float(ratio),
                   stationary_residual=float(abs(a.rhs(root.u)).max()),
                   source_n=19)
        out.append(row)
    return out


def run(states, work, points=1, attempts=True, refinements=True):
    h = b.Hexagon("even", 19, 48)
    path = cn.load_near(states, 19)
    knots = list(RATIOS)
    targets = dense_ratios(knots, points=points)
    rows = []
    for ratio in targets:
        index = int(np.argmin([abs(r-ratio) for r in RATIOS]))
        if abs(RATIOS[index]-ratio) < 1.e-14:
            u, e = path[22+index]
        else:
            left = max(i for i, r in enumerate(RATIOS) if r < ratio)
            right = left + 1
            pa = _point(h, path[22+left][0], path[22+left][1])
            pb = _point(h, path[22+right][0], path[22+right][1])
            q = cn.through(h, pa, pb, np.array([1., -ratio]), 0.)
            u, e = q.u, q.e
        row = {"ratio_target": float(ratio), "excess": float(e), **_odd_measure(h, u, e)}
        row["stationary_residual"] = float(abs(Padded(h, 3*h.n, e).rhs(u)).max())
        row["inversion_even_distance"] = b.relative(u, b.even(u))
        if attempts and (abs(ratio-.68)<.01 or abs(ratio-1.)<.01 or ratio in (.5, 1.2)):
            block = triad.Odd(sectors.Field(Padded(h, 3*h.n, e), u), (0., 0.))
            _, _, vector = next(block.pair())
            keep_state = abs(ratio-.675) < 1.e-14
            restarts = [_unrestricted_restart(h, u, e, vector, s, keep_state) for s in (-1, 1)]
            restart_rows = restarts
            if keep_state:
                restart_rows = [item[:3] for item in restarts]
            row["restarts"] = [{"sign": s, "status": classify_restart(ok, dist),
                                 "phase_fixed_distance": dist,
                                 "residual_history": hist}
                                for s, (ok, dist, hist) in zip((-1, 1), restart_rows)]
            row["restart_sign_invariant"] = (row["restarts"][0]["status"] == row["restarts"][1]["status"])
            if keep_state and all(item[0] for item in restarts):
                row["candidate_resolution"] = [resolve_candidate(h, u, item[3], e)
                                                for item in restarts]
        rows.append(row)
        if work:
            work.mkdir(parents=True, exist_ok=True)
            (work/f"ratio-{ratio:.8f}.json").write_text(json.dumps(row, indent=2)+"\n")
        print(ratio, row["product_class"], row["odd_rate"], flush=True)
    return rows


def assemble(rows, n25_refinement=None):
    if len(rows) < len(RATIOS) or any(r.get("product_class") not in ("positive", "negative", "zero") for r in rows):
        raise ValueError("incomplete phase bridge")
    targets = [float(r["ratio_target"]) for r in rows]
    if len(set(targets)) != len(targets) or any(not np.isfinite(x) for x in targets):
        raise ValueError("duplicated or non-finite ratio target")
    if any(not any(abs(x-r) < 1.e-12 for x in targets) for r in RATIOS):
        raise ValueError("missing prior ratio anchor")
    for r in rows:
        for key in ("stationary_residual", "inversion_even_distance", "odd_fd_residual"):
            if not np.isfinite(r[key]):
                raise ValueError("non-finite bridge measurement")
        for key in ("odd_rate", "odd_second_rate", "ratio", "triad_product",
                    "triad_phase_invariant_rad"):
            if key not in r or not np.isfinite(r[key]):
                raise ValueError("missing bridge measurement")
        if "restarts" in r:
            if len(r["restarts"]) != 2 or {x.get("sign") for x in r["restarts"]} != {-1, 1}:
                raise ValueError("malformed signed restart pair")
            for attempt in r["restarts"]:
                if attempt.get("status") not in {
                    "local_return_modulo_translation", "converged_separated_candidate_unverified",
                    "unresolved_restart"}:
                    raise ValueError("unknown restart status")
                if not attempt.get("residual_history"):
                    raise ValueError("missing restart residual history")
        if abs(r["ratio_target"]-.675) < 1.e-12:
            resolutions = r.get("candidate_resolution")
            if not isinstance(resolutions, list) or len(resolutions) != 2:
                raise ValueError("missing .675 candidate resolution")
            for result in resolutions:
                for key in ("inversion_distance", "aligned_distance_to_base",
                            "aligned_odd_part_norm_over_field_norm", "native_residual",
                            "oversampled_residual", "even_root_distance_to_base",
                            "constrained_root_distance_to_candidate"):
                    if not np.isfinite(result.get(key, np.nan)):
                        raise ValueError("malformed .675 candidate resolution")
                for key in ("critical_phases_before_rad", "critical_phases_after_rad",
                            "base_critical_phases_after_rad", "amplitudes_complex"):
                    value = result.get(key)
                    if not isinstance(value, list) or len(value) != 3:
                        raise ValueError("missing .675 phase/amplitude diagnostics")
                    if key == "amplitudes_complex":
                        if any(not isinstance(pair, list) or len(pair) != 2 or
                               not all(np.isfinite(x) for x in pair) for pair in value):
                            raise ValueError("malformed .675 complex amplitudes")
                    elif not all(np.isfinite(x) for x in value):
                        raise ValueError("malformed .675 phase diagnostics")
                if result.get("candidate_interpretation") not in {
                    "adjacent_inversion_even_return_at_examined_gain",
                    "noneven_candidate_unresolved"}:
                    raise ValueError("missing .675 candidate interpretation")
                if result.get("n25_resolution", {}).get("response_grid") != 75:
                    raise ValueError("missing N=25 candidate resolution")
                for key in ("constrained_root_native_residual",
                            "constrained_root_oversampled_residual",
                            "constrained_root_distance_to_base"):
                    if not np.isfinite(result["n25_resolution"].get(key, np.nan)):
                        raise ValueError("malformed N=25 candidate resolution")
                if result["n25_resolution"].get("constrained_root_status") not in {
                    "converged", "unresolved_fixed_gain_corrector"}:
                    raise ValueError("unknown N=25 candidate status")
    if n25_refinement is not None:
        if len(n25_refinement) != 3 or {round(r.get("ratio_target", -1), 6) for r in n25_refinement} != {0.5, .679739, 1.2}:
            raise ValueError("incomplete N=25 refinement")
        for r in n25_refinement:
            if r.get("n") != 25 or r.get("response_grid") != 75 or not np.isfinite(r.get("stationary_residual", np.nan)):
                raise ValueError("malformed N=25 refinement")
    return {
        "format": "bressloff-phase-bridge-v1",
        "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001",
        "source_url": "https://doi.org/10.1098/rstb.2000.0769",
        "implementation_status": "dense stationary triad bridge with physical bordered Newton restart probes",
        "public_claim_level": "sampled N=19 one-cell diagnostic; no global existence or exclusion theorem",
        "rights_status": "generated summary metrics only",
        "calibration_claim_allowed": False,
        "kernel": "finite", "bias": .01, "kind": "even", "m": 48,
        "aperture_nodes": 96, "native_n": 19, "response_grid": 57,
        "ratio_definition": "distinct amplitude / mean of the other two",
        "prior_evidence": "bressloff-triad-v1 and bressloff-connection-v1 preserved",
        "coverage": {"sampled_ratios": RATIOS, "rows": len(rows),
                     "interior_points_per_prior_interval": (len(rows)-len(RATIOS))/(len(RATIOS)-1)},
        "rows": rows,
        "n25_refinement": n25_refinement or [],
        "summary": {
            "min_odd_rate": min(r["odd_rate"] for r in rows),
            "max_odd_rate": max(r["odd_rate"] for r in rows),
            "min_second_odd_rate": min(r["odd_second_rate"] for r in rows),
            "max_stationary_residual": max(r["stationary_residual"] for r in rows),
            "max_odd_fd_residual": max(r["odd_fd_residual"] for r in rows),
            "product_classes": sorted(set(r["product_class"] for r in rows)),
            "restart_interpretation": "phase-fixed local returns are separated from unresolved or unverified candidates; no candidate is a proved new branch",
            "restart_sign_invariant": all(r.get("restart_sign_invariant", True) for r in rows),
            "n25_representatives": len(n25_refinement or []),
            "candidate_resolution_statuses": sorted({
                result["n25_resolution"]["constrained_root_status"]
                for row in rows for result in row.get("candidate_resolution", [])
            }),
        },
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--states", type=Path, required=True)
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--points", type=int, default=1)
    cli.add_argument("--no-attempts", action="store_true")
    args = cli.parse_args()
    rows = run(args.states, args.work, args.points, not args.no_attempts)
    result = assemble(rows, None if args.no_attempts else refine_n25(args.states))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
