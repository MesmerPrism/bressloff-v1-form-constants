"""Batched fourth-order Runge-Kutta shooting on a ring and a periodic square."""
import numpy as np
from scipy.special import expit

from rule_crosscheck import TAU, WEIGHTS


def modes(n, dim):
    """Enumerate all Fourier modes up to coordinate permutation and sign."""
    x = np.minimum(np.arange(n), n - np.arange(n))
    k = np.arange(n//2+1)
    if dim == 1:
        i, j = k, np.zeros_like(k)
    elif dim == 2:
        i, j = np.tril_indices(len(k))
    else:
        raise ValueError("Expected a ring or square")
    power = i*i+j*j
    gain = []
    for width in (2., 5.):
        kernel = np.exp(-(x/width)**2)
        transform = np.fft.rfft(kernel/kernel.sum()).real
        gain.append(transform[i]*transform[j])
    gain = np.column_stack(gain)
    # A uniform negative infinity-norm logarithmic measure proves contraction
    # when max_j sum_k |W_jk gain_k| / 4 < 1, using sigmoid' <= 1/4.
    bound = (abs(gain) @ abs(WEIGHTS.T)).max(axis=1)/4.
    indices = np.flatnonzero(bound >= 1.)
    order = indices[np.argsort(power[indices], kind="stable")]
    return gain[order], power[order], float(max(bound[bound < 1.], default=0.))


def pulse(steps):
    return expit(50.*(np.sin(np.pi*np.arange(2*steps+1)/steps)-.8))


def propagate(periods, amplitudes, state, gains, steps):
    """Return the homogeneous map and 2x2 monodromy in each spatial mode."""
    ge, gi = gains.T
    dt_e, dt_i = (periods / (steps*t) for t in TAU)
    he, hi = dt_e[:, None], dt_i[:, None]
    stimulus = pulse(steps)
    drive = amplitudes**2
    m = np.zeros((4, len(periods), len(gains)))
    m[[0, 3]] = 1.
    u = state.copy()

    def inc(s, matrix, p):
        e, i = s
        re = expit(WEIGHTS[0, 0]*e + WEIGHTS[0, 1]*i - 2. + drive*stimulus[p])
        ri = expit(WEIGHTS[1, 0]*e + WEIGHTS[1, 1]*i - 3.5)
        se = (dt_e*re*(1.-re))[:, None]
        si = (dt_i*ri*(1.-ri))[:, None]
        a = se*(WEIGHTS[0, 0]*ge) - he
        b = se*(WEIGHTS[0, 1]*gi)
        c = si*(WEIGHTS[1, 0]*ge)
        d = si*(WEIGHTS[1, 1]*gi) - hi
        l, r, v, w = matrix
        return (np.array([dt_e*(re-e), dt_i*(ri-i)]),
                np.array([a*l+b*v, a*r+b*w, c*l+d*v, c*r+d*w]))

    for j in range(0, 2*steps, 2):
        u1, m1 = inc(u, m, j)
        u2, m2 = inc(u+.5*u1, m+.5*m1, j+1)
        u3, m3 = inc(u+.5*u2, m+.5*m2, j+1)
        u4, m4 = inc(u+u3, m+m3, j+2)
        u += (u1+2.*u2+2.*u3+u4)/6.
        m += (m1+2.*m2+2.*m3+m4)/6.
    return u, m


def shoot(periods, amplitudes, steps, initial=None):
    """Solve independently per cell without assuming a stable attractor."""
    n = len(periods)
    u = np.full((2, n), .2) if initial is None else initial.copy()
    todo = np.arange(n)
    for _ in range(18):
        v, m = propagate(periods[todo], amplitudes[todo], u[:, todo], np.ones((1, 2)), steps)
        delta = v-u[:, todo]
        a, b, c, d = m[:, :, 0]
        a -= 1.
        d -= 1.
        det = a*d-b*c
        du = np.array([d*delta[0]-b*delta[1], a*delta[1]-c*delta[0]]) / det
        u[:, todo] -= du / np.maximum(1., abs(du).max(axis=0)/.12)
        todo = todo[abs(delta).max(axis=0) > 1.e-10]
        if not len(todo):
            break
    if len(todo) or not np.all((u >= 0.) & (u <= 1.)):
        raise ArithmeticError(f"Unclosed states at {list(zip(periods[todo], amplitudes[todo]))[:10]}")
    return u


def radii(m):
    a, b, c, d = m
    halftrace = .5*(a+d)
    det = a*d-b*c
    disc = halftrace**2-det
    rho = np.where(disc >= 0., abs(halftrace)+np.sqrt(np.maximum(0., disc)),
                   np.sqrt(np.maximum(0., det)))
    if not np.all(np.isfinite(rho)):
        raise ArithmeticError("Invalid closed-orbit spectrum")
    return rho


def spectrum(periods, amplitudes, gains, steps, initial=None):
    u = shoot(periods, amplitudes, steps, initial)
    v, m = propagate(periods, amplitudes, u, gains, steps)
    error = float(abs(v-u).max())
    rho = radii(m)
    return rho, u, error


def boundaries(periods, amplitudes, spatial_radius):
    """Bracket every sampled change of stability, retaining original endpoints."""
    result = []
    for period, row in zip(periods, spatial_radius):
        for j in np.flatnonzero((row[1:] > 1.) != (row[:-1] > 1.)):
            lo, hi = amplitudes[j:j+2]
            value = lo + (hi-lo)*(1.-row[j])/(row[j+1]-row[j])
            result.append(dict(period_ms=float(period), amplitude=float(value),
                               bracket=[float(lo), float(hi)], enters=bool(row[j] < row[j+1])))
    return result

def refine_edges(edges, gains, iterations=8):
    """Refine the sign changes of the maximum radius over retained modes."""
    if not edges:
        return
    periods = np.array([e["period_ms"] for e in edges])
    enters = np.array([e["enters"] for e in edges])
    bounds = np.array([e["bracket"] for e in edges])
    lo, hi = bounds.T
    state = None
    for _ in range(iterations):
        mid = .5*(lo+hi)
        r, state, error = spectrum(periods, mid, gains, 256, state)
        if error > 1.e-9:
            raise ArithmeticError("Unclosed orbit at instability boundary")
        upper = (r[:, 1:].max(axis=1) > 1.) == enters
        hi = np.where(upper, mid, hi)
        lo = np.where(upper, lo, mid)
    for edge, a, b in zip(edges, lo, hi):
        edge.update(linear_amplitude=edge["amplitude"], amplitude=float(.5*(a+b)),
                    refined_bracket=[float(a), float(b)])


def grid_pass(periods, amplitudes, layouts, steps, initial=None):
    """Reuse the orbit between the two spatial geometries."""
    t, a = np.meshgrid(periods, amplitudes, indexing="ij")
    gains = np.concatenate([g for g, _, _ in layouts])
    state = shoot(t.ravel(), a.ravel(), steps, initial)
    rho = []
    error = 0.
    # Bounded batches keep the RK4 stage matrices in cache.
    for j in range(0, t.size, 96):
        s = slice(j, j+96)
        v, m = propagate(t.ravel()[s], a.ravel()[s], state[:, s], gains, steps)
        error = max(error, float(abs(v-state[:, s]).max()))
        rho.append(radii(m))
    if error > 1.e-9:
        raise ArithmeticError("Unclosed orbit in grid")
    data = np.concatenate(rho).reshape((*t.shape, len(gains)))
    return np.split(data, [len(layouts[0][0])], axis=-1), state, error


def field_comparison(reference, periods, amplitudes, spatial, uniform):
    rows = []
    for row in reference["rows"]:
        i = int(np.argmin(abs(periods-row["period_ms"])))
        j = int(np.argmin(abs(amplitudes-row["amplitude"])))
        if not (np.isclose(periods[i], row["period_ms"]) and np.isclose(amplitudes[j], row["amplitude"])):
            raise ValueError("Reference point outside grid")
        rows.append(dict(period_ms=row["period_ms"], amplitude=row["amplitude"],
                         contrast=row["contrast"], spatial_unstable=bool(spatial[i, j] > 1.),
                         homogeneous_unstable=bool(uniform[i, j] > 1.)))
    checks = []
    for threshold in (.0001, .001, .01):
        disagreements = [j for j, r in enumerate(rows)
                         if (r["contrast"] > threshold) != r["spatial_unstable"]]
        checks.append(dict(threshold=threshold, agreements=len(rows)-len(disagreements),
                           disagreement_indices=disagreements))
    return dict(cycles=reference["cycles"], averaging_periods=reference["averaging_periods"],
                samples=len(rows), rows=rows, checks=checks)


def compare_edges(reference, other):
    """Pair ordered edges at equal periods, marking topology mismatches explicitly."""
    delta = []
    excluded = set()
    for period in sorted({r["period_ms"] for r in reference+other}):
        rows = [[r for r in group if r["period_ms"] == period] for group in (reference, other)]
        if [r["enters"] for r in rows[0]] != [r["enters"] for r in rows[1]]:
            excluded.add(period)
        else:
            delta.extend(abs(a["amplitude"]-b["amplitude"]) for a, b in zip(*rows))
    return dict(paired_edges=len(delta), topology_mismatch_periods_ms=sorted(excluded),
                max_amplitude_shift=max(delta, default=None),
                mean_amplitude_shift=float(np.mean(delta)) if delta else None)


def grid_report(reference):
    periods = np.arange(25, 161)
    amplitudes = np.linspace(.2, 1.4, 49)
    names = ("figure3", "figure6")
    layouts = [modes(reference[name]["n"], reference[name]["dimension"]) for name in names]
    low, initial, low_error = grid_pass(periods, amplitudes, layouts, 128)
    high, _, high_error = grid_pass(periods, amplitudes, layouts, 256, initial)
    result = {}
    for name, layout, coarse, fine in zip(names, layouts, low, high):
        ref = reference[name]
        power = layout[1][1:]
        spatial = fine[:, :, 1:].max(axis=-1)
        uniform = fine[:, :, 0]
        edges = boundaries(periods, amplitudes, spatial)
        coarse_time = boundaries(periods, amplitudes, coarse[:, :, 1:].max(axis=-1))
        coarse_amplitude = boundaries(periods, amplitudes[::2], spatial[:, ::2])
        result[name] = dict(
            n=ref["n"], dimension=ref["dimension"], periods_ms=periods.tolist(),
            amplitudes=amplitudes.tolist(), grid_points=int(spatial.size),
            modes_with_multiplicity_removed=len(power), omitted_mode_bound=layout[2],
            spatial_radius=spatial.tolist(), homogeneous_radius=uniform.tolist(),
            leading_squared_mode=power[fine[:, :, 1:].argmax(axis=-1)].tolist(),
            spatial_unstable=int(np.count_nonzero(spatial > 1.)),
            homogeneous_unstable=int(np.count_nonzero(uniform > 1.)),
            spatial_only=int(np.count_nonzero((spatial > 1.) & (uniform <= 1.))),
            boundaries=edges,
            convergence=dict(
                steps_per_period=[128, 256], closure_linf=[low_error, high_error],
                max_mode_radius_change=float(abs(fine-coarse).max()),
                spatial_classification_changes=int(np.count_nonzero(
                    (spatial > 1.) != (coarse[:, :, 1:].max(axis=-1) > 1.))),
                temporal_edges=compare_edges(edges, coarse_time),
                amplitude_edges=compare_edges(edges, coarse_amplitude)),
            field_comparison=field_comparison(ref, periods, amplitudes, spatial, uniform))
        refine_edges(edges, layout[0])
    return result
