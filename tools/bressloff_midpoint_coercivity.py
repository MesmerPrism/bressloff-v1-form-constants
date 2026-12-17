"""Low-memory real-cosine Schur lower diagnostic for the midpoint field."""

from __future__ import annotations

import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
import numpy as np

DEFAULT_TAU = (0.0003, 0.0006, 0.001, 0.0013, 0.0015)
TOL = 5e-11
MAX_WORKSPACE_BYTES = 380 * 1024 * 1024


def _guard(guard):
    if guard is not None:
        guard()


def _modes(n):
    """Representatives: j>0 with every i, then j=0 with i>=0."""
    r = n // 2
    return [(i, j) for j in range(1, r + 1) for i in range(-r, r + 1)] + \
           [(i, 0) for i in range(0, r + 1)]


def _mode_field(n, mode, vector):
    x, y = np.indices((n, n))
    phase = 2.0 * np.pi * (mode[0] * x + mode[1] * y) / n
    spatial = np.ones((n, n)) if mode == (0, 0) else np.sqrt(2.0) * np.cos(phase)
    return spatial[..., None] * vector[None, None, :]


def _diag_at(diag, mode, m):
    arr = np.asarray(diag)
    if arr.shape == (m,):
        return arr.astype(float, copy=False)
    if arr.ndim == 3 and arr.shape[-1] == m:
        return np.asarray(arr[mode[0] % arr.shape[0], mode[1] % arr.shape[1]], dtype=float)
    if arr.ndim == 2 and arr.shape[1] == m:
        side = int(np.sqrt(arr.shape[0]))
        return np.asarray(arr[(mode[0] % side) * side + mode[1] % side], dtype=float)
    raise ValueError("h.diag must be (N,N,M), (N*N,M), or (M,)")


def _symbols(a, n, m):
    local = np.asarray(a.h.local, dtype=float)
    if local.shape != (m, m) or not np.allclose(local, local.T, atol=TOL):
        raise ValueError("h.local must be symmetric M by M")
    diag = np.asarray(a.h.diag)
    if not np.isrealobj(diag) or not np.isfinite(diag).all():
        raise ValueError("h.diag must be finite real")
    if diag.ndim == 3 and diag.shape == (n, n // 2 + 1, m):
        opposite_i = (-np.arange(n)) % n
        if np.max(np.abs(diag[:, 0] - diag[opposite_i, 0])) > TOL:
            raise ValueError("h.diag violates inversion symmetry on ky=0")
    out, defect = [], 0.0
    for mode in _modes(n):
        symbol = local + np.diag(_diag_at(a.h.diag, mode, m))
        defect = max(defect, float(np.max(np.abs(symbol - symbol.T))))
        out.append((mode, (symbol + symbol.T) / 2.0))
    return out, defect


def _extract_coords(output, modes, vectors, n):
    if len(modes) == 0:
        return np.empty(0, dtype=float)
    coeff = np.fft.fft2(output, axes=(0, 1), norm="forward")
    indices = np.asarray(modes, dtype=int)
    scale = np.array([1.0 if tuple(mode) == (0, 0) else np.sqrt(2.0) for mode in modes])
    rows, cols = indices[:, 0] % n, indices[:, 1] % n
    if output.ndim == 3:
        values = coeff[rows, cols].real
        return np.einsum("qm,qm,q->q", values, vectors, scale)
    result = np.empty((len(modes), output.shape[3]), dtype=float)
    for column in range(output.shape[3]):
        values = coeff[rows, cols, :, column].real
        result[:, column] = np.einsum("qm,qm,q->q", values, vectors, scale)
    return result


def _coords_to_field(n, modes, vectors, coordinates):
    """Synthesize real cosine columns from q-by-c coordinates without Q."""
    q, columns = coordinates.shape
    if len(modes) != q or vectors.ndim != 2 or vectors.shape[0] != q:
        raise ValueError("cosine coordinate dimensions do not agree")
    m = vectors.shape[1]
    spectrum = np.zeros((n, n, m, columns), dtype=complex)
    integer_modes = np.asarray(modes, dtype=int)
    labels = (integer_modes[:, 0] % n) * n + integer_modes[:, 1] % n
    unique, inverse = np.unique(labels, return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    counts = np.bincount(inverse, minlength=len(unique))
    offsets = np.concatenate(([0], np.cumsum(counts)))
    for group, label in enumerate(unique):
        first, last = int(offsets[group]), int(offsets[group + 1])
        selected = order[first:last]
        i, j = divmod(int(label), n)
        value = vectors[selected].T @ coordinates[selected]
        if (i, j) == (0, 0):
            spectrum[0, 0] += value
        else:
            value /= np.sqrt(2.0)
            spectrum[i % n, j % n] += value
            spectrum[(-i) % n, (-j) % n] += value
    return np.fft.ifft2(spectrum, axes=(0, 1), norm="forward").real


def _apply_s(a, slope, field):
    lifted = a.lift(field)
    if lifted.shape != slope.shape:
        raise ValueError("lifted field and slope have different shapes")
    projected = np.asarray(a.project(slope * lifted))
    if not np.isrealobj(projected):
        imag_defect = float(np.max(np.abs(projected.imag)))
        if imag_defect > TOL:
            raise ValueError("compressed slope action is not real")
        projected = projected.real
    return np.asarray(projected, dtype=float)


def _reject(reason, **extra):
    result = {"format": "bressloff-midpoint-coercivity-v1", "status": "rejected",
              "reason": reason}
    result.update(extra)
    return result


def _descriptor(modes, vectors, values):
    return [(tuple(mode), vectors[index].copy(), float(values[index]))
            for index, mode in enumerate(modes)]


def schur_lower_test(a, slope, *, cut=0.010, tau_list=DEFAULT_TAU,
                     guard=None, inversion_tolerance=5e-10, slope_upper=None,
                     smin=None, mu_lower=None, mu_upper=None, residual_steps=0,
                     residual_alpha=0.015):
    """Return JSON-native lower-Schur diagnostics using batched cosine transforms."""
    try:
        _guard(guard)
        n, m = int(a.h.n), int(a.h.m)
        if n < 3 or n % 2 == 0 or m < 1:
            return _reject("invalid odd-grid configuration")
        if not np.isfinite(cut) or cut <= 0:
            return _reject("cut must be positive")
        taus = [float(t) for t in tau_list]
        if not taus or not all(bool(np.isfinite(t)) and t >= 0 for t in taus):
            return _reject("tau_list must contain finite nonnegative values")
        if slope_upper is not None:
            slope = slope_upper
        raw_slope = np.asarray(slope)
        if not np.isrealobj(raw_slope):
            return _reject("slope must be real")
        slope = np.asarray(raw_slope, dtype=float)
        if slope.ndim != 3 or slope.shape[-1] != m or not np.isfinite(slope).all():
            return _reject("slope must be finite real with an M channel axis")
        if slope.shape[:2] not in ((n, n), (3 * n, 3 * n)):
            return _reject("slope must be retained or 3N square")
        inv = slope[np.ix_((-np.arange(slope.shape[0])) % slope.shape[0],
                           (-np.arange(slope.shape[1])) % slope.shape[1])]
        inversion_defect = float(np.max(np.abs(slope - inv)))
        if inversion_defect > inversion_tolerance:
            return _reject("inversion-even slope check failed", inversion_defect=inversion_defect)
        if np.min(slope) <= 0:
            return _reject("slope is not positive")
        diag_shape = np.asarray(a.h.diag).shape
        if len(diag_shape) == 3 and diag_shape not in ((n, n, m), (n, n // 2 + 1, m)):
            return _reject("h.diag must use N*N or N*(N//2+1) spatial layout")
        bias = float(getattr(a.h, "bias", 0.0))
        if abs(bias) >= 1:
            return _reject("bias must satisfy |bias|<1")
        d = 1.0 / (1.0 - bias * bias)
        upper_defect = max(0.0, float(np.max(slope)) - d)
        if upper_defect > 0.0:
            return _reject("slope exceeds scalar upper bound", upper_bound_defect=upper_defect)
        mu = float(a.mu)
        mu_lower = mu if mu_lower is None else float(mu_lower)
        mu_upper = mu if mu_upper is None else float(mu_upper)
        if not (np.isfinite(mu) and np.isfinite(mu_lower) and np.isfinite(mu_upper)
                and mu_lower <= mu_upper):
            return _reject("invalid mu interval")
        if not isinstance(residual_steps, int) or residual_steps not in (0, 1, 2, 3):
            return _reject("residual_steps must be an integer from 0 through 3")
        if residual_steps and (not np.isfinite(residual_alpha) or residual_alpha < 0):
            return _reject("residual_alpha must be finite and nonnegative")
        if smin is not None and (not np.isfinite(smin) or smin <= 0
                                 or smin > float(np.min(slope)) + inversion_tolerance):
            return _reject("smin must be finite and positive")

        symbols, diagonalization_defect = _symbols(a, n, m)
        if diagonalization_defect > inversion_tolerance:
            return _reject("angular symbol is not symmetric",
                           diagonalization_defect=diagonalization_defect)
        mode_array = np.asarray([mode for mode, _ in symbols], dtype=int)
        mode_vectors = np.empty((len(symbols), m, m), dtype=float)
        mode_values = np.empty((len(symbols), m), dtype=float)
        ritz_residual = ritz_orthogonality = 0.0
        for index, (_, kernel) in enumerate(symbols):
            kvals, vectors = np.linalg.eigh(kernel)
            endpoint_mu = np.where(kvals >= 0.0, mu_upper, mu_lower)
            mode_values[index] = 1.0 / d - endpoint_mu * kvals
            # eigh returns eigenvectors as columns; rows are the retained basis vectors.
            mode_vectors[index] = vectors.T
            ritz_residual = max(ritz_residual, float(np.max(np.abs(kernel @ vectors - vectors * kvals))))
            ritz_orthogonality = max(ritz_orthogonality,
                                     float(np.max(np.abs(vectors.T @ vectors - np.eye(m)))))

        crit_flat = np.flatnonzero(mode_values.ravel() < cut)
        comp_flat = np.flatnonzero(mode_values.ravel() >= cut)
        if not len(crit_flat):
            return _reject("critical subspace is empty", dimension=int(mode_values.size))
        comp_values = mode_values.ravel()[comp_flat]
        if any(t >= float(np.min(comp_values)) for t in taus):
            return _reject("trial reaches or exceeds complement D",
                           critical_dimension=int(len(crit_flat)),
                           complement_dimension=int(len(comp_flat)))
        crit_mode_index, crit_angle = np.divmod(crit_flat, m)
        comp_mode_index, comp_angle = np.divmod(comp_flat, m)
        crit_modes = mode_array[crit_mode_index]
        comp_modes = mode_array[comp_mode_index]
        crit_vectors = mode_vectors[crit_mode_index, crit_angle]
        comp_vectors = mode_vectors[comp_mode_index, comp_angle]
        crit_values = mode_values[crit_mode_index, crit_angle]
        cdim, qdim = len(crit_flat), len(comp_flat)
        dimension = int(mode_values.size)
        representative_count = int(len(symbols))
        ritz_min, ritz_max = float(np.min(mode_values)), float(np.max(mode_values))
        workspace_bytes = (len(symbols) * m * m * 8 +
                           (cdim + qdim) * m * 8 + qdim * cdim * 8 * 3 +
                           n * n * m * max(1, cdim) * 8)
        if workspace_bytes > MAX_WORKSPACE_BYTES:
            return _reject("estimated workspace exceeds memory cap",
                           estimated_workspace_mib=workspace_bytes / (1024.0 ** 2),
                           memory_cap_mib=MAX_WORKSPACE_BYTES / (1024.0 ** 2))
        del symbols, mode_vectors, mode_values

        # Exactly c slope applications produce both Scc and Sqc.
        scc = np.zeros((cdim, cdim), dtype=float)
        sqc = np.zeros((qdim, cdim), dtype=float)
        for column, (mode, vector) in enumerate(zip(crit_modes, crit_vectors)):
            _guard(guard)
            output = _apply_s(a, slope, _mode_field(n, tuple(mode), vector))
            scc[:, column] = _extract_coords(output, crit_modes, crit_vectors, n)
            sqc[:, column] = _extract_coords(output, comp_modes, comp_vectors, n)
        scc_defect = float(np.max(np.abs(scc - scc.T)))
        if scc_defect > inversion_tolerance:
            return _reject("critical compressed slope is not symmetric",
                           compressed_symmetry_defect=scc_defect)
        scc = (scc + scc.T) / 2.0
        vcc = (d * np.eye(cdim) - scc) / (d * d)
        y = -sqc / (d * d)
        correction = [y.T @ (y / (comp_values - tau)[:, None]) for tau in taus]
        residual_info = {"requested_steps": int(residual_steps), "steps_used": 0,
                         "status": "disabled" if residual_steps == 0 else "applied",
                         "alpha": float(residual_alpha), "improvement": 0.0,
                         "slope_applications_for_critical": int(cdim)}
        candidates = [[value] for value in correction]
        if residual_steps:
            candidates, residual_info = _residual_candidates(
                a, slope, comp_modes, comp_vectors, comp_values, y, n, d, taus,
                residual_steps, float(residual_alpha), guard, candidates)

        trials = []
        for tau, options in zip(taus, candidates):
            _guard(guard)
            best = None
            for step, corr in enumerate(options):
                matrix = np.diag(crit_values - tau) + vcc - corr
                eig = np.linalg.eigvalsh((matrix + matrix.T) / 2.0)
                if best is None or eig[0] > best[1]:
                    best = (step, float(eig[0]), float(eig[-1]))
            step, lower, upper = best
            row = {"tau": tau, "min_eig_A": lower, "max_eig_A": upper,
                   "selected_residual_step": int(step), "passes": bool(lower > 0)}
            if smin is not None:
                row.update({"smin": float(smin), "H_lower": float(tau * smin * smin)
                            if lower > 0 and tau > 0 else None,
                            "J_inverse_upper": float(1.0 / (tau * smin))
                            if lower > 0 and tau > 0 else None})
            trials.append(row)
        dense_control = _dense_control_check(
            a, slope, crit_modes, crit_vectors, crit_values, comp_modes,
            comp_vectors, comp_values, n, d, taus)
        return {"format": "bressloff-midpoint-coercivity-v1", "status": "ok",
                "dimension": dimension, "critical_dimension": int(cdim),
                "complement_dimension": int(qdim), "cut": float(cut), "d": d,
                "estimated_workspace_mib": float(workspace_bytes / (1024.0 ** 2)),
                "mu": mu, "mu_interval": [mu_lower, mu_upper],
                "slope_is_upper_bound": slope_upper is not None,
                "inversion_defect": inversion_defect, "upper_bound_defect": upper_defect,
                "trials": trials, "ritz_min": ritz_min, "ritz_max": ritz_max,
                "diagnostics": {"diagonalization_residual": max(diagonalization_defect, ritz_residual),
                                "basis_orthogonality_error": ritz_orthogonality,
                                "off_axis_modes": int(np.sum(np.any(mode_array != 0, axis=1))),
                                "representative_mode_count": representative_count,
                                "residual_steps": int(residual_info["steps_used"]),
                                "residual_correction": residual_info,
                                "dense_control": dense_control}}
    except (ValueError, TypeError, FloatingPointError, np.linalg.LinAlgError) as exc:
        return _reject(str(exc))


def _residual_candidates(a, slope, modes, vectors, values, y, n, d, taus,
                         steps, alpha, guard, candidates):
    results = [list(option) for option in candidates]
    total_improvement = 0.0
    for tau_index, tau in enumerate(taus):
        _guard(guard)
        a0 = values - tau
        x = y / (a0[:, None] + alpha)
        best_norm = float(np.linalg.norm(y.T @ (y / a0[:, None])))
        for step in range(1, steps + 1):
            fields = _coords_to_field(n, modes, vectors, x)
            s_x = np.empty_like(x)
            for column in range(x.shape[1]):
                _guard(guard)
                output = _apply_s(a, slope, fields[..., column])
                s_x[:, column] = _extract_coords(output, modes, vectors, n)
            bx = a0[:, None] * x + (d * x - s_x) / (d * d)
            residual = y - bx
            bound = x.T @ bx + residual.T @ x + x.T @ residual
            bound += residual.T @ (residual / a0[:, None])
            bound = (bound + bound.T) / 2.0
            results[tau_index].append(bound)
            total_improvement += best_norm - float(np.linalg.norm(bound))
            x += residual / (a0[:, None] + alpha)
            best_norm = float(np.linalg.norm(bound))
    return results, {"requested_steps": int(steps), "steps_used": int(steps),
                     "status": "applied", "alpha": float(alpha),
                     "improvement": float(total_improvement),
                     "slope_applications_for_residual": int(len(taus) * steps * x.shape[1])}


def _dense_control_check(a, slope, crit_modes, crit_vectors, crit_values,
                         comp_modes, comp_vectors, comp_values, n, d, taus):
    if len(crit_values) + len(comp_values) > 160:
        return None
    modes = np.concatenate((crit_modes, comp_modes))
    vectors = np.concatenate((crit_vectors, comp_vectors))
    all_values = np.concatenate((crit_values, comp_values))
    full = np.empty((len(modes), len(modes)))
    for column, (mode, vector) in enumerate(zip(modes, vectors)):
        full[:, column] = _extract_coords(
            _apply_s(a, slope, _mode_field(n, tuple(mode), vector)), modes, vectors, n)
    v = (d * np.eye(len(modes)) - full) / (d * d)
    cdim = len(crit_values)
    operator = np.diag(all_values) + v
    symmetry_defect = float(np.max(np.abs(operator - operator.T)))
    operator = (operator + operator.T) / 2.0
    rows = []
    for tau in taus:
        shifted = operator - tau * np.eye(len(all_values))
        qblock = shifted[cdim:, cdim:]
        schur = shifted[:cdim, :cdim] - shifted[:cdim, cdim:] @ np.linalg.solve(
            qblock, shifted[cdim:, :cdim])
        full_eig = np.linalg.eigvalsh(shifted)
        q_eig = np.linalg.eigvalsh(qblock)
        schur_eig = np.linalg.eigvalsh((schur + schur.T) / 2.0)
        full_sign = _inertia(full_eig)
        split_sign = tuple(a + b for a, b in zip(
            _inertia(q_eig), _inertia(schur_eig)))
        rows.append({"tau": float(tau),
                     "full_min_eig": float(full_eig[0]),
                     "schur_min_eig": float(schur_eig[0]),
                     "inertia_consistent": full_sign == split_sign})
    return {"available": True, "full_operator_dimension": int(len(all_values)),
            "symmetry_defect": symmetry_defect,
            "inertia_consistent": all(row["inertia_consistent"] for row in rows),
            "trials": rows}


def _inertia(values):
    return (int(np.sum(values < -1e-10)), int(np.sum(np.abs(values) <= 1e-10)),
            int(np.sum(values > 1e-10)))
