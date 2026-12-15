"""Focused stability diagnostics for the finite-grid odd switch."""
import argparse
import json
import os
import tempfile
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
from scipy.linalg import null_space
from scipy.sparse.linalg import LinearOperator, gmres

import bressloff_connection as cn
import bressloff_odd_switch as switch
import bressloff_odd_trace as trace
from bressloff_beyond import Solver
from bressloff_oversample import Padded, b, independent_rhs


TOL = 1.5e-14


def response_inner(a, slope, left, right):
    """The response-metric inner product on retained physical fields."""
    return float(np.sum(slope * a.lift(left) * a.lift(right)) / a.p**2)


def metric_project(a, slope, vectors, translations):
    """Remove translations using the response metric, not Euclidean QR."""
    basis = [np.asarray(v, dtype=float).copy() for v in translations]
    gram = np.array([[response_inner(a, slope, x, y) for y in basis] for x in basis])
    if np.linalg.cond(gram) > 1.e12:
        raise ArithmeticError("translation metric Gram matrix is singular")
    result = []
    for vector in vectors:
        coeff = np.linalg.solve(gram, [response_inner(a, slope, x, vector) for x in basis])
        result.append(vector - sum(c*x for c, x in zip(coeff, basis)))
    return result


def critical_quadratures(h):
    """Three complex wave rows, retaining both real quadratures of each."""
    return [h.waves[i].real.reshape(h.mode.shape).copy() for i in range(3)] + \
           [h.waves[i].imag.reshape(h.mode.shape).copy() for i in range(3)]


def orthonormal_metric(a, slope, vectors):
    kept = []
    for vector in vectors:
        value = vector.copy()
        for prior in kept:
            value -= response_inner(a, slope, prior, value) * prior
        norm = response_inner(a, slope, value, value)
        if norm > 1.e-24:
            kept.append(value / np.sqrt(norm))
    if not kept:
        raise ArithmeticError("critical quadratures collapsed after translation removal")
    return kept


def stability_form(h, u, e, switching_trial=None):
    """Return response-metric Ritz diagnostics for a general field."""
    a = Padded(h, 3*h.n, e)
    refined = Padded(h, 5*h.n, e)
    response, slope = b.response(a.lift(u), h.bias)
    translations = [switch._translations(u)[:, i].reshape(u.shape) for i in range(2)]
    trials = metric_project(a, slope, critical_quadratures(h), translations)
    basis = orthonormal_metric(a, slope, trials)

    def jacobian(v):
        return a.derivative(v, slope)

    matrix = np.array([[response_inner(a, slope, x, jacobian(y)) for y in basis]
                       for x in basis])
    asymmetry = float(np.max(np.abs(matrix-matrix.T)))
    matrix = (matrix + matrix.T) / 2.
    values, vectors = np.linalg.eigh(matrix)
    switch_quotient = None
    other_max = None
    coords = None
    null_error = None
    if switching_trial is not None:
        projected = metric_project(a, slope, [switching_trial], translations)[0]
        norm = response_inner(a, slope, projected, projected)
        if norm > 1.e-24:
            projected /= np.sqrt(norm)
            coords = np.array([response_inner(a, slope, x, projected) for x in basis])
            switch_quotient = float(response_inner(a, slope, projected, jacobian(projected)))
            complement = null_space(coords[None, :])
            null_error = float(np.linalg.norm(coords @ complement))
            if null_error > 1.e-12:
                raise ArithmeticError("Ritz complement is not orthogonal to switching trial")
            other_max = (None if complement.shape[1] == 0 else
                         float(np.linalg.eigvalsh(complement.T @ matrix @ complement)[-1]))
        else:
            null_error = None
    else:
        null_error = None

    random = np.random.default_rng(20261215).normal(size=u.shape)
    eps = 2.e-6
    finite_difference = (Padded(h, 3*h.n, e).rhs(u+eps*random) -
                         Padded(h, 3*h.n, e).rhs(u-eps*random))/(2*eps)
    derivative_error = float(np.max(np.abs(finite_difference-jacobian(random))))
    j_translations = [jacobian(x) for x in translations]
    return {
        "ritz_values_response_metric": [float(x) for x in values],
        "ritz_max_is_witness_only": True,
        "ritz_positive_witness": bool(values[-1] > 1.e-10),
        "switching_trial_quotient": switch_quotient,
        "other_critical_quadrature_ritz_max": other_max,
        "switching_trial_ritz_coordinates_norm": None if switching_trial is None else float(np.linalg.norm(coords)),
        "switching_trial_ritz_outside_norm": None if switching_trial is None else float(np.sqrt(max(0., 1.-np.linalg.norm(coords)**2))),
        "ritz_nullspace_orthogonality_inf": null_error,
        "self_adjoint_form_asymmetry": asymmetry,
        "translation_jacobian_norms": [float(np.linalg.norm(x)/np.linalg.norm(t))
                                        for x, t in zip(j_translations, translations)],
        "nonlinear_derivative_check_inf": derivative_error,
        "unbordered_residual_3n": float(np.max(np.abs(a.rhs(u)))),
        "unbordered_residual_5n": float(np.max(np.abs(refined.rhs(u)))),
        "independent_residual_3n": float(np.max(np.abs(independent_rhs(a, u)))),
        "translation_residual_inf": float(max(np.linalg.norm(x)/np.linalg.norm(t)
                                              for x, t in zip(j_translations, translations))),
        "response_metric": "sum(slope*lift(v)*lift(w))/p^2; translations projected in this metric",
        "field_treatment": "general switched field; no inversion-even/odd decomposition",
        "tolerance": TOL,
    }


def positive_ritz_trial(h, u, e):
    """Reconstruct the normalized physical vector attaining the top Ritz value."""
    a = Padded(h, 3*h.n, e)
    _, slope = b.response(a.lift(u), h.bias)
    translations = [switch._translations(u)[:, i].reshape(u.shape) for i in range(2)]
    basis = orthonormal_metric(a, slope,
                               metric_project(a, slope, critical_quadratures(h), translations))
    jacobian = lambda v: a.derivative(v, slope)
    matrix = np.array([[response_inner(a, slope, x, jacobian(y)) for y in basis]
                       for x in basis])
    values, vectors = np.linalg.eigh((matrix + matrix.T) / 2.)
    vector = sum(v*coefficient for v, coefficient in zip(basis, vectors[:, -1]))
    return vector, float(values[-1])


def solve_parent_at_gain(h, base, gain):
    """Recover the roll-side unequal parent at the switched state's gain."""
    a = Padded(h, 3*h.n, gain)
    u = base.u.copy()
    preconditioner = Solver(h)
    for _ in range(10):
        response, slope = b.response(a.lift(u), h.bias)
        residual = a.rhs(u)
        if np.max(np.abs(residual)) < 2.e-14:
            return cn.point(h, u, gain)
        def action(v):
            return (a.derivative(b.even(v.reshape(u.shape)), slope)).ravel()
        op = LinearOperator((u.size, u.size), matvec=action, dtype=float)
        pre = preconditioner.preconditioner(a.mu, slope)
        step, code = gmres(op, -residual.ravel(), M=pre, rtol=2.e-11,
                           atol=2.e-14, restart=60, maxiter=8)
        if code:
            raise ArithmeticError(f"same-gain parent correction failed: {code}")
        u = b.even(u + step.reshape(u.shape))
    raise ArithmeticError("same-gain parent correction did not converge")


def bordered_eigenpair(h, u, e, initial, initial_lambda=None, reference_trial=None):
    """Bounded full-physical Newton solve for J v = lambda v."""
    a = Padded(h, 3*h.n, e)
    response, slope = b.response(a.lift(u), h.bias)
    translations = [switch._translations(u)[:, i].reshape(u.shape) for i in range(2)]
    vector = metric_project(a, slope, [initial], translations)[0]
    vector /= np.sqrt(response_inner(a, slope, vector, vector))
    lam = (response_inner(a, slope, vector, a.derivative(vector, slope))
           if initial_lambda is None else float(initial_lambda))
    gmres_codes = []
    history = []
    for _ in range(8):
        jac = lambda v: a.derivative(v, slope)
        residual = jac(vector) - lam*vector
        constraints = np.array([response_inner(a, slope, t, vector) for t in translations])
        norm_constraint = .5*(response_inner(a, slope, vector, vector)-1.)
        rhs = -np.r_[residual.ravel(), constraints, norm_constraint]
        merit = max(float(np.max(np.abs(residual))), float(np.max(np.abs(constraints))),
                    abs(float(norm_constraint)))
        history.append(merit)
        if merit < 2.e-12:
            break
        def action(z):
            dv = z[:-3].reshape(u.shape)
            dl, mx, my = z[-3:]
            field = jac(dv) - lam*dv - vector*dl + translations[0]*mx + translations[1]*my
            rows = [response_inner(a, slope, t, dv) for t in translations]
            rows.append(response_inner(a, slope, vector, dv))
            return np.r_[field.ravel(), rows]
        op = LinearOperator((u.size+3, u.size+3), matvec=action, dtype=float)
        pre_field = switch.Solver(h).preconditioner(a.mu, slope)
        pre = LinearOperator((u.size+3, u.size+3),
                             matvec=lambda z: np.r_[-pre_field @ z[:-3], z[-3:]], dtype=float)
        step, code = gmres(op, rhs, M=pre, rtol=2.e-10, atol=2.e-13,
                           restart=60, maxiter=8)
        gmres_codes.append(int(code))
        if code:
            return {"status": "unresolved_eigenpair", "gmres_codes": gmres_codes,
                    "newton_residual_history": history}
        vector += step[:-3].reshape(u.shape)
        lam += step[-3]
        # Keep the Newton iterate in the translation complement and normalized.
        vector = metric_project(a, slope, [vector], translations)[0]
        vector /= np.sqrt(response_inner(a, slope, vector, vector))
    residual = a.derivative(vector, slope)-lam*vector
    leakage = [response_inner(a, slope, t, vector) for t in translations]
    overlap = response_inner(a, slope, vector, initial)
    eps = 2.e-6
    finite_difference = (a.rhs(u+eps*vector)-a.rhs(u-eps*vector))/(2*eps)
    fd_rayleigh = response_inner(a, slope, vector, finite_difference)
    fd_error = float(np.max(np.abs(finite_difference-a.derivative(vector, slope))))
    return {
        "status": "resolved_eigenpair" if max(np.max(np.abs(residual)), max(abs(x) for x in leakage)) < 2.e-10 else "unresolved_eigenpair",
        "eigenvalue": float(lam), "rayleigh_quotient": float(response_inner(a, slope, vector, a.derivative(vector, slope))),
        "unbordered_eigen_residual_inf": float(np.max(np.abs(residual))),
        "translation_leakage_inf": float(max(abs(x) for x in leakage)),
        "overlap_with_parent_odd_trial": float(overlap),
        "overlap_with_starting_trial": float(overlap),
        "overlap_with_reference_trial": None if reference_trial is None else float(response_inner(a, slope, vector, reference_trial)),
        "centered_fd_rayleigh": float(fd_rayleigh),
        "centered_fd_sign": "positive" if fd_rayleigh > 0 else "negative" if fd_rayleigh < 0 else "zero",
        "centered_fd_jacobian_error_inf": fd_error,
        "gmres_codes": gmres_codes, "newton_residual_history": history,
        "normalization_metric": float(response_inner(a, slope, vector, vector)),
        "eigenpair_scope": "full physical Jacobian at the supplied state; no parity restriction",
    }


def run_case(n, normalized_alpha):
    h, base = trace.seed(n)
    alpha = float(normalized_alpha*n/25.)
    switched = switch.switch(h, base, alpha, iterations=12)
    if switched["status"] == "unresolved_switch":
        return {"n": n, "normalized_alpha": normalized_alpha, "status": switched["status"],
                "switch_solver": {k: v for k, v in switched.items() if k != "field"}}
    parent = solve_parent_at_gain(h, base, switched["excess"])
    odd = switch._odd_pair(h, parent.u, parent.e)[0]
    odd_trial = switch.rb.physical_perturbation(odd["vector"])
    parent_stability = stability_form(h, parent.u, switched["excess"], odd_trial)
    switched_stability = stability_form(h, switched["field"], switched["excess"], odd_trial)
    eigenpair = None
    if normalized_alpha >= 0.08 - 1.e-12:
        eigenpair = bordered_eigenpair(h, parent.u, switched["excess"], odd_trial)
    switched_positive = None
    if normalized_alpha >= 0.08 - 1.e-12:
        positive_trial, positive_rate = positive_ritz_trial(h, switched["field"], switched["excess"])
        switched_positive = bordered_eigenpair(
            h, switched["field"], switched["excess"], positive_trial,
            initial_lambda=positive_rate, reference_trial=odd_trial)
        switched_positive["starting_ritz_quotient"] = positive_rate
    return {
        "n": n, "normalized_alpha": float(normalized_alpha), "physical_alpha": alpha,
        "status": "diagnostic_candidate", "common_excess_gain": float(switched["excess"]),
        "parent": parent_stability,
        "switched": switched_stability,
        "parent_soft_eigenpair": eigenpair,
        "switched_positive_eigenpair": switched_positive,
        "switch_solver": {k: v for k, v in switched.items() if k != "field"},
        "comparison": {
            "parent_switching_trial_quotient": parent_stability["switching_trial_quotient"],
            "switched_switching_trial_quotient": switched_stability["switching_trial_quotient"],
            "parent_ritz_max": parent_stability["ritz_values_response_metric"][-1],
            "switched_ritz_max": switched_stability["ritz_values_response_metric"][-1],
            "other_ritz_max_parent": parent_stability["other_critical_quadrature_ritz_max"],
            "other_ritz_max_switched": switched_stability["other_critical_quadrature_ritz_max"],
            "growth_direction_claim": "positive local eigenpair resolved; dominance unresolved",
        },
    }


def assemble(rows):
    failures = [r for r in rows if r["status"] != "diagnostic_candidate"]
    failures.extend({"n": r["n"], "normalized_alpha": r["normalized_alpha"],
                     "status": r["parent_soft_eigenpair"]["status"]}
                    for r in rows if r.get("parent_soft_eigenpair") and
                    r["parent_soft_eigenpair"]["status"] != "resolved_eigenpair")
    failures.extend({"n": r["n"], "normalized_alpha": r["normalized_alpha"],
                     "status": r["switched_positive_eigenpair"]["status"]}
                    for r in rows if r.get("switched_positive_eigenpair") and
                    r["switched_positive_eigenpair"]["status"] != "resolved_eigenpair")
    return {
        "format": "bressloff-switch-stability-v1",
        "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001",
        "source_url": "https://doi.org/10.1098/rstb.2000.0769",
        "implementation_status": "bounded response-metric Ritz and derivative diagnostic",
        "public_claim_level": "finite-grid stability diagnostic; no true-spectrum claim",
        "rights_status": "generated summary metrics only",
        "calibration_claim_allowed": False,
        "kernel": "finite", "bias": 0.01, "orientations": 48,
        "normalized_alphas": [0.04, 0.08], "grids": [19, 25], "rows": rows,
        "failed_cases": failures,
        "limits": ["Ritz values are trial-subspace quotients, not true eigenvalues.",
                   "Other spectrum outside the six critical quadratures is unresolved.",
                   "Translation removal uses response-metric projection; finite-grid checks are not continuum stability."],
        "next_discriminating_step": "Apply a small matrix-free self-adjoint Lanczos solve on the full translation-complemented Jacobian, with an independently checked leading eigen-residual, before classifying the switch direction.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    pause = os.environ.get("BRESSLOFF_PAUSE_MARKER")
    if pause and Path(pause).exists():
        raise SystemExit("pause marker present; refusing to launch")
    with tempfile.TemporaryDirectory(prefix="bressloff-switch-stability-"):
        rows = [run_case(n, alpha) for n in (19, 25) for alpha in (0.04, 0.08)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(assemble(rows), indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
