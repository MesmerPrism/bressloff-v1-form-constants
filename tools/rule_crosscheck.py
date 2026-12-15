"""Independent time-continuous check of the default Rule Floquet report."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, root
from scipy.special import expit


DEFAULT_REPORT = Path(__file__).resolve().parents[1] / "reports" / "rule-2011-floquet.json"
WEIGHTS = np.array([[10., -8.5], [12., -3.]])
TAU = np.array([10., 20.])


def rates(t, u, period, amplitude):
    stimulus = amplitude * expit(50. * (math.sin(math.tau * t / period) - 0.8))
    return expit(WEIGHTS @ u + [stimulus - 2., -3.5])


def integrate(rhs, initial, period):
    sol = solve_ivp(rhs, (0., period), initial, method="DOP853",
                    rtol=2e-10, atol=1e-12, max_step=period / 32.)
    if not sol.success or not np.isfinite(sol.y[:, -1]).all():
        raise ArithmeticError(sol.message)
    return sol.y[:, -1]


def periodic_state(period, amplitude=0.6):
    """Shoot for a fixed point of the Poincare map at stimulus phase zero."""
    def advance(u):
        return integrate(lambda t, y: (rates(t, y, period, amplitude) - y) / TAU, u, period)

    seed = np.array([0.2, 0.2])
    for _ in range(5):
        seed = advance(seed)
    solution = root(lambda u: advance(u) - u, seed, tol=1e-10)
    residual = float(np.max(np.abs(advance(solution.x) - solution.x)))
    if residual > 1e-9 or np.any((solution.x < 0.) | (solution.x > 1.)):
        raise ArithmeticError(f"Periodic orbit failed to close at T={period}, error {residual}")
    return solution.x, residual


def multipliers(period, state, cycles, amplitude=0.6):
    """Propagate the nonlinear orbit and all tangent matrices simultaneously."""
    q = math.tau * np.asarray(cycles)[:, None] / 32.
    # Match the spatial quadrature, keeping the time integrator independent.
    gains = []
    for sigma in (2, 5):
        x = np.arange(-3 * sigma, 3 * sigma + 1)
        kernel = np.exp(-(x / sigma) ** 2)
        gains.append(np.cos(q * x) @ (kernel / kernel.sum()))
    kernels = WEIGHTS * np.column_stack(gains)[:, None, :]
    identity = np.eye(2)

    def rhs(t, y):
        activity = rates(t, y[:2], period, amplitude)
        slope = activity * (1. - activity)
        jacobian = (slope[:, None] * kernels - identity) / TAU[:, None]
        tangent = jacobian @ y[2:].reshape(-1, 2, 2)
        return np.concatenate(((activity - y[:2]) / TAU, tangent.ravel()))

    initial = np.concatenate((state, np.tile(identity.ravel(), len(cycles))))
    end = integrate(rhs, initial, period)
    return np.linalg.eigvals(end[2:].reshape(-1, 2, 2))


def crossings(period, state, cycles, sign):
    """Locate zeros of det(M - sign I) from the independently sampled spectrum."""
    def condition(modes):
        return np.prod(multipliers(period, state, modes) - sign, axis=1).real

    margins = condition(cycles)
    roots = set()
    for i, (a, b) in enumerate(zip(cycles, cycles[1:])):
        if margins[i] * margins[i + 1] <= 0.:
            roots.add(brentq(lambda x: condition([x])[0], a, b, xtol=1e-10))
    return sorted(roots)


def compare(report, period, sign):
    kind = "minus_period_doubling" if sign == -1 else "plus_one_to_one"

    def eligible(row):
        return abs(row["amplitude"] - 0.6) < 1e-8 and row["stim_i_fraction"] == 0.

    matches = [p for p in report["points"] if eligible(p) and p["period_ms"] == period]
    if len(matches) != 1:
        raise ValueError(f"Missing or ambiguous source slice at T={period}")
    orbit = matches[0]["orbit"]
    if not orbit.get("closed") or not 0 <= orbit["closure_linf"] <= 1e-9:
        raise ValueError(f"Rust return map did not close at T={period}")
    modes = sorted(matches[0]["modes"], key=lambda m: m["beta_cycles"])
    cycles = np.array([m["beta_cycles"] for m in modes])
    if len(cycles) != 15 or not np.allclose(cycles, np.linspace(0.5, 4., 15)):
        raise ValueError("Expected the default mode grid")
    rust = sorted(point["beta_cycles"] for curve in report["boundary_curves"]
                  if eligible(curve) and curve["kind"] == kind
                  for point in curve["points"] if point["period_ms"] == period)
    state, residual = periodic_state(period)
    reference = crossings(period, state, np.linspace(0.5, 4., 57), sign)
    radius = np.max(np.abs(multipliers(period, state, cycles)), axis=1)
    reported = np.array([m["max_abs_multiplier"] for m in modes])
    if not np.isfinite(reported).all():
        raise ValueError(f"Invalid Rust spectral radius at T={period}")
    sample = radius[np.argmin(abs(cycles - 1.))]
    step_errors = [
        {"dt_ms": probe["dt_ms"], "abs_error": abs(sample - probe["spectral_radius"])}
        for check in report.get("validation", {}).get("convergence", [])
        if check["period_ms"] == period and check["mode_cycles"] == 1.
        for probe in check["fixed_domain_grid_and_time_steps"] if probe["n"] == 32
    ]
    differences = [abs(a - b) for a, b in zip(reference, rust)] if len(reference) == len(rust) else []
    return {
        "period_ms": period, "multiplier_sign": sign, "periodic_state": state.tolist(),
        "closure_linf": residual, "rust_closure_linf": orbit["closure_linf"],
        "scipy_cycles": reference, "rust_cycles": rust,
        "root_abs_errors_cycles": differences,
        "one_cycle_spectral_radius": float(sample),
        "one_cycle_time_step_errors": sorted(step_errors, key=lambda row: -row["dt_ms"]),
        "spectral_radius_max_abs_error": float(np.max(np.abs(radius - reported))),
        "classification_disagreements_cycles": cycles[(radius > 1.) != (reported > 1.)].tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()
    data = json.loads(args.report.read_bytes())
    if data["parameter_set"] != "rule_fig8_source_like" or data["grid"]["n"] != 32:
        parser.error("Use an unmodified source-like 32-cell report")
    rows = [compare(data, 60., -1), compare(data, 110., 1)]
    print(json.dumps({"model_family": "rule_flicker_ei", "source_key": "rule-2011",
                      "implementation_status": "independent-periodic-shooting",
                      "public_claim_level": "numerical diagnostic", "calibration_claim_allowed": False,
                      "rights_status": "generated numeric values only", "rows": rows},
                     indent=2, allow_nan=False))
    if any(len(row["root_abs_errors_cycles"]) != 2 or row["classification_disagreements_cycles"]
           for row in rows):
        raise SystemExit("Crossing count or sampled instability classification differs")
    for row in rows:
        errors = row["one_cycle_time_step_errors"]
        if any(finer["abs_error"] >= coarser["abs_error"] for coarser, finer in zip(errors, errors[1:])):
            raise SystemExit("Time-step refinement did not decrease the one-cycle error")


if __name__ == "__main__":
    main()
