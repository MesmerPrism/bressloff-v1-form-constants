"""Independent Rule 2011 diagnostics. No source pixels or fitted parameters."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import root
from scipy.special import expit

from rule_crosscheck import periodic_state, TAU, WEIGHTS


SCALE = math.tau * 2. / 32.  # radians per excitatory kernel width
LEGACY = 0.42868451880191133
# Approximate, independently read ordinate pairs from published Figures 8D and 9.
# Each column is sorted by height independently. Neither table seeds the solver.
# period_ms: (amplitude pair, critical beta pair)
PANEL_D = {
    46: ((.548, 1.326), (.355, .434)),
    50: ((.543, 1.238), (.409, .505)),
    55: ((.529, 1.116), (.472, .570)),
    62: ((.494, .925), (.548, .636)),
    65: ((.480, .835), (.581, .657)),
    106: ((.676, .881), (.431, .526)),
    110: ((.646, .949), (.428, .559)),
    114: ((.622, .990), (.469, .584)),
    130: ((.559, .925), (.603, .657)),
    135: ((.548, .870), (.627, .674)),
    140: ((.548, .802), (.652, .687)),
}
# period_ms: amplitude pairs at inhibition fractions 0, .2, .4, .6
PANEL_9 = {
    50: ((.552, 1.247), (.586, 1.193), (.641, 1.128), (.713, 1.067)),
    120: ((.606, 1.003), (.659, 1.086), (.743, 1.176), (.982, 1.265)),
}


def residual(z, period, sign, fraction):
    """Two closure conditions, det(M - sign I), and its beta derivative."""
    e, i, amplitude, beta = z
    gains = np.exp(-0.25 * beta**2 * np.array([1., 2.5**2]))
    weights = WEIGHTS * gains
    derivative = weights * (-0.5 * beta * np.array([1., 2.5**2]))
    identity = np.eye(2)

    def rhs(t, state):
        drive = amplitude * expit(50. * (math.sin(math.tau * t / period) - 0.8))
        rate = expit(WEIGHTS @ state[:2] + [drive - 2., fraction * drive - 3.5])
        slope = (rate * (1. - rate))[:, None]
        jac = (slope * weights - identity) / TAU[:, None]
        jac_beta = slope * derivative / TAU[:, None]
        m, dm = state[2:].reshape(2, 2, 2)
        return np.concatenate(((rate - state[:2]) / TAU, (jac @ m).ravel(),
                               (jac @ dm + jac_beta @ m).ravel()))

    start = [e, i, 1., 0., 0., 1., 0., 0., 0., 0.]
    sol = solve_ivp(rhs, (0., period), start, method="DOP853",
                    atol=2e-11, rtol=2e-9, max_step=period / 30.)
    if not sol.success:
        raise ArithmeticError(sol.message)
    y = sol.y[:, -1]
    a, b, c, d = (y[2:6].reshape(2, 2) - sign * identity).ravel()
    da, db, dc, dd = y[6:]
    return np.array([y[0] - e, y[1] - i, a*d - b*c, da*d + a*dd - db*c - b*dc])


def tangent(period, sign, fraction, guess):
    sol = root(residual, guess, args=(period, sign, fraction), tol=2e-9)
    if (not np.all(np.isfinite(sol.x)) or np.max(np.abs(sol.fun)) > 1e-7
            or not 0. < sol.x[2] < 2. or not 0.05 < sol.x[3] < 1.5):
        raise ArithmeticError(f"Unresolved tangency at T={period}, q={fraction}: {sol.x}, {sol.fun}")
    return sol.x


def continue_pair(period, sign, fraction, previous):
    pair = sorted((tangent(period, sign, fraction, z) for z in previous), key=lambda z: z[2])
    if pair[1][2] - pair[0][2] < 1e-5:
        raise ArithmeticError(f"Branches coalesced at T={period}, q={fraction}")
    return pair


def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def holdout():
    # Fixed-period corrector sections through the two tangency curves. Continue
    # away from interior starting points in both directions along each loop.
    pairs = {}
    for sign, center, left, right in [
        (-1, 55, [50, 46], [62, 65]),
        (1, 120, [114, 110, 106], [130, 135, 140]),
    ]:
        init = [[*periodic_state(center, a)[0], a, 0.55] for a in (0.4, 1.15)]
        pairs[center] = continue_pair(center, sign, 0., init)
        for periods in (left, right):
            prev = pairs[center]
            for period in periods:
                prev = continue_pair(period, sign, 0., prev)
                pairs[period] = prev

    d_rows = []
    for period, (amplitudes, betas) in PANEL_D.items():
        a = np.array([z[2] for z in pairs[period]])
        beta = np.sort([z[3] for z in pairs[period]])
        d_rows.append(dict(period_ms=period, effective_drives=a.tolist(),
                           squared_drive_axis=np.sqrt(a).tolist(), beta_sorted=beta.tolist(),
                           linear_drive_errors=(a - amplitudes).tolist(),
                           squared_drive_errors=(np.sqrt(a) - amplitudes).tolist(),
                           width_unit_errors=(beta - betas).tolist(),
                           legacy_errors=(beta * LEGACY / SCALE - betas).tolist(),
                           cell_unit_errors=(beta / 2. - betas).tolist()))
    summary = {k: rms([row[k] for row in d_rows]) for k in
               ("linear_drive_errors", "squared_drive_errors", "width_unit_errors",
                "legacy_errors", "cell_unit_errors")}
    q_rows = []
    for period, targets in PANEL_9.items():
        prev = pairs[period]
        for j, target in enumerate(targets):
            fraction = j / 5.
            if j:
                for q in np.linspace(fraction - 0.2, fraction, 5)[1:]:
                    prev = continue_pair(period, -1 if period < 80 else 1, q, prev)
            a = np.array([z[2] for z in prev])
            q_rows.append(dict(period_ms=period, inhibitory_fraction=fraction,
                               effective_drives=a.tolist(), squared_drive_axis=np.sqrt(a).tolist(),
                               width=float(np.sqrt(a[1])-np.sqrt(a[0])),
                               linear_errors=(a-target).tolist(), squared_errors=(np.sqrt(a)-target).tolist()))
    return dict(figure8d=d_rows, rms=summary, figure9=q_rows,
                figure9_linear_drive_rms=rms([row["linear_errors"] for row in q_rows]),
                figure9_squared_drive_rms=rms([row["squared_errors"] for row in q_rows]))


def shoot_pair(period, keep_traces=False, squared=True):
    """Figure 7. Solve both symmetric T and attractor branches of equation 3."""
    fraction = np.array([0.05, 0.3])
    amplitude = 0.65**2 if squared else 0.65
    local = WEIGHTS * (1. - fraction)
    remote = WEIGHTS * fraction
    matrix = np.block([[local, remote], [remote, local]])
    tau = np.tile(TAU, 2)
    identity = np.eye(4)

    def rhs(t, y):
        drive = amplitude * expit(50. * (math.sin(math.tau * t / period) - 0.8))
        r = expit(matrix @ y[:4] + [drive - 2., -3.5] * 2)
        field = (r - y[:4]) / tau
        if len(y) == 4:
            return field
        jac = ((r * (1. - r))[:, None] * matrix - identity) / tau[:, None]
        return np.concatenate((field, (jac @ y[4:].reshape(4, 4)).ravel()))

    def advance(initial, periods, sample=False, coarse=False):
        span = periods * period
        sol = solve_ivp(rhs, (0., span), initial, method="DOP853",
                        rtol=2e-6 if coarse else 2e-10, atol=1e-8 if coarse else 1e-12,
                        max_step=period / (12 if coarse else 30),
                        t_eval=np.linspace(0., span, 128 * periods + 1) if sample else None)
        if not sol.success:
            raise ArithmeticError(sol.message)
        return sol.y

    def orbit(initial, order):
        sol = root(lambda u: advance(u, order)[:, -1] - u, initial, tol=1e-9)
        result = advance(np.concatenate((sol.x, identity.ravel())), order, sample=True)
        closure = float(max(abs(result[:4, -1] - sol.x)))
        if not math.isfinite(closure) or closure > 1e-7:
            raise ArithmeticError(f"Four-state orbit did not close at T={period}")
        return result[:4, :-1], result[4:, -1].reshape(4, 4), closure

    base, _ = periodic_state(period, amplitude)
    equal, m, sym_error = orbit(np.tile(base, 2), 1)
    # Symmetric and antisymmetric perturbations are invariant subspaces.
    sym = np.linalg.eigvals(m[:2, :2] + m[:2, 2:])
    anti = np.linalg.eigvals(m[:2, :2] - m[:2, 2:])
    if max(abs(sym)) < 1. and max(abs(anti)) < 1.:
        values, order, matrix_end, error = equal, 1, m, sym_error
    else:
        # Seed asymmetry once. Estimate recurrence before fine shooting so
        # shorter symmetric repeats cannot obscure a period-doubled attractor.
        transient = advance([0.21, 0.20, 0.19, 0.20], 80, sample=True, coarse=True)
        last = transient[:, -1]
        order = next((k for k in (1, 2, 4)
                      if max(abs(last - transient[:, -1 - 128*k])) < 2e-4), 4)
        values, matrix_end, error = orbit(last, order)
        for k in (1, 2):
            if k < order and np.max(abs(values[:, :128] - values[:, k*128:(k+1)*128])) < 1e-6:
                values, matrix_end, error = orbit(values[:, 0], k)
                order = k
                break
    row = dict(period_ms=period, effective_drive=amplitude, symmetric_closure=sym_error,
               symmetric_radius=float(max(abs(sym))), antisymmetric_radius=float(max(abs(anti))),
               symmetric_peak=float(equal[0].max()), response_periods=order,
               closure=error, response_radius=float(max(abs(np.linalg.eigvals(matrix_end)))),
               depth=float(max(abs(values[0] - values[2]))),
               excitatory_peaks=values[[0, 2]].max(axis=1).tolist())
    if keep_traces:
        row["excitatory_traces_128_samples_per_period"] = values[[0, 2]].tolist()
    return row


def panel_ab():
    from rule_crosscheck import multipliers
    from scipy.optimize import brentq

    rows = []
    for period, sign in ((60, -1), (110, 1)):
        for drive in (.6, .36):
            state, closure = periodic_state(period, drive)

            def margin(modes):
                return np.prod(multipliers(period, state, modes, drive)-sign, axis=1).real

            grid = np.linspace(0., 4., 81)
            values = margin(grid)
            roots = [brentq(lambda k: margin([k])[0], lo, hi)
                     for lo, hi, a, b in zip(grid, grid[1:], values, values[1:]) if a*b < 0.]
            rows.append(dict(period_ms=period, sign=sign, effective_drive=drive,
                             closure=closure, beta=[k*SCALE for k in roots]))
    return rows


def rounded(value):
    if isinstance(value, dict):
        return {key: rounded(x) for key, x in value.items()}
    if isinstance(value, list):
        return [rounded(x) for x in value]
    if isinstance(value, float):
        return float(f"{value:.8g}")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    from rule_validation_fields import spatial_checks, coupled_checks
    from rule_validation_hex import coefficients

    print("Continuing Figure 8D and Figure 9 tangencies", flush=True)
    d = holdout()
    print("Holdout RMS", d["rms"], d["figure9_squared_drive_rms"], flush=True)
    result = dict(format="rule-independent-validation-v1", model_family="rule_flicker_ei",
                  source_key="rule-2011", implementation_status="independent-numerical-checks",
                  rights_status="generated fields and derived numeric diagnostics",
                  public_claim_level="source-target diagnostic", calibration_claim_allowed=False,
                  source_url="https://doi.org/10.1371/journal.pcbi.1002158",
                  scale_per_cycle=SCALE, legacy_scale_per_cycle=LEGACY,
                  figure8d={"rows": d["figure8d"], "rms": d["rms"]},
                  figure9={"rows": d["figure9"], "linear_drive_rms": d["figure9_linear_drive_rms"],
                           "squared_drive_rms": d["figure9_squared_drive_rms"]},
                  figure8ab=panel_ab())
    print("Shooting four-state periodic orbits", flush=True)
    result["figure7"] = [shoot_pair(t, keep_traces=True) for t in (36, 65, 94, 150, 250)]
    result["figure7_linear_control"] = [shoot_pair(t, squared=False) for t in (36, 65, 94, 150, 250)]
    print("Running periodic fields", flush=True)
    result.update(spatial_checks())
    print("Checking coupled fields", flush=True)
    result["figure11"] = coupled_checks()
    result["figure10"] = [coefficients(55., -1, 7), coefficients(110., 1, 7)]
    encoded = json.dumps(rounded(result), indent=2, allow_nan=False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes((encoded+"\n").encode())
    print("Wrote", args.out)


if __name__ == "__main__":
    main()
