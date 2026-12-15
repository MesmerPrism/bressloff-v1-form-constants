"""Pseudo-arclength continuation and finite-domain linear stability for Rule 2011."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import expit
from scipy.optimize import root

from rule_crosscheck import periodic_state, TAU, WEIGHTS
from rule_validation import rounded

ROOT = Path(__file__).resolve().parents[1]
DRIVE = .65**2
FRACTION = np.array([.05, .3])
LOCAL = WEIGHTS * (1.-FRACTION)
REMOTE = WEIGHTS * FRACTION
MATRIX = np.block([[LOCAL, REMOTE], [REMOTE, LOCAL]])
TIMES = np.tile(TAU, 2)
EYE = np.eye(4)
SWAP = EYE[[2, 3, 0, 1]]


def radius(m):
    return float(np.max(abs(np.linalg.eigvals(m))))


class Pair:
    """Fixed points of P^k or S P^k where S exchanges the two populations."""
    def __init__(self, cycles=1, symmetric=False, swap=False, tol=2.e-8):
        if swap and symmetric:
            raise ValueError("Exchange requires the full state")
        self.cycles = cycles
        self.symmetric = symmetric
        self.swap = swap
        self.tol = tol

    def integrate(self, u, period, cycles, transient=False):
        def rhs(phi, y):
            drive = DRIVE * expit(50. * (math.sin(math.tau*phi) - .8))
            rate = expit(MATRIX @ y[:4] + [drive-2., -3.5]*2)
            v = (rate-y[:4]) / TIMES
            if transient:
                return period*v
            jac = ((rate*(1.-rate))[:, None]*MATRIX - EYE)/TIMES[:, None]
            tangent = period * (jac @ y[4:].reshape(4, 5))
            tangent[:, 4] += 100.*v  # derivative with respect to period / 100
            return np.concatenate((period*v, tangent.ravel()))

        initial = u if transient else np.r_[u, np.column_stack((EYE, np.zeros(4))).ravel()]
        sol = solve_ivp(rhs, (0., cycles), initial, method="DOP853",
                        rtol=2.e-6 if transient else self.tol,
                        atol=1.e-8 if transient else self.tol/100.,
                        max_step=1./12. if transient else 1./24.,
                        t_eval=[cycles] if transient else np.linspace(0., cycles, 48*cycles+1))
        if not sol.success or not np.isfinite(sol.y).all():
            raise ArithmeticError("Integration failed")
        return sol.y

    def evaluate(self, z):
        period = z[-1]*100.
        u = np.tile(z[:2], 2) if self.symmetric else z[:4]
        y = self.integrate(u, period, self.cycles)
        op = SWAP if self.swap else EYE
        f = op @ y[:4, -1] - u
        jac = op @ y[4:, -1].reshape(4, 5)
        monodromy = jac[:, :4].copy()
        if self.swap:
            monodromy = monodromy @ monodromy
        jac[:, :4] -= EYE
        rho = radius(monodromy)
        row = dict(period_ms=float(period), state=u.tolist(), closure=float(max(abs(f))),
                   radius=rho, stable=rho < 1., depth=float(max(abs(y[0]-y[2]))),
                   peak=float(np.max(y[[0, 2]])))
        if self.symmetric:
            f = f[:2]
            jac = np.column_stack((jac[:2, :2]+jac[:2, 2:4], jac[:2, 4]))
            row.update(symmetric_radius=radius(monodromy[:2, :2]+monodromy[:2, 2:]),
                       antisymmetric_radius=radius(monodromy[:2, :2]-monodromy[:2, 2:]))
        if self.cycles > 1:
            row["one_period_distance"] = float(max(abs(u-y[:4, 48])))
            row["one_period_offset"] = (u-y[:4, 48]).tolist()
        return f, jac, row

    def seed(self, period):
        if self.symmetric and self.cycles == 1:
            state = periodic_state(period, DRIVE)[0]
        else:
            initial = [.21, .2, .19, .2] if not self.symmetric else [.21, .2]*2
            state = self.integrate(initial, period, 100, transient=True)[:, -1]
            if self.symmetric:
                state = state[:2]
        return correct(self, np.r_[state, period/100.], np.eye(len(state)+1)[-1])


def correct(model, predicted, direction):
    """Newton projection onto the hyperplane normal to the predictor."""
    z = predicted.copy()
    for _ in range(9):
        f, jac, row = model.evaluate(z)
        eq = np.r_[f, direction @ (z-predicted)]
        if np.max(abs(eq)) < 2.e-9:
            tangent = np.linalg.svd(jac)[2][-1]
            return z, tangent, row
        dz = np.linalg.solve(np.vstack((jac, direction)), eq)
        if not np.isfinite(dz).all() or np.linalg.norm(dz) > .3:
            break
        z -= dz
    raise ArithmeticError("Newton correction failed")


def follow(model, seed, sign, step, limit, stop):
    """Take a bounded number of steps with adaptive step rejection near turns."""
    path = [seed]
    z, tangent, _ = seed
    tangent = tangent if tangent[-1]*sign >= 0. else -tangent
    h = step
    while len(path) <= limit:
        prediction = z+h*tangent
        try:
            new, t_new, row = correct(model, prediction, tangent)
            if np.linalg.norm(new-prediction) > .35*h or abs(tangent @ t_new) < .8:
                raise ArithmeticError("Branch curved too quickly")
        except (ArithmeticError, np.linalg.LinAlgError):
            h *= .5
            if h < step/128.:
                return path, "minimum_step"
            continue
        tangent = t_new if tangent @ t_new >= 0. else -t_new
        z = new
        path.append((z, tangent, row))
        if stop(z, row, path[-2][2]):
            return path, "endpoint"
        h = min(1.25*h, step)
    return path, "step_limit"

def symmetry_vector(model, row):
    if model.symmetric:
        return np.array(row["one_period_offset"])
    state = np.array(row["state"])
    return state[:2]-state[2:]


def trace(model, seed_period, step):
    seed = model.seed(seed_period)

    def stop(z, row, prev):
        if model.symmetric and model.cycles == 1:
            return z[-1] < .20 or z[-1] > 2.7
        # The second copy under site exchange or a time shift carries
        # identical stability. Stop after bracketing the symmetry crossing.
        return symmetry_vector(model, row) @ symmetry_vector(model, prev) <= 0.

    halves, endings = [], []
    for direction in (-1, 1):
        half, reason = follow(model, seed, direction, step, 190, stop)
        halves.append(half)
        endings.append(reason)
    return halves[0][:0:-1]+halves[1], endings


def refine_fold(model, z):
    """Solve the fixed-point and singular-Jacobian equations jointly."""
    def extended(point):
        f, jac, _ = model.evaluate(point)
        return np.r_[f, np.linalg.det(jac[:, :-1])]
    sol = root(extended, z, tol=5.e-9)
    f, jac, row = model.evaluate(sol.x)
    u, s, vt = np.linalg.svd(jac[:, :-1])
    if max(abs(f)) > 1.e-7 or s[-1] > 2.e-6 or np.linalg.norm(sol.x-z) > .05:
        raise ArithmeticError(f"Unresolved fold at {z}, {sol.message}")
    h = 2.e-5
    delta = np.r_[vt[-1]*h, 0.]
    forward = model.evaluate(sol.x+delta)[1]
    backward = model.evaluate(sol.x-delta)[1]
    second = (forward[:, :-1]-backward[:, :-1]) @ vt[-1] / (2.*h)
    row.pop("one_period_offset", None)
    row.update(smallest_singular_value=float(s[-1]),
               next_singular_value=float(s[-2]),
               parameter_projection=float(abs(u[:, -1] @ jac[:, -1])),
               curvature_projection=float(abs(u[:, -1] @ second)))
    return row


def junction(model, row):
    """Locate a symmetry-restoring endpoint on the equal-state branch."""
    same = Pair(cycles=1 if model.symmetric else model.cycles,
                symmetric=model.symmetric, tol=2.e-10)

    def extended(z):
        if model.symmetric:
            f, jac, _ = same.evaluate(z)
            # The symmetric T orbit loses stability to a symmetric 2T orbit.
            m = jac[:, :2]+2.*np.eye(2)
        else:
            f, jac, _ = same.evaluate(np.r_[z[:2], z])
            # The difference mode changes sign at an exchange bifurcation.
            m = jac[:2, :2]-jac[:2, 2:4]
            if model.swap:
                m += 2.*np.eye(2)
        return np.r_[f[:2], np.linalg.det(m)]

    seed = np.r_[np.mean(np.reshape(row["state"], (2, 2)), axis=0), row["period_ms"]/100.]
    sol = root(extended, seed, tol=5.e-9)
    if max(abs(sol.fun)) > 1.e-7 or np.linalg.norm(sol.x-seed) > .05:
        raise ArithmeticError(f"Unresolved branch junction at {seed}")
    return dict(period_ms=float(100.*sol.x[-1]), symmetric_state=sol.x[:2].tolist(),
                multiplier=-1 if model.symmetric or model.swap else 1,
                sector="symmetric" if model.symmetric else "antisymmetric",
                residual=float(max(abs(sol.fun))))


def branch(name, model, period, step):
    path, endings = trace(model, period, step)
    rows = [p[2] for p in path]
    tight = Pair(model.cycles, model.symmetric, model.swap, tol=2.e-10)
    turns = []
    transitions = []
    convergence = []
    for j, (z, _, row) in enumerate(path):
        if j % 8 == 0 or j == len(rows)-1:
            check = tight.evaluate(z)[2]
            convergence.append(dict(index=j, closure=check["closure"],
                                    radius_difference=abs(check["radius"]-row["radius"])))
        if j and row["stable"] != rows[j-1]["stable"]:
            transitions.append(dict(indices=[j-1, j], stable_after=row["stable"],
                                    periods_ms=[rows[j-1]["period_ms"], row["period_ms"]]))
        if not 0 < j < len(path)-1:
            continue
        dl, dr = z[-1]-path[j-1][0][-1], path[j+1][0][-1]-z[-1]
        if dl*dr >= 0.:
            continue
        turn = dict(index=j, period_ms=row["period_ms"], kind="sampled_turn")
        if not (model.symmetric and model.cycles == 1) and any(
                symmetry_vector(model, rows[k]) @ symmetry_vector(model, rows[k+1]) <= 0.
                for k in (j-1, j)):
            turn["kind"] = "symmetry_crossing"
        else:
            try:
                fold = refine_fold(tight, z)
                if (fold["parameter_projection"] > 1.e-5 and fold["curvature_projection"] > 1.e-5
                        and fold["next_singular_value"] > 1.e-5):
                    turn.update(kind="simple_fold", refined=fold)
            except ArithmeticError:
                pass  # Keep the unresolved sampled turn in the report.
        turns.append(turn)
    for row in rows:
        row.pop("one_period_offset", None)
    junctions = []
    if not (model.symmetric and model.cycles == 1):
        junctions = [junction(model, row) for row, ending in zip((rows[0], rows[-1]), endings)
                     if ending == "endpoint"]
    return dict(id=name, response_periods=model.cycles*(2 if model.swap else 1),
                symmetric=model.symmetric, site_exchange_after_half_cycle=model.swap,
                seed_period_ms=period, max_step=step, endings=endings, junctions=junctions,
                stable_points=sum(r["stable"] for r in rows),
                unstable_points=sum(not r["stable"] for r in rows), rows=rows,
                turning_points=turns, stability_changes=transitions,
                convergence=convergence)


def figure7():
    branches = []
    for name, pair, period, step in [
        ("symmetric_T", Pair(symmetric=True), 65, .015),
        ("symmetric_2T", Pair(cycles=2, symmetric=True), 36, .008),
        ("exchange_2T", Pair(swap=True), 65, .009),
        ("exchange_2T_high", Pair(swap=True), 94, .009),
        ("asymmetric_T", Pair(), 150, .012),
        ("exchange_4T", Pair(cycles=2, swap=True), 36, .009),
    ]:
        b = branch(name, pair, period, step)
        branches.append(b)
        print(name, b["endings"], b["stable_points"], b["unstable_points"],
              [(r["kind"], r.get("refined", r)["period_ms"]) for r in b["turning_points"]],
              flush=True)
    return dict(amplitude=.65, effective_drive=DRIVE, coupling=FRACTION.tolist(),
                method="DOP853 pseudo-arclength shooting", branches=branches)


def report(pair, grid):
    return dict(format="rule-continuation-v1", model_family="rule_flicker_ei",
                source_key="rule-2011", implementation_status="numerical-continuation",
                rights_status="generated fields and derived numeric diagnostics",
                public_claim_level="model diagnostic", calibration_claim_allowed=False,
                source_url="https://doi.org/10.1371/journal.pcbi.1002158",
                field_reference="reports/rule-independent-validation.json",
                effective_drive="A^2", figure7=pair, **grid)


def main():
    from rule_continuation_grid import grid_report
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    reference = json.loads((ROOT/"reports/rule-independent-validation.json").read_bytes())
    pair = figure7()
    print("Shooting the ring and square stability grids", flush=True)
    grid = grid_report(reference)
    encoded = json.dumps(rounded(report(pair, grid)), indent=2, allow_nan=False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes((encoded+"\n").encode())


if __name__ == "__main__":
    main()
