"""Local coupled-field sensitivity test using homogeneous locking and Floquet growth."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit


ROOT = Path(__file__).resolve().parents[1]
STARTS = np.array([[.2, .2], [.05, .05], [.8, .3], [.16, .3]])
MAX_ORDER = 8
LOCK_TOL = 1.e-7


def symbols():
    """Compute gains directly from the real-space kernels on the periodic sheet."""
    k = np.array([(a, b) for a in range(17) for b in range(a+1)])
    x = np.minimum(np.arange(32), 32-np.arange(32))

    def gaussian(sigma):
        v = np.where(x <= 3*sigma, np.exp(-(x/sigma)**2), 0.)
        gain = np.fft.fft(v/v.sum()).real
        return gain[k[:, 0]]*gain[k[:, 1]]

    stencil = np.zeros((2, 32, 32))
    for sign in (-1, 1):
        stencil[0, 2*sign, 0] = .25
        stencil[0, 0, 2*sign] = -.25
        for other in (-1, 1):
            stencil[1, 2*sign, 2*other] = sign*other/8.
    power = (abs(np.fft.fft2(stencil))**2).sum(axis=0)
    return k, gaussian(2), gaussian(5), power[k[:, 0], k[:, 1]]


def pulse_mean(threshold):
    phase = np.arange(4096)*(2.*np.pi/4096)
    return float(expit(50.*(np.sin(phase)-threshold)).mean())


def setting(drive=.8, tonic=0., threshold=.8, family="grid"):
    duty = pulse_mean(threshold)
    return dict(drive=drive, tonic=tonic, threshold=threshold, family=family,
                duty=duty, mean_input=tonic+drive*duty)


BASELINE = setting()


def settings():
    grid = [setting(a/10., b/20.) for b in range(-5, 6) for a in range(2, 17)]
    grid.extend(setting(a/40., b/40., family="fine")
                for b in range(5) for a in range(12, 21) if b % 2 or a % 4)
    for threshold in (.95, .9, .85, .75, .7, .6, .4, .2, 0.):
        grid.append(setting(threshold=threshold, family="fixed_drive_duty"))
        grid.append(setting(BASELINE["mean_input"]/pulse_mean(threshold),
                            threshold=threshold, family="equal_mean_duty"))
    return grid


def stimulus(rows, steps):
    s = np.sin(np.arange(steps*2+1)*np.pi/steps)[:, None]
    drive, tonic, threshold = (np.array([r[key] for r in rows])
                               for key in ("drive", "tonic", "threshold"))
    return tonic+drive*expit(50.*(s-threshold))


def settle(hz, rows, steps, seconds=6):
    """Integrate all starts and save the last 2*MAX_ORDER+1 stroboscopic samples."""
    dt = 1000./(steps*hz)
    input_series = stimulus(rows, steps)[:, :, None]
    e, i = np.broadcast_to(STARTS.T[:, None], (2, len(rows), len(STARTS))).copy()
    history = []

    def increment(x, y, pulse):
        return ((dt/10.)*(expit(10*x-8.5*y-2.+pulse)-x),
                (dt/20.)*(expit(12*x-3*y-3.5)-y))

    for cycle in range(hz*seconds):
        for j in range(0, 2*steps, 2):
            a, b = increment(e, i, input_series[j])
            c, d = increment(e+.5*a, i+.5*b, input_series[j+1])
            f, g = increment(e+.5*c, i+.5*d, input_series[j+1])
            h, l = increment(e+f, i+g, input_series[j+2])
            e += (a+2.*(c+f)+h)/6.
            i += (b+2.*(d+g)+l)/6.
        if cycle >= hz*seconds-2*MAX_ORDER-1:
            history.append(np.stack((e, i), axis=-1))
    return np.array(history)


def classify(history):
    """Group locked cycles up to cyclic shifts, leaving other starts unassigned."""
    locks, groups, orbits = [], [], []
    for column in history.transpose(1, 0, 2):
        order = next((p for p in range(1, MAX_ORDER+1)
                      if abs(column[-MAX_ORDER:]-column[-MAX_ORDER-p:-p]).max() < LOCK_TOL), 0)
        if order > 1:
            orbit = column[-order:]
            if any(abs(orbit-np.roll(orbit, shift, axis=0)).max() < 1.e-4
                   for shift in range(1, order)):
                order = 0  # Near-identical phases can be a slowly decaying transient.
        locks.append(order)
        if not order:
            groups.append(None)
            continue
        orbit = column[-order:]
        group = next((j for j, prev in enumerate(orbits) if len(prev) == order and
                      any(abs(prev-np.roll(orbit, shift, axis=0)).max() < 1.e-4
                          for shift in range(order))), None)
        if group is None:
            group = len(orbits)
            orbits.append(orbit)
        groups.append(group)
    return locks, groups

def jacobian(a, b, mode):
    """Both gains in one (case, mode, arm, 3, 3) array."""
    ge, gi, h = mode
    j = np.zeros((len(a), len(ge), 2, 3, 3))
    j[:, :, :, 0, 0] = ((10.*ge*a[:, None]-1.)/10.)[:, :, None]
    j[:, :, :, 0, 1] = (-8.5*gi*a[:, None]/10.)[:, :, None]
    j[:, :, 1, 0, 2] = 2.*h*a[:, None]/10.
    j[:, :, :, 1, 0] = (12.*ge*b[:, None]/20.)[:, :, None]
    j[:, :, :, 1, 1] = ((-3.*gi*b[:, None]-1.)/20.)[:, :, None]
    j[:, :, 1, 2, 0] = h*ge/12.
    j[:, :, :, 2, 2] = -1./12.
    return j


def retained():
    """Uniform log norm bounds at the corners of the sigmoid slope rectangle."""
    k, ge, gi, power = symbols()
    mode = (ge, gi, np.sqrt(power))
    j = jacobian(np.array([0., .25, 0., .25]), np.array([0., 0., .25, .25]), mode)
    bound = np.linalg.eigvalsh(.5*(j+j.swapaxes(-1, -2))).max(axis=(0, 2, 3))*1000.
    use = bound > -40.
    return k[use], tuple(m[use] for m in mode), float(bound[~use].max())


def tangent(rows, hz, steps, initial, cycles):
    """Propagate the nonlinear orbit and all retained linearized blocks."""
    k, mode, bound = retained()
    u = initial.copy()
    dt = 1000./(steps*hz)
    pulses = stimulus(rows, steps)
    matrix = np.broadcast_to(np.eye(3), (len(rows), len(k), 2, 3, 3)).copy()
    total = np.zeros((4, len(rows)))

    def inc(state, v, p):
        e, i = state
        a, b = expit(10.*e-8.5*i-2.+pulses[p]), expit(12.*e-3.*i-3.5)
        slopes = np.array([a*(1.-a), b*(1.-b), e, i])
        dy = np.array([(a-e)*(dt/10.), (b-i)*(dt/20.)])
        return dy, dt*(jacobian(*slopes[:2], mode) @ v), slopes

    for cycle in range(cycles):
        for j in range(0, 2*steps, 2):
            x1, v1, s1 = inc(u, matrix, j)
            x2, v2, s2 = inc(u+.5*x1, matrix+.5*v1, j+1)
            x3, v3, s3 = inc(u+.5*x2, matrix+.5*v2, j+1)
            x4, v4, s4 = inc(u+x3, matrix+v3, j+2)
            u += (x1+2.*(x2+x3)+x4)/6.
            matrix += (v1+2.*(v2+v3)+v4)/6.
            total += (s1+2.*(s2+s3)+s4)/6.
    return matrix, total/(steps*cycles), abs(u-initial).max(axis=0)


def periodic(rows, hz, steps, initial, order):
    """Compare the exact periodic propagator with the time-averaged Jacobian."""
    k, mode, bound = retained()
    matrix, means, errors = tangent(rows, hz, steps, initial, order)
    averaged = jacobian(*means[:2], mode)
    rates = np.log(np.max(abs(np.linalg.eigvals(matrix)), axis=-1))*hz/order
    static = np.linalg.eigvals(averaged).real.max(axis=-1)*1000.
    repeated = np.linalg.matrix_power(matrix, 4*hz//order) if 4*hz % order == 0 else None
    results = []
    for case in range(len(rows)):
        row = dict(order=order, closure=float(errors[case]),
                   mean_e=float(means[2, case]), mean_i=float(means[3, case]),
                   mean_e_slope=float(means[0, case]), mean_i_slope=float(means[1, case]),
                   uniform_rate=float(rates[case, 0, 0]))
        for arm, name in enumerate(("rule", "coupled")):
            r = rates[case, :, arm]
            best = 1+int(np.argmax(r[1:]))
            if r[best] <= bound:
                raise ArithmeticError("Excluded modes may dominate")
            item = dict(mode=k[best].tolist(), rate_per_s=float(r[best]),
                        averaged_rate=float(static[case, 1:, arm].max()),
                        growing_modes=int((r[1:] > 0.).sum()))
            if repeated is not None:
                dim = 2+arm
                m = repeated[case, 1:, arm, :dim, :dim]
                item["four_second_rate"] = float(np.log(np.linalg.svd(m, compute_uv=False).max())/4.)
            row[name] = item
        results.append(row)
    return results

def slope_control(low, high):
    """Replace each phase-dependent sigmoid slope by one of its two time means."""
    _, mode, _ = retained()
    source = {11: low, 40: high}
    result = []
    for e in source:
        for i in source:
            a = np.array([source[e]["mean_e_slope"]])
            b = np.array([source[i]["mean_i_slope"]])
            j = jacobian(a, b, mode)[0, 1:]
            max_rates = np.linalg.eigvals(j).real.max(axis=(0, 2))*1000.
            result.append(dict(e_hz=e, i_hz=i, rule_rate=float(max_rates[0]),
                               coupled_rate=float(max_rates[1])))
    return result


def compare(rows, finite):
    result = {}
    for family in ("grid", "fine", "fixed_drive_duty", "equal_mean_duty", "all"):
        ids = [j for j, r in enumerate(rows) if family == "all" or r["family"] == family]
        group = dict(count=len(ids))
        for arm in ("rule", "coupled"):
            a, b = [np.array([finite[hz][j][arm]["rate_per_s"] for j in ids]) for hz in (11, 40)]
            group[arm] = dict(growth_11=int((a > 0.).sum()), growth_40=int((b > 0.).sum()),
                              growth_both=int(((a > 0.) & (b > 0.)).sum()),
                              only_11=int(((a > 0.) & (b <= 0.)).sum()),
                              only_40=int(((a <= 0.) & (b > 0.)).sum()),
                              greater_11=int((a > b).sum()),
                              greater_11_with_growth=[ids[j] for j in np.flatnonzero((a > b) & (a > 0.))])
        result[family] = group
    return result


def assemble(rows, finite, locks, refined, large):
    k, _, bound = retained()
    paired = []
    for j, row in enumerate(rows):
        paired.append(dict(index=j, **row, frequencies=[
            dict(hz=hz, finite=finite[hz][j], periodic=locks[hz][j]) for hz in (11, 40)]))
    base = rows.index(BASELINE)
    frozen = json.loads((ROOT/"reports/coupled-growth.json").read_bytes())["checks"]
    checks = []
    for hz in (11, 40):
        matching = next(x for x in frozen if x["frequency_hz"] == hz and x["steps_per_period"] == 128)
        for arm in ("rule", "coupled"):
            checks.append(dict(hz=hz, arm=arm, absolute_error=abs(
                finite[hz][base][arm]["rate_per_s"]-matching[arm]["rate_per_s"])))
    tests = []
    for hz in (11, 40):
        for j, v, p in zip(refinement_indices(rows), *refined[hz]):
            changes = {arm: v[arm]["rate_per_s"]-finite[hz][j][arm]["rate_per_s"]
                       for arm in ("rule", "coupled")}
            tests.append(dict(index=j, hz=hz, finite=v, periodic=p, rate_change=changes))
    return dict(format="drive-sensitivity-v1", model_family="rule_orientation_reduced_hybrid",
                source_key="coupled_protocol_v1", implementation_status="exploratory_drive_sensitivity",
                public_claim_level="diagnostic", rights_status="generated_metrics_only",
                calibration_claim_allowed=False, frozen_reference="reports/coupled-growth.json",
                steps_per_period=128, warmup_s=2, measurement_s=4, locking_s=12,
                starts=STARTS.tolist(), max_lock_order=MAX_ORDER, lock_tolerance=LOCK_TOL,
                retained_spatial_modes=len(k)-1, excluded_rate_bound_per_s=bound,
                baseline_index=base, baseline_checks=checks,
                averaged_slope_controls=slope_control(locks[11][base], locks[40][base]),
                summary=compare(rows, finite), rows=paired,
                refinement=dict(steps_per_period=256, locking_s=18, checks=tests),
                nonlinear_11_hz=large)


def write_report(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(data, indent=2, allow_nan=False)+"\n").encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = settings()
    subset = [rows[j] for j in refinement_indices(rows)]
    finite, locks, refined = {}, {}, {}
    for hz in (11, 40):
        print(f"Integrating {len(rows)} settings at {hz} Hz", flush=True)
        finite[hz] = finite_time(hz, rows, 128)
        locks[hz] = analyze(hz, rows, 128, seconds=12)
        refined[hz] = finite_time(hz, subset, 256), analyze(hz, subset, 256, seconds=18)
    print("Checking large starts at 11 Hz", flush=True)
    large = large_starts(64)+large_starts(128)
    write_report(args.out, assemble(rows, finite, locks, refined, large))


def refinement_indices(rows):
    selected = {(.8, 0.), (.35, 0.), (.375, 0.), (.4, 0.), (.425, .05), (.45, .05),
                (.325, .1), (.5, .15), (.2, .2), (.3, .2), (.4, .2), (.5, .2),
                (.6, .2), (.4, .25), (.6, .25), (1., .25)}
    return [j for j, r in enumerate(rows)
            if r["threshold"] == .8 and (r["drive"], r["tonic"]) in selected]


def large_starts(steps, seconds=4):
    """Probe finite-amplitude 11 Hz responses on the full periodic sheet.

    The feedback variable z = D1*a + D2*b is closed under the dynamics.
    Its input (D1**2 + D2**2) times the blurred E field is exact.
    """
    from scipy.fft import rfft2, irfft2
    k, ge, gi, power = symbols()
    tables = np.zeros((3, 32, 32))
    for (a, b), e, i, q in zip(k, ge, gi, power):
        for x, y in ((a, b), (b, a)):
            for s in (-1, 1):
                for t in (-1, 1):
                    tables[:, x*s, y*t] = [e, i, q*e]
    kernels = tables[:, None, :, :17]
    x, y = 2.*np.pi*np.indices((32, 32))/32.
    random = np.random.default_rng(42).uniform(.05, .95, x.shape)
    starts = [("diagonal", .45+.4*np.cos(x+y)), ("axial", .45+.4*np.cos(2*x)),
              ("oblique", .45+.4*np.cos(3*x+y)), ("square", .45+.2*(np.cos(3*x)+np.cos(3*y))),
              ("uniform_random", random)]
    rows = [BASELINE, setting(.5, .15)]
    cases = [(r, name, e) for r in rows for name, e in starts]
    init = np.stack([e for r, name, e in cases])
    state = np.array([init, np.full_like(init, .2), np.zeros_like(init)])
    pulse = stimulus([r for r, name, e in cases], steps)[:, :, None, None]
    dt = 1000./(11*steps)

    def inc(u, p):
        e, i, z = u
        hats = rfft2(u[:2])
        ee, ii, zz = irfft2(kernels*hats[[0, 1, 0]])
        return np.array([(dt/10.)*(expit(10.*ee-8.5*ii-2.+pulse[p]+2.*z)-e),
                         (dt/20.)*(expit(12.*ee-3.*ii-3.5)-i), (dt/12.)*(zz-z)])

    traces = []
    for _ in range(11*seconds):
        sd = np.zeros(len(cases))
        for j in range(0, 2*steps, 2):
            v1 = inc(state, j)
            v2 = inc(state+.5*v1, j+1)
            v3 = inc(state+.5*v2, j+1)
            v4 = inc(state+v3, j+2)
            state += (v1+2.*(v2+v3)+v4)/6.
            sd += state[0].std(axis=(-1, -2))/steps
        traces.append(sd)
    return [dict(setting=r, start=name, steps_per_period=steps, initial_sd=float(e.std()),
                 period_mean_sd=values.tolist(), last_four_mean_sd=float(values[-4:].mean()))
            for (r, name, e), values in zip(cases, np.array(traces).T)]



def analyze(hz, rows, steps, seconds=6):
    history = settle(hz, rows, steps, seconds)
    result = []
    batches = {}
    for j in range(len(rows)):
        locks, groups = classify(history[:, j])
        entry = dict(locks=locks, groups=groups, alternatives=[])
        result.append(entry)
        for group in sorted(set(groups)-{None}):
            index = groups.index(group)
            batches.setdefault(locks[index], []).append((j, index))
    for order, batch in batches.items():
        initial = np.array([history[-1, j, s] for j, s in batch]).T
        orbits = periodic([rows[j] for j, s in batch], hz, steps, initial, order)
        for (j, index), orbit in zip(batch, orbits):
            if index == 0:
                result[j].update(orbit)
            else:
                result[j]["alternatives"].append(dict(start=index, **orbit))
    return result


def finite_time(hz, rows, steps):
    """Match the baseline two-second warm-up plus four-second propagator."""
    k, _, bound = retained()
    initial = settle(hz, rows, steps, seconds=2)[-1, :, 0].T
    m, means, _ = tangent(rows, hz, steps, initial, hz*4)
    results = [dict(mean_e_slope=float(a), mean_i_slope=float(b))
               for a, b in zip(*means[:2])]
    for arm, name in enumerate(("rule", "coupled")):
        dim = arm+2
        rates = np.log(np.linalg.svd(m[:, 1:, arm, :dim, :dim], compute_uv=False)[:, :, 0])/4.
        if not np.all(np.isfinite(rates)) or np.any(rates.max(axis=1) <= bound):
            raise ArithmeticError("Unresolved finite-time spectrum")
        for res, rate in zip(results, rates):
            res[name] = dict(mode=k[1+np.argmax(rate)].tolist(), rate_per_s=float(rate.max()),
                             growing_modes=int((rate > 0.).sum()))
    return results


if __name__ == "__main__":
    main()
