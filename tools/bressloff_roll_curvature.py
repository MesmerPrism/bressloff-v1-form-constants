"""Analytic paired-roll curvature on padded finite grids.

The project modules are supplied with ``--source-root``.  The calculation uses
analytic response derivatives and Lyapunov--Schmidt solves; it does not fit
sampled branch data or finite-difference a derivative.
"""
import argparse
import importlib
import json
import os
import sys
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
from scipy.sparse.linalg import LinearOperator, eigs, gmres


def load_project(source_root):
    root = str(Path(source_root).resolve())
    if root not in sys.path:
        sys.path.insert(0, root)
    return (importlib.import_module("bressloff_hexagon"),
            importlib.import_module("bressloff_continuation"),
            importlib.import_module("bressloff_oversample"),
            importlib.import_module("bressloff_exchange"))


def response_derivatives(x, bias):
    """Return R, R', R'', R''' for tanh(x)/(1-bias*tanh(x))."""
    t = np.tanh(x)
    d = 1.0 - bias*t
    one = 1.0 - t*t
    r = t/d
    r1 = one/d**2
    base = -2.0*t/d**2 + 2.0*bias*one/d**3
    r2 = one*base
    base_t = -2.0/d**2 - 8.0*bias*t/d**3 + 6.0*bias*bias*one/d**4
    r3 = one*(-2.0*t*base + one*base_t)
    return r, r1, r2, r3


def _check_pause(paths):
    for path in paths:
        if Path(path).exists():
            raise RuntimeError("pause sentinel present")


def _even(module, x):
    return module.even(x)


def _amplitudes(h, u):
    return h.waves.real @ np.asarray(u).ravel() / u.size


def _x(h, u):
    return float(_amplitudes(h, u)[0])


def _y(h, u):
    a = _amplitudes(h, u)
    return float((a[1] + a[2])/2.0)


def _norm(x):
    return float(np.linalg.norm(np.asarray(x).ravel()))


def _relative(residual, scale):
    return _norm(residual)/max(_norm(scale), 1.e-300)


def _roll_even(z):
    return .5*(z + np.roll(z[::-1], 1, axis=0))


def _newton_rhs(residual):
    """Right-hand side for J delta = -F when F is the residual."""
    return -np.asarray(residual)


def _roll_padded(h, a, z, bias, gain, b):
    """Correct the negative roll using the requested padded response grid."""
    z = _roll_even(z)
    for _ in range(18):
        u = np.broadcast_to(z[:, None, :], (h.n, h.n, h.m))
        lifted = a.lift(u)
        f, slope = b.response(lifted, bias)
        error = gain*a.native(f)-u
        rhs = _newton_rhs(error[:, 0, :])
        if np.max(abs(rhs)) < 2.e-13:
            return z, float(np.max(abs(error)))

        def action(q):
            dq = _roll_even(q.reshape(z.shape))
            du = np.broadcast_to(dq[:, None, :], u.shape)
            return (gain*a.native(slope*a.lift(du))[:, 0, :]-dq).ravel()

        op = LinearOperator((z.size, z.size), matvec=action, dtype=float)
        delta, status = gmres(op, rhs.ravel(), rtol=2e-10, atol=2e-13,
                              restart=80, maxiter=20)
        if status:
            raise ArithmeticError(f"padded roll solve failed: {status}")
        z = _roll_even(z + delta.reshape(z.shape))
    raise ArithmeticError("padded roll solve did not converge")


def _bordered(jac, rhs, yrow):
    """Solve Jx=rhs with the explicit physical gauge Y(x)=0."""
    n = rhs.size
    yrow = np.asarray(yrow, dtype=float).ravel()

    def action(q):
        x = q[:-1]
        return np.r_[jac(x) + yrow*q[-1], yrow@x]

    aug = LinearOperator((n+1, n+1), matvec=action, dtype=float)
    q, status = gmres(aug, np.r_[rhs, 0.0], rtol=2e-10, atol=2e-13,
                       restart=120, maxiter=30)
    if status:
        raise ArithmeticError(f"bordered solve failed: {status}")
    return q[:-1]


def _grid_operators(h, a, u0, e0, gain, mu_c, b):
    shape = u0.shape
    lift = a.lift
    project = a.project
    native = a.native
    r, r1, r2, r3 = response_derivatives(lift(u0), h.bias)

    def even_field(x):
        return _even(b, np.asarray(x).reshape(shape))

    def jac(x):
        # Keep -x unprojected: odd directions have the correct eigenvalue -1.
        xf = even_field(x)
        return (gain*native(r1*lift(xf))-np.asarray(x).reshape(shape)).ravel()

    def jac_field(x):
        return jac(x).reshape(shape)

    def f2(x, y):
        # Products are formed after independent lifts to the response grid.
        return gain*native(r2*lift(even_field(x))*lift(even_field(y)))

    def f3(x, y, z):
        return gain*native(r3*lift(even_field(x))*lift(even_field(y))*lift(even_field(z)))

    def fe():
        return mu_c*native(r)

    def fue(x):
        return mu_c*native(r1*lift(even_field(x)))

    def left_from(v):
        left = project(r1*lift(v))
        # The adjoint uses the native self-adjoint K and the padded slope.
        jt_left = gain*project(r1*lift(h.apply(left)))-left
        return left, jt_left

    return dict(shape=shape, r=r, r1=r1, r2=r2, r3=r3, jac=jac,
                jac_field=jac_field, f2=f2, f3=f3, fe=fe, fue=fue,
                left_from=left_from)


def _null_vector(h, ops, u0, yrow):
    n = u0.size
    op = LinearOperator((n, n), matvec=ops["jac"], dtype=float)
    values, vectors = eigs(op, k=8, which="LR", tol=2e-10,
                           v0=np.random.default_rng(125).standard_normal(n))
    candidates = []
    for value, vector in zip(values, vectors.T):
        vector = np.real_if_close(vector, tol=1000).real
        vector = _even(importlib.import_module("bressloff_arc_mirror").b, vector.reshape(u0.shape))
        y = float(yrow@vector.ravel())
        if abs(y) > 1.e-12:
            candidates.append((abs(y)/max(_norm(vector), 1.e-300), float(np.real(value)), vector, y))
    if not candidates:
        raise ArithmeticError("no transverse-even null candidate")
    candidates.sort(key=lambda item: item[0], reverse=True)
    _, eigenvalue, v, y = candidates[0]
    v /= y
    return v, eigenvalue


def _diagnose_grid(h, grid, u0, e0, gain, mu_c, b, v, w, z, c, yrow):
    a = importlib.import_module("bressloff_oversample").Padded(h, grid, e0)
    ops = _grid_operators(h, a, u0, e0, gain, mu_c, b)
    left, jt_left = ops["left_from"](v)
    probe = np.random.default_rng(38+grid).standard_normal(u0.size)
    probe_j = ops["jac"](probe)
    adjoint_identity = (np.vdot(left.ravel(), probe_j).real -
                        np.vdot(jt_left.ravel(), probe).real)
    f2vv = ops["f2"](v, v)
    f2vw = ops["f2"](v, w)
    f3vvv = ops["f3"](v, v, v)
    fe = ops["fe"]()
    fuev = ops["fue"](v)
    second = ops["jac_field"](w)+.5*f2vv+c*fe
    third = ops["jac_field"](z)+f2vw+f3vvv/6.0+c*fuev
    return {
        "grid": int(grid),
        "Jv_residual": _norm(ops["jac_field"](v)),
        "Jv_relative": _relative(ops["jac_field"](v), v),
        "left_null_residual": _norm(jt_left),
        "left_null_relative": _relative(jt_left, left),
        "adjoint_identity_residual": float(abs(adjoint_identity)),
        "second_order_residual": _norm(second),
        "second_order_relative": _relative(second, .5*f2vv+c*fe),
        "third_order_residual": _norm(third),
        "third_order_relative": _relative(third, f2vw+f3vvv/6.0+c*fuev),
        "left_pairing": float(np.vdot(left, v).real),
    }


def _row(h, source_root, pause_paths):
    hexagon, continuation, oversample, exchange = load_project(source_root)
    _check_pause(pause_paths)
    _, root = continuation.from_roll(h)
    e0 = float(root["excess"])
    gain = h.c["critical_mu"]*(1.0+e0)
    roll = exchange.Roll("even", h.n, h.m)
    roll.mode *= -1.0
    zroll, _, roll_error = roll.solve(gain, h.bias, abs(root["x"]))
    a5 = oversample.Padded(h, 5*h.n, e0)
    zroll, padded_roll_error = _roll_padded(h, a5, zroll, h.bias, gain, exchange)
    u0 = np.broadcast_to(zroll[:, None, :], h.mode.shape).copy()
    mu_c = h.c["critical_mu"]
    ops5 = _grid_operators(h, a5, u0, e0, gain, mu_c, oversample.b)
    yrow = (h.waves.real[1]+h.waves.real[2]).ravel()/(2.0*u0.size)
    v, null_value = _null_vector(h, ops5, u0, yrow)
    left, jt_left = ops5["left_from"](v)
    w0 = _bordered(ops5["jac"], (-.5*ops5["f2"](v,v)).ravel(), yrow).reshape(u0.shape)
    w1 = _bordered(ops5["jac"], (-ops5["fe"]()).ravel(), yrow).reshape(u0.shape)
    f3vvv = ops5["f3"](v,v,v)
    fuev = ops5["fue"](v)
    numerator = float(np.vdot(left, ops5["f2"](v,w0)+f3vvv/6.0).real)
    denominator = float(np.vdot(left, ops5["f2"](v,w1)+fuev).real)
    if abs(denominator) < 1.e-10:
        raise ArithmeticError("third-order solvability denominator too small")
    c = -numerator/denominator
    w = w0+c*w1
    z = _bordered(ops5["jac"], -(ops5["f2"](v,w)+f3vvv/6.0+c*fuev).ravel(), yrow).reshape(u0.shape)
    # Actual coefficient residuals at 5N include the gain-curvature terms.
    second5 = ops5["jac_field"](w)+.5*ops5["f2"](v,v)+c*ops5["fe"]()
    third5 = ops5["jac_field"](z)+ops5["f2"](v,w)+f3vvv/6.0+c*fuev
    validations = []
    for grid in (5*h.n, 7*h.n):
        _check_pause(pause_paths)
        validations.append(_diagnose_grid(h, grid, u0, e0, gain, mu_c, oversample.b,
                                          v, w, z, c, yrow))
    predictions = []
    for y in (1.e-3, -1.e-3, 5.e-4, -5.e-4, 2.5e-4, -2.5e-4):
        up = u0+y*v+y*y*w+y**3*z
        ep = e0+c*y*y
        aa = oversample.Padded(h, 7*h.n, ep)
        actual_x, actual_y = _x(h,up), _y(h,up)
        predicted_x = _x(h,u0)+y*_x(h,v)+y*y*_x(h,w)+y**3*_x(h,z)
        predictions.append({
            "Y": y, "predicted_excess": float(ep),
            "actual_X": actual_x, "predicted_X": predicted_x,
            "X_error": actual_x-predicted_x,
            "actual_Y": actual_y, "Y_error": actual_y-y,
            "residual_7N": float(np.max(abs(aa.rhs(up)))),
        })
    residual0 = a5.rhs(u0)
    return {
        "n": int(h.n), "m": int(h.m), "coefficient_grid": int(5*h.n),
        "validation_grids": [int(5*h.n), int(7*h.n)],
        "crossing_excess": e0, "crossing_X0": _x(h,u0),
        "roll_residual_native": float(roll_error),
        "roll_residual_5N": float(padded_roll_error),
        "stationary_residual_5N": float(np.max(abs(residual0))),
        "null_eigenvalue_5N": null_value,
        "X_of_v": _x(h,v), "Y_of_v": _y(h,v),
        "X_of_w": _x(h,w), "Y_of_w": _y(h,w),
        "X_of_z": _x(h,z), "Y_of_z": _y(h,z),
        "Jv_residual_5N": _norm(ops5["jac_field"](v)),
        "left_null_residual_5N": _norm(jt_left),
        "adjoint_identity_residual_5N": validations[0]["adjoint_identity_residual"],
        "left_pairing_5N": float(np.vdot(left,v).real),
        "second_order_residual_5N": _norm(second5),
        "second_order_relative_5N": _relative(second5, .5*ops5["f2"](v,v)+c*ops5["fe"]()),
        "third_order_residual_5N": _norm(third5),
        "third_order_relative_5N": _relative(third5, ops5["f2"](v,w)+f3vvv/6.0+c*fuev),
        "solvability_numerator": numerator, "solvability_denominator": denominator,
        "excess_curvature_c": float(c), "validation": validations,
        "predictions": predictions,
        "method": "analytic response derivatives, 5N bordered Lyapunov-Schmidt reduction",
    }


def calculate(source_root, cases=((19,48),(25,48)), pause_paths=()):
    _check_pause(pause_paths)
    hexagon, _, _, _ = load_project(source_root)
    rows = []
    for n, m in cases:
        _check_pause(pause_paths)
        h = hexagon.Hexagon("even", n, m, kernel="finite", bias=.01)
        rows.append(_row(h, source_root, pause_paths))
    return rows


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--source-root", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--no-n25", action="store_true")
    cli.add_argument("--pause", action="append", default=[])
    args = cli.parse_args()
    cases = ((19,48),) if args.no_n25 else ((19,48),(25,48))
    data = {
        "format": "bressloff-roll-curvature-v2",
        "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001",
        "implementation_status": "analytic finite-grid paired-roll Lyapunov-Schmidt curvature diagnostic",
        "public_claim_level": "local conditional branch-curvature diagnostic",
        "rights_status": "generated summary metrics only",
        "stability_claim_allowed": False,
        "calibration_claim_allowed": False,
        "kernel": "finite", "kind": "even", "bias": .01,
        "normalization": "Y=(A2+A3)/2 real; Y(v)=1; Y(w)=Y(z)=0; e=mu/mu_c-1",
        "reproducible_cli": "python tools/bressloff_roll_curvature.py --source-root tools --out reports/bressloff-roll-curvature.json",
        "rows": calculate(args.source_root, cases, args.pause),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
